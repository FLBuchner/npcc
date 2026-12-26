"""The vine mixture's one-direction log score, added to A1's finished cells.

A :class:`~npcc.RosenblattBicop` averages its two Rosenblatt directions, so
the vine mixture a cell scores is not normalized at ``d = 3``. Its draws are
already one-directional: the sampler inverts every edge's first argument
given its second, and the product of those directional densities is the
density of the draws (:meth:`~npcc.RosenblattVinecop.logpdf_by_direction`),
a normalized one. This pass writes that density's log score at every test
issue, for the vine mixture and its first member, into a folder of its own
that mirrors the run's cell names.

**What is fitted.** A finished cell stores its margins' PITs at every row
(``predictions.npz``), so no margin is fitted again: the vines are drawn and
fitted on :func:`~npcc.experiments.application.forecast.copula_data` of
those PITs, under :func:`~npcc.experiments.application.forecast.
copula_controls`, as :func:`~npcc.experiments.application.forecast.
fit_mixtures` fits them. Only the regressions the one-direction density
reads are fitted: on every edge, the direction the sampler inverts, and in
every tree but the last, the h-functions the next tree is fitted on. A
regression whose response and features are those of one already fitted in
the cell is not fitted again; at ``d = 3`` this shares the first tree's
regressions between the three vines, whose first trees reuse the same pairs
of variables.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING, ClassVar, Self, cast

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import RosenblattBicop, RosenblattVinecop, mixture_log_density
from npcc.experiments._study import (
  read_table,
  release_gpu,
  sorted_frame,
  sweep,
  write_tables,
)
from npcc.experiments.application.forecast import copula_controls, copula_data
from npcc.experiments.application.runner import (
  application_cells,
  check_signature,
  load_series,
)
from npcc.experiments.scores import joint_nll
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.runner import _draw_structures
from npcc.experiments.summary.application import (
  A1_MAIN_LENGTH,
  AVERAGED,
  ONEDIR_ARMS,
  PITS_RECORD,
  check_same_pits,
  onedir_as_vine,
  stored_pits_digest,
)

if TYPE_CHECKING:
  from collections.abc import Sequence
  from pathlib import Path

  from pyvinecopulib import RVineStructure

  from npcc import ConditionalMargin
  from npcc.experiments._study import RunConfig
  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.runner import Cell
  from npcc.experiments.application.series import DailySeries

logger = logging.getLogger(__name__)

Rows = list[dict[str, object]]

#: The vine mixture's one-direction arm, and its first member's, as
#: :data:`~npcc.experiments.summary.application.ONEDIR_ARMS` names them.
ONEDIR_MIXTURE, ONEDIR_MEMBER = ONEDIR_ARMS
#: The row tables every one-direction cell produces, in order.
ONEDIR_TABLES = ("log_scores", "members", "regressions", "timing")
#: The study name in the pass's messages and its manifest check.
STUDY = "application one-direction"


class RegressionLedger:
  """Fits each distinct regression of a cell once, and counts them.

  Two regressions are the same when their responses and features are equal
  bit for bit, under the one set of controls every pair of a cell is fitted
  with: the later is handed the fitted margin of the first.
  """

  def __init__(self) -> None:
    self._fitted: dict[str, ConditionalMargin] = {}
    self.requested = 0

  @property
  def fitted(self) -> int:
    """The regressions fitted so far."""
    return len(self._fitted)

  def fit(
    self, margin: ConditionalMargin, y: torch.Tensor, x: torch.Tensor
  ) -> ConditionalMargin:
    """Fit ``margin`` on ``(y, x)``, or return the margin already fitted on it.

    Parameters
    ----------
    margin : ConditionalMargin
        An unfitted margin, built under the cell's controls.
    y : torch.Tensor, shape (n,)
        The response.
    x : torch.Tensor, shape (n, p)
        The features.

    Returns
    -------
    ConditionalMargin
        The margin fitted on these inputs.
    """
    self.requested += 1
    key = _digest(y, x)
    found = self._fitted.get(key)
    if found is None:
      found = margin.fit(y, x=x)
      self._fitted[key] = found
    return found


def _digest(*tensors: torch.Tensor) -> str:
  """A hash of the tensors' shapes, dtypes and values."""
  h = hashlib.sha256()
  for t in tensors:
    values = to_numpy(t)
    h.update(f"{values.shape}{values.dtype}".encode())
    h.update(np.ascontiguousarray(values).tobytes())
  return h.hexdigest()


class DeferredRegression:
  """One pair direction's regression, fitted the first time it is read.

  It holds the inputs its pair's ``fit`` handed it and fits them, through
  the cell's :class:`RegressionLedger`, when a fitted value is first read.
  It answers only the out-of-fold readings a vine's fit and its fitted log
  density take, so a direction that no reading needs is never fitted, and
  any other use of the pair fails rather than fitting it.

  Parameters
  ----------
  margin : ConditionalMargin
      The unfitted margin, built under the pair's controls.
  ledger : RegressionLedger
      The cell's regressions.
  """

  def __init__(
    self, margin: ConditionalMargin, ledger: RegressionLedger
  ) -> None:
    self.margin = margin
    self.ledger = ledger
    self.batch_size = margin.batch_size
    self._inputs: tuple[torch.Tensor, torch.Tensor] | None = None
    self._model: ConditionalMargin | None = None

  @property
  def is_fitted(self) -> bool:
    """Whether a reading has fitted the regression."""
    return self._model is not None

  def fit(self, y: torch.Tensor, *, x: torch.Tensor) -> Self:
    """Keep the inputs; nothing is fitted until a value is read.

    Parameters
    ----------
    y : torch.Tensor, shape (n,)
        The response.
    x : torch.Tensor, shape (n, p)
        The features.

    Returns
    -------
    DeferredRegression
        ``self``.
    """
    self._inputs = (y, x)
    self._model = None
    return self

  def model(self) -> ConditionalMargin:
    """The fitted margin, fitting it on first use.

    Returns
    -------
    ConditionalMargin
        The margin fitted on the kept inputs.

    Raises
    ------
    RuntimeError
        If ``fit`` has not been called.
    """
    if self._model is None:
      if self._inputs is None:
        raise RuntimeError(
          "DeferredRegression must be given its inputs before it is read; "
          "call fit"
        )
      self._model = self.ledger.fit(self.margin, *self._inputs)
    return self._model

  def fitted_cdf(self) -> torch.Tensor:
    """The fitted margin's out-of-fold CDF at its rows.

    Returns
    -------
    torch.Tensor, shape (n,)
        As :meth:`~npcc.ConditionalMargin.fitted_cdf`.
    """
    return self.model().fitted_cdf()

  def fitted_logpdf(self) -> torch.Tensor:
    """The fitted margin's out-of-fold log density at its rows.

    Returns
    -------
    torch.Tensor, shape (n,)
        As :meth:`~npcc.ConditionalMargin.fitted_logpdf`.
    """
    return self.model().fitted_logpdf()


class LeanPair(RosenblattBicop):
  """A Rosenblatt pair whose two directions are fitted only when read.

  Each direction is a :class:`DeferredRegression` on the cell's
  :attr:`ledger`, which a subclass made by :func:`lean_vines` sets. The
  pair fits on the inputs a :class:`~npcc.RosenblattBicop` fits on, so a
  direction it fits is the one the full pair fits.
  """

  ledger: ClassVar[RegressionLedger]

  def _make_distribution(self, batch_size: int | None) -> ConditionalMargin:
    margin = super()._make_distribution(batch_size)
    # Duck-typed: the pair reads `batch_size`, calls `fit`, and its fitted
    # readings call `fitted_cdf` and `fitted_logpdf`, which is all this
    # answers.
    return cast("ConditionalMargin", DeferredRegression(margin, self.ledger))

  def sampled_logpdf(self) -> torch.Tensor:
    """``log f(first | second)`` at each fitted row, out of fold.

    The direction a vine's sampler inverts on this edge, the pair's
    ``u_given_v``.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` where the backend has none.
    """
    return self.u_given_vx_.fitted_logpdf()


def lean_vines(
  structures: Sequence[RVineStructure],
  ledger: RegressionLedger,
  device: str | torch.device,
) -> list[RosenblattVinecop]:
  """Unfitted vines on ``structures`` whose pairs fit through ``ledger``.

  Parameters
  ----------
  structures : sequence of RVineStructure
      One structure per vine.
  ledger : RegressionLedger
      The cell's regressions, shared by every vine.
  device : str or torch.device
      The device of every forecaster.

  Returns
  -------
  list of RosenblattVinecop
      One vine per structure, its pairs :class:`LeanPair`.
  """
  shared = ledger

  class Pair(LeanPair):
    ledger = shared

  class Vine(RosenblattVinecop):
    bicop_class = Pair

  return [Vine(None, s, device=device) for s in structures]


def _torch(values: np.ndarray, device: str | torch.device) -> torch.Tensor:
  return torch.as_tensor(values, dtype=torch.float64, device=device)


def onedir_logs(
  series: DailySeries, u: np.ndarray, device: str, timer: StepTimer
) -> tuple[np.ndarray, list[RVineStructure], RegressionLedger]:
  """Fit the vine mixture's one-direction members and read their densities.

  The structures are drawn as :func:`~npcc.experiments.application.
  forecast.fit_mixtures` draws them, on the same training rows of the same
  copula data, so the members are the run's vines; every pair is fitted
  under the same controls and covariates, along the same cascade.

  Parameters
  ----------
  series : DailySeries
      The station.
  u : numpy.ndarray, shape (T, d)
      The copula data, from :func:`~npcc.experiments.application.forecast.
      copula_data` of the stored PITs.
  device : str
      The device of every forecaster.
  timer : StepTimer
      Receives the structure draws and the fit, one ``copula_fit`` step whose
      ``regressions`` are those fitted.

  Returns
  -------
  members : numpy.ndarray, shape (k, T)
      Each member's one-direction prequential log density, ``nan`` where an
      edge has no forecast.
  structures : list of RVineStructure
      The members' structures, the first Dissmann's.
  ledger : RegressionLedger
      The regressions fitted.
  """
  cfg = series.cfg
  controls = copula_controls(cfg, series.context_length, device)
  data = _torch(u, device)
  x = _torch(series.features(), device)
  train = data[torch.as_tensor(series.training_rows())]
  structures = _draw_structures(
    train, cfg.k, cfg.base_seed, timer, cfg.backend, "vine"
  )
  ledger = RegressionLedger()
  with timer.step("copula_fit", decomposition=ONEDIR_MEMBER, k=cfg.k):
    vines = lean_vines(structures, ledger, device)
    members = []
    for vine in vines:
      vine.fit(data, controls, x=x)
      pairs = [cast("LeanPair", p) for row in vine.pair_copulas for p in row]
      members.append(torch.stack([p.sampled_logpdf() for p in pairs]).sum(0))
    logs = to_numpy(torch.stack(members))
  # Known once the fit has read what it needs.
  timer.rows[-1]["regressions"] = ledger.fitted
  return logs, list(structures), ledger


def compute_onedir_cell(
  cell: Cell,
  cfg: ApplicationConfig,
  *,
  run_dir: Path,
  device: str,
  cell_dir: Path,
) -> list[Rows]:
  """One cell's one-direction log scores, from the run's stored PITs.

  Reads the run's ``predictions.npz`` and writes nothing beside it; the
  cell's arrays go to ``cell_dir/logs.npz``.

  Parameters
  ----------
  cell : Cell
      The cell.
  cfg : ApplicationConfig
      The settings the run was computed under.
  run_dir : pathlib.Path
      The run folder, read only.
  device : str
      The device of every forecaster.
  cell_dir : pathlib.Path
      The cell's folder in this pass's output.

  Returns
  -------
  list of Rows
      One list of rows per entry of :data:`ONEDIR_TABLES`.

  Raises
  ------
  ValueError
      If the stored issues are not the station's under ``cfg``, or a member
      has no finite density at a test issue.
  """
  predictions = run_dir / "cells" / cell.key / "predictions.npz"
  digest = stored_pits_digest(predictions)
  with np.load(predictions) as stored:
    issue, test = stored["issue"], stored["test"]
    pits, logpdf = stored["pits"], stored["logpdf"]
  series = load_series(cfg, cell)
  if not (
    np.array_equal(issue, series.issue) and np.array_equal(test, series.test)
  ):
    raise ValueError(
      f"cell {cell.key} must have stored the issues and test rows of its "
      f"station under these settings; got {len(issue)} issues against "
      f"{len(series.issue)}. Pass the configuration the run was computed "
      "under."
    )
  case = {"station": cell.station, "context_length": cell.context_length}
  timer = StepTimer(torch.device(device), {**case, "backend": cfg.backend})
  members, structures, ledger = onedir_logs(
    series, copula_data(pits), device, timer
  )
  mixture = to_numpy(mixture_log_density(torch.as_tensor(members)))
  tests = np.flatnonzero(test)
  if not np.isfinite(members[:, tests]).all():
    raise ValueError(
      f"Every one-direction vine of cell {cell.key} must have a finite "
      "density at every test issue; check the warm-up with the preflight "
      "stage"
    )
  for row in timer.rows:
    logger.info(
      "%s: %s %s, %.1f s, %s regressions",
      cell.key,
      row["step"],
      row["decomposition"],
      row["seconds"],
      row["regressions"],
    )
  logs = {ONEDIR_MIXTURE: mixture, ONEDIR_MEMBER: members[0]}
  cell_dir.mkdir(parents=True, exist_ok=True)
  np.savez(
    cell_dir / "logs.npz",
    allow_pickle=False,
    issue=issue,
    **logs,
    **{f"{ONEDIR_MIXTURE}_members": members},
  )
  # Read by the collect step, which checks that the run still holds these
  # PITs, the ones every other arm added to the cell read.
  (cell_dir / PITS_RECORD).write_text(
    json.dumps({"predictions_sha256": digest}, indent=2)
  )
  log_scores: Rows = [
    {**case, "issue": issue[i], "arm": arm, "joint_nll": float(v)}
    for arm, values in logs.items()
    for i, v in zip(tests, joint_nll(values[tests], logpdf[tests]), strict=True)
  ]
  member_rows: Rows = [
    {
      **case,
      "issue": issue[i],
      "decomposition": ONEDIR_MEMBER,
      "member": j,
      "copula_logpdf": float(members[j, i]),
    }
    for j in range(len(members))
    for i in tests
  ]
  d = pits.shape[1]
  regressions: Rows = [
    {
      **case,
      "structures": len(structures),
      "fitted": ledger.fitted,
      "requested": ledger.requested,
      # Two directions for each of the d (d - 1) / 2 pairs of every vine.
      "averaged": len(structures) * d * (d - 1),
    }
  ]
  release_gpu()
  return [log_scores, member_rows, regressions, timer.rows]


def check_outside(out: Path, run_dir: Path) -> None:
  """Refuse an output folder that is, holds or lies inside the run folder.

  Parameters
  ----------
  out : pathlib.Path
      The output folder.
  run_dir : pathlib.Path
      The run folder.

  Raises
  ------
  ValueError
      If ``out`` is ``run_dir``, lies in it or holds it.
  """
  out, run_dir = out.resolve(), run_dir.resolve()
  if out == run_dir or run_dir in out.parents or out in run_dir.parents:
    raise ValueError(
      f"the one-direction pass must write outside the run folder {run_dir}, "
      f"neither in it nor around it; got --out {out}"
    )


def add_onedir(
  cfg: ApplicationConfig,
  run_dir: Path,
  run: RunConfig,
  *,
  stations: tuple[int, ...] | None = None,
) -> int:
  """Write the one-direction log scores of a run's cells into ``run.out``.

  ``run.out`` mirrors the run: ``cells/<key>/`` per cell, each with its row
  tables (:data:`ONEDIR_TABLES`), ``logs.npz`` and a ``DONE`` marker, and a
  ``manifest.json`` holding the run's own signature, which
  :func:`check_signature` checks against ``cfg`` first. A cell already done
  in ``run.out`` is never computed again, so a pass that stopped is resumed
  by calling it again; nothing is written in ``run_dir``. ``run.shard``
  splits the cells as :func:`~npcc.experiments.application.runner.
  run_application` splits them, and every cell of the shard must be
  finished in the run before any is computed.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the run was computed under.
  run_dir : pathlib.Path
      The run folder, read only.
  run : RunConfig
      This pass's output folder, format, device and shard.
  stations : tuple of int, optional
      The stations; as in :func:`~npcc.experiments.application.runner.
      application_cells`.

  Returns
  -------
  int
      The number of cells computed.

  Raises
  ------
  ValueError
      If ``run.out`` is the run folder, lies in it or holds it, the run was
      computed under other settings, a selected cell is unfinished in the run,
      or ``run.out`` holds a manifest of another signature.
  """
  check_outside(run.out, run_dir)
  expected = check_signature(cfg, run_dir)
  cells = application_cells(cfg, stations)
  mine = cells
  if run.shard is not None:
    index, count = run.shard
    mine = [c for position, c in enumerate(cells) if position % count == index]
  unfinished = [
    c.key for c in mine if not (run_dir / "cells" / c.key / "DONE").exists()
  ]
  if unfinished:
    raise ValueError(
      f"the one-direction pass must be given finished cells; got "
      f"{len(unfinished)} unfinished in {run_dir}, such as {unfinished[0]}. "
      "Run it once the run's cells are done."
    )
  done = {c for c in mine if (run.out / "cells" / c.key / "DONE").exists()}
  device = run.device or cfg.device
  frames, _ = sweep(
    cells,
    lambda cell: compute_onedir_cell(
      cell,
      cfg,
      run_dir=run_dir,
      device=device,
      cell_dir=run.out / "cells" / cell.key,
    ),
    tables=ONEDIR_TABLES,
    run=run,
    signature=expected,
    study=STUDY,
    resume=True,
  )
  if run.shard is None:
    write_tables(
      dict(zip(ONEDIR_TABLES, frames, strict=True)), run.out, run.fmt
    )
  return len(mine) - len(done)


def with_onedir(
  tables: dict[str, pd.DataFrame],
  onedir_dir: Path,
  cells: Sequence[Cell],
  *,
  run_dir: Path,
  signature: str,
  fmt: str,
) -> dict[str, pd.DataFrame]:
  """Collected tables whose vine arms are the one-direction vines.

  The one-direction arms take the names of the averaged arms they pair with
  (:data:`ONEDIR_ARMS`), so every summary that pairs with the vine mixture
  -- the paired tables, Table A1-a, Figure A1-b -- reads its normalized
  density, the density of the draws ``draw_scores`` scores. The averaged
  arms stay, renamed with :data:`AVERAGED`, for the supplement. In
  ``members`` the one-direction members become ``vine`` and the averaged
  ones ``vine-averaged``. A cell at another ``L`` than
  :data:`~npcc.experiments.summary.application.A1_MAIN_LENGTH` may lack the
  one-direction scores: its averaged arms are renamed all the same, and
  its vine arms have no rows, so no table reads the averaged density as
  the vine's.

  Parameters
  ----------
  tables : dict of str to pandas.DataFrame
      The run's collected tables, from :func:`~npcc.experiments.application.
      runner.collect_cells`.
  onedir_dir : pathlib.Path
      The one-direction pass's output folder.
  cells : sequence of Cell
      The cells the tables were read from; each at
      :data:`~npcc.experiments.summary.application.A1_MAIN_LENGTH` must be
      done in ``onedir_dir``.
  run_dir : pathlib.Path
      The run folder, whose cells' ``predictions.npz`` every cell done in
      ``onedir_dir`` must have read (:func:`~npcc.experiments.summary.
      application.check_same_pits`).
  signature : str
      The run's signature, which ``onedir_dir``'s manifest must hold.
  fmt : str
      The format of the cells' tables.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``tables`` with ``log_scores`` and ``members`` relabeled and extended.

  Raises
  ------
  ValueError
      If ``onedir_dir`` holds no manifest or one of another signature, a
      cell at the main ``L`` is not done there, or a cell done there read
      other PITs than the run holds.
  """
  path = onedir_dir / "manifest.json"
  if not path.is_file() or (
    json.loads(path.read_text()).get("signature") != signature
  ):
    raise ValueError(
      f"the one-direction folder {onedir_dir} must hold the run's signature "
      "in its manifest.json; got another or none. Pass the folder the "
      "one-direction pass wrote for this run."
    )
  done = [c for c in cells if (onedir_dir / "cells" / c.key / "DONE").exists()]
  missing = [
    c.key for c in cells if c not in done and c.context_length == A1_MAIN_LENGTH
  ]
  if missing:
    raise ValueError(
      f"every cell read at L = {A1_MAIN_LENGTH} must hold its one-direction "
      f"log scores in {onedir_dir}; got {len(missing)} without them, such as "
      f"{missing[0]}. Run the one-direction pass on them, or collect without "
      "--onedir."
    )

  for c in done:
    check_same_pits(run_dir / "cells" / c.key, onedir_dir / "cells" / c.key)

  def read(name: str) -> pd.DataFrame:
    frames = [
      read_table(onedir_dir / "cells" / c.key / name, fmt) for c in done
    ]
    if not frames:
      return pd.DataFrame(columns=tables[name].columns)
    return pd.concat(frames, ignore_index=True).infer_objects()

  members = tables["members"]
  vine = ONEDIR_ARMS[ONEDIR_MEMBER]
  mine = read("members")
  mine = mine.assign(
    decomposition=vine, issue=mine["issue"].astype(members["issue"].dtype)
  )
  renamed = members["decomposition"].replace({vine: vine + AVERAGED})
  return {
    **tables,
    "log_scores": sorted_frame(
      onedir_as_vine(tables["log_scores"], read("log_scores")),
      ["station", "context_length", "issue", "arm"],
    ),
    "members": sorted_frame(
      pd.concat([members.assign(decomposition=renamed), mine]),
      ["station", "context_length", "issue", "decomposition", "member"],
    ),
  }
