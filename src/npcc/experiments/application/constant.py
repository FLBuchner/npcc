"""A1's constant copulas, from the arrays the finished cells stored, on a CPU.

``npcc-application constant --run RUN --out OUT`` reads every selected
finished cell and fits the constant copulas of
:mod:`npcc.experiments.constant` on the margins' PITs of the station's
training days with pseudo-observations (``series.training_rows()`` with
all three PITs, the rows the vine mixture's structures were drawn on),
once per cell; nothing is fitted again within the test year. These are
fewer than the training days the case counts report
(:func:`~npcc.experiments.application.runner.case_counts`): a station's
first training days have no forecast, so no PIT, until ``min_history`` of
them are verified (65 with ``min_history`` 64 and one pending row), and
the checks count the rest as ``training_days_with_pseudo_obs``. Then, per
cell:

- **Log score** on every test day, for each constant copula: its log
  density at the stored PITs plus the margins' stored log densities, as
  every other arm's. A density of zero, or one that is not finite, is
  reported (``copula_logpdf`` and ``joint_nll`` keep it, and the checks
  count it), never floored.
- **Draws** of the vine mixture and the Gaussian copula at the scored
  days, ``n_draws`` per day, from the random numbers every arm draws from
  (:func:`~npcc.experiments.application.forecast.common_uniforms`): the
  ``levels`` go through the copula's inverse Rosenblatt transform, and the
  ``choices`` pick the mixture's member as they pick the vine mixture's
  (:func:`~npcc.experiments.application.forecast.member_index`). The
  vine mixture's structures are drawn again as the cell drew them, from
  the same PITs and seed. Each draw goes through the margins' quantile
  function, :func:`margin_quantiles`, and is scored as the cell scores the
  other arms (:func:`~npcc.experiments.application.scores.score_draws`),
  and rescored as :mod:`~npcc.experiments.application.rescore` rescores
  them (the centered variogram score among them), with its own margins
  and under the independence arm's (the same-margins diagnostic).

**The margins' quantile function.** The cells did not keep the fitted
margins, but ``predictions.npz`` holds each test day's quantiles at
:data:`~npcc.experiments.application.forecast.LEVELS`, the read-out's
values. The read-out is a :class:`~npcc.core._quantile_table.QuantileTable`
of knots at the backend's native levels -- TimesFM's 0.1 to 0.9, which
are among those levels -- and its quantile function depends on the knots
alone. :func:`margin_quantiles` builds that table again from the stored
values at the knots, on the margin's own scale and transform, with no
smoothing, no slope floor and no clip at the margin's ``eps`` (the stored
knots are already smoothed and floored, after that clip), and evaluates its
quantile function, the one ``inverse_margins``
reaches through ``ConditionalMargin.icdf``. Two checks refuse a cell
before any score: the rebuilt table must give back every stored quantile
of every test day (:data:`QUANTILE_TOLERANCE`), and the independence
copula sent down the same path -- its draws are the uniforms themselves --
must give back the independence arm's stored draws
(:data:`~npcc.experiments.application.rescore.STORED_TOLERANCE`, the
float32 storage).

Every table carries ``context_length``, and is marked as added after the
results at ``L = 365`` (``added_after_l365``, and the name).
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc import create_backend
from npcc.core._quantile_table import QuantileTable
from npcc.core._transform import resolve_transform
from npcc.experiments import constant as const
from npcc.experiments._study import read_table
from npcc.experiments.application.config import load_config
from npcc.experiments.application.derived import derive
from npcc.experiments.application.forecast import (
  LEVELS,
  MARGINS,
  SAMPLED,
  common_uniforms,
  copula_data,
  member_index,
  scored_issues,
)
from npcc.experiments.application.rescore import (
  ADDED_MARKER,
  STORED_TOLERANCE,
  same_margins,
  triple_scores,
)
from npcc.experiments.application.runner import Cell, load_series
from npcc.experiments.application.scores import (
  CASE,
  CENTERED,
  INDEPENDENCE,
  VARIABLES,
  crps_column,
  date_block_interval,
  score_draws,
)
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.constant import (
  GAUSSIAN,
  SELECTION_CRITERION,
  TLL_VINE,
  VINE,
  ConstantSampler,
  constant_samplers,
  fit_constant,
  structure_json,
)
from npcc.experiments.scores import joint_nll
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.constant import clipped_flags, clipped_points
from npcc.experiments.study.runner import _draw_structures

if TYPE_CHECKING:
  from collections.abc import Sequence

  import pyvinecopulib as pv

  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.series import DailySeries

__all__ = [
  "ARM_NAMES",
  "CONFIG_VARIABLE",
  "QUANTILE_TOLERANCE",
  "ConstantCell",
  "constant_cell",
  "constant_cells",
  "constant_samplers_at",
  "knot_levels",
  "margin_quantiles",
  "readout_check",
  "readout_checks",
  "summarize_constant",
  "vine_structures",
]

logger = logging.getLogger(__name__)

#: Each constant copula's arm name in A1's tables.
ARM_NAMES: dict[str, str] = {
  VINE: "constant-vine",
  GAUSSIAN: "constant-gaussian",
  TLL_VINE: "constant-tll-vine",
}
#: How far a rebuilt table may be from a stored quantile, relative to
#: ``1 + |q|``: float64 rounding of the same arithmetic.
QUANTILE_TOLERANCE = 1e-9
#: How far from an end of a bounded support a stored knot is kept when the
#: table is rebuilt: ``float64``'s resolution, so that the transform stays
#: finite at a knot stored on the end itself. The margin clips at its own
#: ``eps`` before it smooths and floors its knots on the modeled scale, so
#: a stored knot may lie between ``eps`` and the end, and a clip at ``eps``
#: would move it and every quantile interpolated from it.
_KNOT_CLIP = float(torch.finfo(torch.float64).eps)
#: The arms each constant copula is paired with, the chain first: it is the
#: main comparison (npcc-paper PR #8, "Constant copulas").
_REFERENCES = ("chain-mixture", "vine-mixture", INDEPENDENCE)
#: The draw scores paired, beside the log score.
_DRAW_SCORES = (
  "energy",
  "variogram",
  CENTERED,
  *(crps_column(v) for v in DERIVED),
)


def knot_levels(cfg: ApplicationConfig, context_length: int) -> np.ndarray:
  """The probability levels of the margins' quantile-table knots.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under, which name the backend
      and its checkpoint.
  context_length : int
      ``L``, which enters the backend's settings.

  Returns
  -------
  numpy.ndarray
      The backend's native levels, or the subset the read-out keeps.

  Raises
  ------
  ValueError
      If the backend has no native levels: its knots are a normal grid,
      not among the stored levels.
  """
  spec = MARGINS[0]
  kept = spec.quantile_table_config.native_levels
  if kept is not None:
    return np.asarray(kept, dtype=np.float64)
  margin = create_backend(
    cfg.backend,
    transform=spec.transform,
    quantile_table_config=spec.quantile_table_config,
    eps=spec.eps,
    device="cpu",
    batch_size=cfg.batch_size,
    backend_kwargs=cfg.backend_kwargs(context_length),
  )
  # The read-out's own knots, which no public member gives.
  levels = margin._native_levels(torch.zeros((1, 1), dtype=torch.float64))
  if levels is None:
    raise ValueError(
      f"backend {cfg.backend!r} must have native quantile levels for its "
      "stored quantiles to be read as the read-out's knots; got a normal "
      "grid"
    )
  return levels.numpy().astype(np.float64)


def _knot_columns(knots: np.ndarray) -> np.ndarray:
  """The columns of :data:`LEVELS` that hold the knots."""
  at = np.searchsorted(LEVELS, knots)
  found = (at < len(LEVELS)) & (
    np.abs(LEVELS[np.minimum(at, len(LEVELS) - 1)] - knots) <= 1e-12
  )
  if not found.all():
    raise ValueError(
      f"knots must be among the stored levels; got {knots[~found].tolist()}"
    )
  return at


@dataclass(frozen=True)
class _Tables:
  """The rebuilt read-out of each modeled variable at some days."""

  tables: tuple[QuantileTable, ...]

  def icdf(self, u: np.ndarray) -> np.ndarray:
    """``(n, m, 3)`` uniforms to the variables' scales, per day ``n``."""
    out = np.empty_like(u, dtype=np.float64)
    for j, (table, spec) in enumerate(zip(self.tables, MARGINS, strict=True)):
      p = torch.tensor(u[..., j], dtype=torch.float64)
      out[..., j] = table.icdf(p).numpy() * spec.scale
    return out


def margin_quantiles(quantiles: np.ndarray, knots: np.ndarray) -> _Tables:
  """The margins' read-out, rebuilt from its stored values at the knots.

  Parameters
  ----------
  quantiles : numpy.ndarray, shape (n, len(LEVELS), 3)
      Stored quantiles at :data:`~npcc.experiments.application.forecast.
      LEVELS`, in the variables' units.
  knots : numpy.ndarray
      The read-out's knot levels (:func:`knot_levels`), among ``LEVELS``.

  Returns
  -------
  _Tables
      Its ``icdf(u)`` maps uniforms of shape ``(n, m, 3)`` through each
      day's quantile function, in the variables' units.
  """
  columns = _knot_columns(np.asarray(knots, dtype=np.float64))
  levels = torch.as_tensor(knots, dtype=torch.float64)
  tables = []
  for j, spec in enumerate(MARGINS):
    transform = resolve_transform(spec.transform)
    values = torch.as_tensor(quantiles[:, columns, j] / spec.scale)
    tables.append(
      QuantileTable(
        transform.forward(transform.clip(values, _KNOT_CLIP)),
        limit=spec.quantile_table_config.normal_limit,
        levels=levels,
        transform=transform,
        eps=spec.eps,
        smoothing=0.0,
        min_slope=0.0,
      )
    )
  return _Tables(tuple(tables))


def _relative_gap(got: np.ndarray, stored: np.ndarray) -> tuple[float, float]:
  """The largest absolute gap, and the largest gap over ``1 + |stored|``."""
  gap = np.abs(got - stored)
  return float(gap.max(initial=0.0)), float(
    (gap / (1.0 + np.abs(stored))).max(initial=0.0)
  )


@dataclass(frozen=True)
class ConstantCell:
  """One cell's constant-copula rows.

  Attributes
  ----------
  log_scores : pandas.DataFrame
      Per test day and constant copula: ``clipped`` (the day's PITs have
      a coordinate every copula clamps,
      :func:`~npcc.experiments.study.constant.clipped_flags`),
      ``copula_logpdf`` and ``joint_nll``.
  draw_scores : pandas.DataFrame
      Per scored day and sampled arm (the constant copulas', then the
      stored arms'): ``margins`` (``"own"`` or ``"independence"``), the
      cell's draw scores (:func:`~npcc.experiments.application.scores.
      score_draws`, own margins alone; the stored arms' as the cell stored
      them) and the rescored columns (:func:`~npcc.experiments.application.
      rescore.triple_scores`; the stored arms' from their float32 draws).
  structures : pandas.DataFrame
      Per member of each vine: its structure, and the mixture's criterion.
  pairs : pandas.DataFrame
      Per fitted pair copula of each vine: member, tree, edge, family,
      rotation and parameters
      (:meth:`~npcc.experiments.constant.ConstantCopulas.pairs`).
  checks : dict
      The training days with pseudo-observations, the constant copulas'
      data (``training_days_with_pseudo_obs``, not the case counts'
      ``training_days``); the two checks' largest gaps, the count of test
      days at which
      each constant copula's density is zero or not finite, and of those
      whose PITs every copula clamps (``clipped_test_days``,
      :func:`~npcc.experiments.study.constant.clipped_points`); for each
      vine, the test days and training days at which some pair's log
      density is at the floor of ``float64`` (``floor_<arm>``,
      ``floor_train_<arm>``) and the training days at which one is not
      finite (``nonfinite_train_<arm>``).
  seconds : float
      The cell's wall time.
  """

  log_scores: pd.DataFrame
  draw_scores: pd.DataFrame
  structures: pd.DataFrame
  pairs: pd.DataFrame
  checks: dict[str, object]
  seconds: float


def _case(cell: Cell, issues: np.ndarray) -> dict[str, object]:
  return {
    "station": cell.station,
    "context_length": cell.context_length,
    "issue": issues,
  }


def _training(series: DailySeries) -> tuple[np.ndarray, np.ndarray]:
  """T, RH and p's training mean and SD, as the rescore takes them."""
  training = series.y[series.training_rows(), : len(MODELED)]
  return np.nanmean(training, axis=0), np.nanstd(training, axis=0)


@dataclass(frozen=True)
class _Readout:
  """A cell's stored arrays, its rebuilt margins and the checks' gaps."""

  series: DailySeries
  pits: np.ndarray
  logpdf: np.ndarray
  tests: np.ndarray
  scored: np.ndarray
  draws: dict[str, np.ndarray]
  margins: _Tables
  choices: np.ndarray
  levels: np.ndarray
  gaps: dict[str, float]


def _readout(
  cfg: ApplicationConfig, cell: Cell, cell_dir: Path, knots: np.ndarray
) -> _Readout:
  """Read a cell's arrays and measure the two checks of its read-out.

  Check (a): the rebuilt read-out against every stored quantile; check
  (b): the independence copula through it against its stored draws. Only
  the gaps are measured here: :func:`_refuse` judges them. No score is read
  or computed.
  """
  series = load_series(cfg, cell)
  with np.load(cell_dir / "predictions.npz") as stored:
    issue, test = stored["issue"], stored["test"]
    pits, logpdf = stored["pits"], stored["logpdf"]
    quantiles = stored["quantiles"]
  if not (
    np.array_equal(issue, series.issue) and np.array_equal(test, series.test)
  ):
    raise ValueError(
      f"cell {cell.key} must have stored the issues and test rows of its "
      f"station under these settings; got {len(issue)} issues against "
      f"{len(series.issue)}"
    )
  tests = np.flatnonzero(test)
  scored = scored_issues(series)
  with np.load(cell_dir / "draws.npz") as stored:
    draw_issue = stored["issue"]
    variables = tuple(str(v) for v in stored["variables"])
    draws = {arm: stored[arm] for arm in SAMPLED}
  if variables != VARIABLES or not np.array_equal(
    draw_issue, series.issue[scored]
  ):
    raise ValueError(
      f"cell {cell.key}'s draws must be at its scored issues, on "
      f"{list(VARIABLES)}; got {len(draw_issue)} issues on {list(variables)}"
    )
  rebuilt = margin_quantiles(quantiles, knots)
  grid = np.broadcast_to(LEVELS[None, :, None], quantiles.shape)
  quantile_gap, quantile_rel = _relative_gap(rebuilt.icdf(grid), quantiles)
  margins = margin_quantiles(quantiles[np.searchsorted(tests, scored)], knots)
  choices, levels = common_uniforms(series, scored)
  d = levels.shape[-1]
  independence = margins.icdf(levels)
  stored_independence = draws[INDEPENDENCE][..., :d].astype(np.float64)
  draw_gap = np.abs(independence - stored_independence)
  draw_excess = float(
    (draw_gap - STORED_TOLERANCE * (1.0 + np.abs(stored_independence))).max()
  )
  return _Readout(
    series=series,
    pits=pits,
    logpdf=logpdf,
    tests=tests,
    scored=scored,
    draws=draws,
    margins=margins,
    choices=choices,
    levels=levels,
    gaps={
      "quantile_max_abs_diff": quantile_gap,
      "quantile_max_rel_diff": quantile_rel,
      "independence_draw_max_abs_diff": float(draw_gap.max()),
      "independence_draw_max_excess": draw_excess,
    },
  )


def _refuse(cell: Cell, gaps: dict[str, float]) -> None:
  """Refuse a cell whose read-out fails check (a) or check (b)."""
  if not gaps["quantile_max_rel_diff"] <= QUANTILE_TOLERANCE:
    raise ValueError(
      f"cell {cell.key}: the rebuilt quantile function must give back the "
      f"stored quantiles within {QUANTILE_TOLERANCE} * (1 + |q|); got a "
      f"gap of {gaps['quantile_max_abs_diff']} "
      f"({gaps['quantile_max_rel_diff']} relative)"
    )
  if gaps["independence_draw_max_excess"] > 0.0:
    raise ValueError(
      f"cell {cell.key}: the independence copula through the rebuilt "
      f"quantile function must give back its stored draws within "
      f"{STORED_TOLERANCE} * (1 + |x|); got a gap of "
      f"{gaps['independence_draw_max_abs_diff']}"
    )


def readout_check(
  cfg: ApplicationConfig, cell: Cell, cell_dir: Path, *, knots: np.ndarray
) -> dict[str, object]:
  """The two checks of a finished cell's read-out, with no score.

  The checks :func:`constant_cell` refuses a cell by, before any fit:
  (a) the margins' read-out rebuilt from the stored knots
  (:func:`margin_quantiles`) gives back every stored quantile within
  :data:`QUANTILE_TOLERANCE`, relative to ``1 + |q|``; (b) the
  independence copula through it gives back the independence arm's stored
  draws within :data:`~npcc.experiments.application.rescore.
  STORED_TOLERANCE`. Only ``predictions.npz`` and ``draws.npz`` are read,
  and no log score or draw score.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cell was computed under.
  cell : Cell
      The cell.
  cell_dir : pathlib.Path
      Its folder.
  knots : numpy.ndarray
      The margins' knot levels (:func:`knot_levels`).

  Returns
  -------
  dict
      ``station``, ``context_length``, the four gaps of
      :class:`ConstantCell`'s checks, and ``passed``, whether both checks
      pass.
  """
  gaps = _readout(cfg, cell, cell_dir, knots).gaps
  passed = (
    gaps["quantile_max_rel_diff"] <= QUANTILE_TOLERANCE
    and gaps["independence_draw_max_excess"] <= 0.0
  )
  return {
    "station": cell.station,
    "context_length": cell.context_length,
    **gaps,
    "passed": passed,
  }


def constant_cell(
  cfg: ApplicationConfig,
  cell: Cell,
  cell_dir: Path,
  fmt: str,
  *,
  criterion: str | None,
  knots: np.ndarray,
) -> ConstantCell:
  """The constant copulas of one finished cell, scored as its other arms.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cell was computed under.
  cell : Cell
      The cell.
  cell_dir : pathlib.Path
      Its folder, holding ``predictions.npz``, ``draws.npz`` and its
      tables.
  fmt : str
      The format of its tables.
  criterion : str or None
      The vine mixture's selection criterion; ``None`` fits the Gaussian
      copula and the TLL vine alone.
  knots : numpy.ndarray
      The margins' knot levels (:func:`knot_levels`).

  Returns
  -------
  ConstantCell
      Its rows.

  Raises
  ------
  ValueError
      If the stored arrays do not match the station's series, or a check of
      the margins' quantile function fails.
  """
  start = time.perf_counter()
  read = _readout(cfg, cell, cell_dir, knots)
  _refuse(cell, read.gaps)
  series, pits, logpdf = read.series, read.pits, read.logpdf
  tests, scored, draws = read.tests, read.scored, read.draws
  margins, choices, levels = read.margins, read.choices, read.levels
  n, m, d = levels.shape
  u = copula_data(pits)
  train = u[series.training_rows()]
  structures = vine_structures(cfg, cell, train)
  fitted = fit_constant(train, structures, criterion=criterion)

  logs = fitted.logpdf(u[tests])
  case = _case(cell, series.issue[tests])
  log_scores = pd.concat(
    [
      pd.DataFrame(
        {
          **case,
          "arm": ARM_NAMES[arm],
          "clipped": clipped_flags(u[tests]),
          "copula_logpdf": values,
          "joint_nll": joint_nll(values, logpdf[tests]),
        }
      )
      for arm, values in logs.items()
    ],
    ignore_index=True,
  )

  scale = np.nanstd(series.y[series.training_rows()], axis=0)
  mean3, scale3 = _training(series)
  observed = series.y[scored]
  members = member_index(choices, len(structures)).reshape(-1)
  frames: list[pd.DataFrame] = []
  sampled: dict[str, np.ndarray] = {}
  for arm in (a for a in const.SAMPLED if a in fitted.arms):
    copula = fitted.sample(arm, members, levels.reshape(-1, d)).reshape(n, m, d)
    if not ((copula >= 0.0) & (copula <= 1.0)).all():
      raise ValueError(f"The {ARM_NAMES[arm]} arm must draw in the unit cube")
    measured = margins.icdf(copula)
    sampled[ARM_NAMES[arm]] = measured
    full = np.concatenate([measured, derive(measured, MODELED, DERIVED)], -1)
    frame = score_draws(observed, full, scale)
    rescored = pd.DataFrame(triple_scores(measured, observed, mean3, scale3))
    frame = pd.concat(
      [frame, rescored.drop(columns=frame.columns, errors="ignore")], axis=1
    )
    frame.insert(0, "margins", "own")
    frame.insert(0, "arm", ARM_NAMES[arm])
    frames.append(frame)
  stored_scores = read_table(cell_dir / "draw_scores", fmt)
  reference = draws[INDEPENDENCE][..., :d].astype(np.float64)
  for arm in SAMPLED:
    measured = draws[arm][..., :d].astype(np.float64)
    rescored = pd.DataFrame(triple_scores(measured, observed, mean3, scale3))
    mine = stored_scores[stored_scores["arm"] == arm]
    if len(mine) != n:
      raise ValueError(
        f"cell {cell.key} must hold the {arm} arm's draw scores at its {n} "
        f"scored issues; got {len(mine)}"
      )
    kept = [c for c in mine.columns if c not in (*CASE, "arm")]
    frame = pd.concat(
      [
        mine[kept].reset_index(drop=True),
        rescored.drop(columns=kept, errors="ignore"),
      ],
      axis=1,
    )
    frame.insert(0, "margins", "own")
    frame.insert(0, "arm", arm)
    frames.append(frame)
  for arm, measured in {
    **sampled,
    **{a: draws[a][..., :d].astype(np.float64) for a in SAMPLED},
  }.items():
    ranked = (
      measured if arm == INDEPENDENCE else same_margins(measured, reference)
    )
    frame = pd.DataFrame(triple_scores(ranked, observed, mean3, scale3))
    frame.insert(0, "margins", INDEPENDENCE)
    frame.insert(0, "arm", arm)
    frames.append(frame)
  draw_scores = pd.concat(frames, ignore_index=True)
  draw_scores.insert(0, "issue", np.tile(series.issue[scored], len(frames)))
  draw_scores.insert(0, "context_length", cell.context_length)
  draw_scores.insert(0, "station", cell.station)

  rows = [
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "arm": ARM_NAMES[VINE],
      "member": j,
      "criterion": criterion,
      "structure": structure_json(s.structure),
    }
    for j, s in enumerate(fitted.members)
  ]
  rows.append(
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "arm": ARM_NAMES[TLL_VINE],
      "member": 0,
      "criterion": None,
      "structure": structure_json(fitted.tll_vine.structure),
    }
  )
  checks: dict[str, object] = {
    "station": cell.station,
    "context_length": cell.context_length,
    "test_days": len(tests),
    "scored_days": n,
    "training_days_with_pseudo_obs": int(np.isfinite(train).all(axis=1).sum()),
    "clipped_test_days": clipped_points(u[tests]),
    "structures": len(structures),
    "criterion": criterion,
    **read.gaps,
    **{
      f"nonfinite_{ARM_NAMES[arm]}": int((~np.isfinite(values)).sum())
      for arm, values in logs.items()
    },
    **{
      f"floor_{ARM_NAMES[arm]}": int(flags[1].sum())
      for arm, flags in fitted.broken(u[tests]).items()
      if arm != GAUSSIAN
    },
    **{
      f"{name}_train_{ARM_NAMES[arm]}": count
      for arm, counts in fitted.train_broken().items()
      for name, count in zip(("nonfinite", "floor"), counts, strict=True)
    },
  }
  pairs = fitted.pairs()
  pairs["arm"] = pairs["arm"].map(ARM_NAMES)
  pairs.insert(0, "context_length", cell.context_length)
  pairs.insert(0, "station", cell.station)
  return ConstantCell(
    log_scores=log_scores,
    draw_scores=draw_scores,
    structures=pd.DataFrame(rows),
    pairs=pairs,
    checks=checks,
    seconds=time.perf_counter() - start,
  )


def vine_structures(
  cfg: ApplicationConfig, cell: Cell, train: np.ndarray
) -> list[pv.RVineStructure]:
  """The vine mixture's structures, drawn again as the cell drew them.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cell was computed under.
  cell : Cell
      The cell.
  train : numpy.ndarray, shape (n, 3)
      Its copula data at the training rows, incomplete rows all NaN.

  Returns
  -------
  list of pyvinecopulib.RVineStructure
      Dissmann's first, then the drawn ones, in the mixture's order.
  """
  timer = StepTimer(torch.device("cpu"), {"station": cell.station})
  return _draw_structures(
    torch.as_tensor(train), cfg.k, cfg.base_seed, timer, cfg.backend, "vine"
  )


#: The environment variable naming the A1 configuration for
#: :func:`constant_samplers_at`, when none is given.
CONFIG_VARIABLE = "NPCC_A1_CONFIG"


def constant_samplers_at(
  cell_dir: Path, config: Path | None = None
) -> dict[str, ConstantSampler]:
  """A finished A1 cell's sampled constant copulas, from its folder.

  Fitted as the constant stage fits them, on the stored PITs of the
  station's training rows, the vine on the structures the cell drew.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's folder, ``s<station>_L<L>``, holding ``predictions.npz``.
  config : pathlib.Path, optional
      The A1 configuration the run was computed under; by default the file
      :data:`CONFIG_VARIABLE` names.

  Returns
  -------
  dict of str to ConstantSampler
      ``"constant-vine"`` and ``"constant-gaussian"``.

  Raises
  ------
  ValueError
      If no configuration is given or named, or the folder's name is not a
      cell's.
  """
  path = config if config is not None else os.environ.get(CONFIG_VARIABLE)
  if path is None:
    raise ValueError(
      f"constant_samplers_at must be given the A1 configuration, or "
      f"{CONFIG_VARIABLE} must name it; got neither"
    )
  match = re.fullmatch(r"s(\d+)_L(\d+)", cell_dir.name)
  if match is None:
    raise ValueError(
      f"cell_dir must be a cell's folder, s<station>_L<L>; got {cell_dir}"
    )
  cfg = load_config(Path(path))
  cell = Cell(int(match[1]), int(match[2]))
  series = load_series(cfg, cell)
  with np.load(cell_dir / "predictions.npz") as stored:
    pits = stored["pits"]
  train = copula_data(pits)[series.training_rows()]
  return constant_samplers(
    train, vine_structures(cfg, cell, train), criterion=SELECTION_CRITERION
  )


def _one(
  job: tuple[ApplicationConfig, Cell, Path, str, str | None, np.ndarray],
) -> ConstantCell:
  """:func:`constant_cell` in a worker process, on one thread."""
  torch.set_num_threads(1)
  cfg, cell, cell_dir, fmt, criterion, knots = job
  return constant_cell(
    cfg, cell, cell_dir, fmt, criterion=criterion, knots=knots
  )


def constant_cells(
  cfg: ApplicationConfig,
  cells_root: Path,
  cells: Sequence[Cell],
  fmt: str,
  *,
  criterion: str | None,
  knots: np.ndarray | None = None,
  workers: int = 1,
) -> dict[str, pd.DataFrame]:
  """Every selected cell's constant-copula rows, stacked.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under.
  cells_root : pathlib.Path
      The run's ``cells`` folder.
  cells : sequence of Cell
      The cells to read, each finished.
  fmt : str
      The format of the cells' tables.
  criterion : str or None
      The vine mixture's selection criterion.
  knots : numpy.ndarray, optional
      The margins' knot levels at every ``L``; by default the backend's
      own (:func:`knot_levels`), which needs the backend's package. A
      wrong one fails the first check.
  workers : int, default=1
      Cells computed at once, one process each.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``constant_log_scores``, ``constant_draw_scores``,
      ``constant_structures``, ``constant_pairs`` and ``constant_checks``
      (one row per cell, with its seconds).
  """
  lengths = sorted({c.context_length for c in cells})
  levels = {
    length: knot_levels(cfg, length)
    if knots is None
    else np.asarray(knots, dtype=np.float64)
    for length in lengths
  }
  jobs = [
    (cfg, c, cells_root / c.key, fmt, criterion, levels[c.context_length])
    for c in cells
  ]
  if workers <= 1:
    done = [_one(job) for job in jobs]
  else:
    with ProcessPoolExecutor(workers) as pool:
      done = list(pool.map(_one, jobs))
  checks = pd.DataFrame([{**d.checks, "seconds": d.seconds} for d in done])
  return {
    "constant_log_scores": pd.concat(
      [d.log_scores for d in done], ignore_index=True
    ),
    "constant_draw_scores": pd.concat(
      [d.draw_scores for d in done], ignore_index=True
    ),
    "constant_structures": pd.concat(
      [d.structures for d in done], ignore_index=True
    ),
    "constant_pairs": pd.concat([d.pairs for d in done], ignore_index=True),
    "constant_checks": checks,
  }


def _check_one(
  job: tuple[ApplicationConfig, Cell, Path, np.ndarray],
) -> dict[str, object]:
  """:func:`readout_check` in a worker process, on one thread."""
  torch.set_num_threads(1)
  cfg, cell, cell_dir, knots = job
  return readout_check(cfg, cell, cell_dir, knots=knots)


def readout_checks(
  cfg: ApplicationConfig,
  cells_root: Path,
  cells: Sequence[Cell],
  *,
  knots: np.ndarray | None = None,
  workers: int = 1,
) -> pd.DataFrame:
  """Every selected cell's read-out checks (:func:`readout_check`).

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under.
  cells_root : pathlib.Path
      The run's ``cells`` folder.
  cells : sequence of Cell
      The cells to check, each finished.
  knots : numpy.ndarray, optional
      The margins' knot levels at every ``L``; by default the backend's
      own (:func:`knot_levels`).
  workers : int, default=1
      Cells checked at once, one process each.

  Returns
  -------
  pandas.DataFrame
      One row per cell: its gaps and ``passed``.
  """
  levels = {
    length: knot_levels(cfg, length)
    if knots is None
    else np.asarray(knots, dtype=np.float64)
    for length in sorted({c.context_length for c in cells})
  }
  jobs = [(cfg, c, cells_root / c.key, levels[c.context_length]) for c in cells]
  if workers <= 1:
    rows = [_check_one(job) for job in jobs]
  else:
    with ProcessPoolExecutor(workers) as pool:
      rows = list(pool.map(_check_one, jobs))
  return pd.DataFrame(rows)


def _pairs(
  wide: pd.DataFrame, score: str, margins: str, length: int
) -> list[dict[str, object]]:
  """Each constant copula less each reference, and the two constants."""
  stations = wide.index.get_level_values("station").to_numpy()
  issues = wide.index.get_level_values("issue").to_numpy()
  means = wide.groupby(level="station").mean().mean()
  constants = [a for a in ARM_NAMES.values() if a in wide.columns]
  pairs = [(c, r) for c in constants for r in _REFERENCES if r in wide.columns]
  if {ARM_NAMES[VINE], ARM_NAMES[GAUSSIAN]} <= set(constants):
    pairs.append((ARM_NAMES[VINE], ARM_NAMES[GAUSSIAN]))
  rows: list[dict[str, object]] = []
  for minuend, subtrahend in pairs:
    diff = (wide[minuend] - wide[subtrahend]).to_numpy(dtype=np.float64)
    mean, low, high = date_block_interval(stations, issues, diff)
    rows.append(
      {
        ADDED_MARKER: True,
        "context_length": length,
        "score": score,
        "margins": margins,
        "minuend": minuend,
        "subtrahend": subtrahend,
        "n_cases": len(diff),
        "nonfinite": int((~np.isfinite(diff)).sum()),
        "minuend_mean": float(means[minuend]),
        "subtrahend_mean": float(means[subtrahend]),
        "mean": mean,
        "low": low,
        "high": high,
      }
    )
  return rows


def summarize_constant(
  tables: dict[str, pd.DataFrame], log_scores: pd.DataFrame
) -> dict[str, pd.DataFrame]:
  """The constant copulas' summary tables, per ``L``.

  Every difference is ``minuend - subtrahend``, paired within a case, with
  its date-block interval (:func:`~npcc.experiments.application.scores.
  date_block_interval` at its defaults) and the equal-station mean of each
  side: each constant copula less the chain mixture (the main comparison),
  the vine mixture and independence, and the vine mixture less the
  Gaussian copula. The log score is paired on every test day, also with
  ``recal`` where the cells hold it; the draw scores on the scored days,
  with their own margins and under the independence arm's. The vine
  mixture is the one the cells stored, the averaged vine of a run with a
  one-direction pass; the constant copulas less the one-direction vine
  are ``npcc-summary a1``'s ``table_a1a_supplement`` (every test day) and
  ``table_a1a_rh_lt100`` (the days below 100% relative humidity).

  Parameters
  ----------
  tables : dict of str to pandas.DataFrame
      :func:`constant_cells`'s tables.
  log_scores : pandas.DataFrame
      The cells' own ``log_scores`` table.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``summary_added_after_l365_constant_paired``: the differences, with
      ``score``, ``margins`` and ``nonfinite``, the cases whose difference
      is not finite (the interval is then ``nan``).
      ``summary_added_after_l365_constant_station_scores``: per ``L``, arm
      and station, the mean of every paired score of the constant copulas,
      own margins, in the long layout of ``npcc-summary a1``'s station
      means (``score``, ``value``).
      ``summary_added_after_l365_constant_checks``: per ``L``, the cells,
      the training days with pseudo-observations the copulas are fitted
      to (``training_days_with_pseudo_obs``), the checks' largest gaps, and the test days with a density of zero
      or one not finite, per constant copula.
  """
  constant_logs = tables["constant_log_scores"]
  draws = tables["constant_draw_scores"]
  stored = log_scores.assign(
    issue=pd.to_datetime(log_scores["issue"]).astype("datetime64[ns]")
  )
  mine = constant_logs.assign(
    issue=pd.to_datetime(constant_logs["issue"]).astype("datetime64[ns]")
  )
  logs = pd.concat(
    [stored[[*CASE, "arm", "joint_nll"]], mine[[*CASE, "arm", "joint_nll"]]],
    ignore_index=True,
  )
  rows: list[dict[str, object]] = []
  for length, group in logs.groupby("context_length"):
    wide = group.pivot(
      index=["station", "issue"], columns="arm", values="joint_nll"
    )
    rows.extend(_pairs(wide, "joint_nll", "own", int(length)))
    if "recal" in wide.columns:
      for arm in (a for a in ARM_NAMES.values() if a in wide.columns):
        diff = (wide[arm] - wide["recal"]).to_numpy(dtype=np.float64)
        mean, low, high = date_block_interval(
          wide.index.get_level_values("station").to_numpy(),
          wide.index.get_level_values("issue").to_numpy(),
          diff,
        )
        rows.append(
          {
            ADDED_MARKER: True,
            "context_length": int(length),
            "score": "joint_nll",
            "margins": "own",
            "minuend": arm,
            "subtrahend": "recal",
            "n_cases": len(diff),
            "nonfinite": int((~np.isfinite(diff)).sum()),
            "minuend_mean": float(
              wide[arm].groupby(level="station").mean().mean()
            ),
            "subtrahend_mean": float(
              wide["recal"].groupby(level="station").mean().mean()
            ),
            "mean": mean,
            "low": low,
            "high": high,
          }
        )
  for key, group in draws.groupby(["context_length", "margins"]):
    length, margins = cast("tuple[int, str]", key)
    for score in _DRAW_SCORES:
      if score not in group.columns or group[score].isna().all():
        continue
      wide = group.pivot(
        index=["station", "issue"], columns="arm", values=score
      )
      rows.extend(_pairs(wide, score, str(margins), int(length)))
  constants = list(ARM_NAMES.values())
  own = draws[(draws["margins"] == "own") & draws["arm"].isin(constants)]
  station_draws = own.groupby(["station", "context_length", "arm"])[
    list(_DRAW_SCORES)
  ].mean()
  station_logs = constant_logs.groupby(["station", "context_length", "arm"])[
    ["joint_nll"]
  ].mean()
  station = pd.concat(
    [
      station_logs.reset_index().melt(
        id_vars=["station", "context_length", "arm"],
        var_name="score",
        value_name="value",
      ),
      station_draws.reset_index().melt(
        id_vars=["station", "context_length", "arm"],
        var_name="score",
        value_name="value",
      ),
    ],
    ignore_index=True,
  )
  station.insert(0, ADDED_MARKER, True)
  checks = tables["constant_checks"]
  nonfinite = [c for c in checks.columns if c.startswith("nonfinite_")]
  per_length = (
    checks.groupby("context_length")
    .agg(
      cells=("station", "size"),
      test_days=("test_days", "sum"),
      scored_days=("scored_days", "sum"),
      training_days_with_pseudo_obs=("training_days_with_pseudo_obs", "sum"),
      clipped_test_days=("clipped_test_days", "sum"),
      quantile_max_abs_diff=("quantile_max_abs_diff", "max"),
      quantile_max_rel_diff=("quantile_max_rel_diff", "max"),
      independence_draw_max_abs_diff=("independence_draw_max_abs_diff", "max"),
      independence_draw_max_excess=("independence_draw_max_excess", "max"),
      seconds=("seconds", "sum"),
      **{c: (c, "sum") for c in nonfinite},
    )
    .reset_index()
  )
  per_length.insert(0, ADDED_MARKER, True)
  per_length["criterion"] = checks["criterion"].iloc[0] if len(checks) else None
  return {
    "summary_added_after_l365_constant_paired": pd.DataFrame(rows),
    "summary_added_after_l365_constant_station_scores": station,
    "summary_added_after_l365_constant_checks": per_length,
  }
