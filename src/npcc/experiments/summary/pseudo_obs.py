"""Each reported cell's pseudo-observations, for a copula fitted beside it.

A reference copula that does not depend on the covariates -- a constant
vine, a Gaussian copula -- is fitted on the training pseudo-observations
the other copula estimators of a cell were fitted on, and evaluated at the
margins' and at the truth's transforms of the cell's test points. A cell
stores the first two in
:data:`~npcc.experiments.study.runner.COPULA_DATA`; the third, which no
cell stores, its seeds draw again on the CPU, as
:func:`~npcc.experiments.study.runner.add_arms` draws its test design.
:func:`cell_pseudo_obs` reads all three for one cell, and
:func:`write_pseudo_obs` writes them for every cell a summary reads -- the
same ``--in``, ``--supersede`` and ``--adopt``, through
:func:`~npcc.experiments.summary.collect.collect`, so each cell's copy is
the one whose scores are reported -- into an output root of its own. It
fits nothing and writes nothing under an input. A second pass into the
same root writes every file again, so a pass repeated once a rerun has
finished picks up its cells.

**The file.** ``<out>/cells/<key>/pseudo_obs.npz`` (:data:`PSEUDO_OBS`;
``<out>/<part>/cells/<key>/`` for a labeled part) holds

- ``train``, float64 ``(n_train, d)``: the margins' out-of-fold transforms
  of the training rows, exactly as the cell's copula estimators received
  them, with the cell's ``pit_folds``. A forecasting cell's estimators are
  fitted on the whole series, test steps included, each step's transform
  read off the forecast issued before it; its ``train`` holds the rows a
  copula that is not refitted within the test part is fitted on: every
  step before the first test step with all ``d`` transforms, so the
  margins' warm-up rows, missing in every column, are left out. The vine
  structures are chosen on the same rows.
- ``test``, float64 ``(n_test, d)``: the margins' transforms of the test
  points, at which the stored margin log densities were evaluated.
- ``test_true``, float64 ``(n_test, d)``: the truth's transforms of the
  same points, at which every copula KL is evaluated.
- ``meta``, a JSON string: ``cell``, ``study``, ``part``, ``source_dir``
  (the run folder the cell was read from), ``source`` (``"fit"``: the
  cell's own margins, as stored), ``npcc_commit`` (the code the margins
  were fitted with, empty where the job exported none) and ``written_by``
  (the code that wrote this file), ``device``, ``setting``, ``n``, ``d``,
  ``pit_folds``, ``n_train``, ``n_test``, ``train_rows`` (the training
  rows kept, as half-open ``[start, stop)`` runs of row indices), ``clip``
  and ``truth_check`` (the check below).

**Clipping.** Every array is stored as the estimators received it. The
runner clamps each transform into ``[1e-10, 1 - 1e-10]`` (``clip``) before
any estimator sees it, and the margins' unclamped transforms are not kept
anywhere, so clamping at ``clip`` again changes nothing. Nothing clamps
further here: a pair copula's own ``eps`` is the consumer's to apply.

**The check.** The truth drawn again must be the truth the cell was scored
against. Its copula log density at ``test_true`` and its joint log density
at the test points are compared with those stored in the cell's ``points``
table, and the test covariates with the stored ones; each largest
difference must be within :data:`TRUTH_TOLERANCE`. The margins' stored
transforms (``u_<j>``), where the table holds them, are compared with
``test`` as well. A cell that fails is written under ``failed/`` instead
of ``cells/``, outside the set a consumer reads, and the pass exits with
an error once every cell is written.

**The check table.** ``<out>/pseudo_obs_check.csv``, one row per cell read:
``cell``, ``part``, ``source_dir``, ``status`` (``pass``, ``fail``, or
``unstored`` for a cell without ``COPULA_DATA``), ``reason``, the largest
differences, ``n_train`` and ``n_test``.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from npcc.experiments._study import (
  code_provenance,
  read_table,
  replace_file,
  replace_text,
)
from npcc.experiments.study import runner

if TYPE_CHECKING:
  from collections.abc import Sequence

  from npcc.experiments.study.config import Cell, StudyConfig
  from npcc.experiments.summary.collect import Collected

__all__ = [
  "PSEUDO_OBS",
  "PSEUDO_OBS_CHECK",
  "TRUTH_TOLERANCE",
  "PseudoObs",
  "cell_pseudo_obs",
  "read_pseudo_obs",
  "write_pseudo_obs",
]

logger = logging.getLogger(__name__)

#: The file each cell's pseudo-observations are written to.
PSEUDO_OBS = "pseudo_obs.npz"

#: The table of every cell's check, under the output root.
PSEUDO_OBS_CHECK = "pseudo_obs_check"

#: The largest difference between the truth drawn again and the cell's
#: stored values -- log densities and test covariates -- that passes. Both
#: are computed on the CPU by the same code from the same seeds, so a larger
#: one says the truth or its test design is not the one scored.
TRUTH_TOLERANCE = 1e-8

#: The check table's columns, in order.
_COLUMNS: tuple[str, ...] = (
  "cell",
  "part",
  "source_dir",
  "status",
  "reason",
  "true_copula_logpdf_diff",
  "true_logpdf_diff",
  "x_diff",
  "u_test_diff",
  "n_train",
  "n_test",
)


@dataclass(frozen=True)
class PseudoObs:
  """One cell's pseudo-observations, as :data:`PSEUDO_OBS` holds them.

  Attributes
  ----------
  train : numpy.ndarray, shape (n_train, d)
      The training transforms the cell's copula estimators were fitted on.
  test : numpy.ndarray, shape (n_test, d)
      The margins' transforms of the test points.
  test_true : numpy.ndarray, shape (n_test, d)
      The truth's transforms of the test points.
  meta : dict
      Where they come from; see the module's docstring.
  """

  train: np.ndarray
  test: np.ndarray
  test_true: np.ndarray
  meta: dict[str, object]


def _runs(rows: np.ndarray) -> list[list[int]]:
  """Ascending row indices as half-open ``[start, stop)`` runs."""
  out: list[list[int]] = []
  for row in rows.tolist():
    if out and out[-1][1] == row:
      out[-1][1] = row + 1
    else:
      out.append([row, row + 1])
  return out


def _train_rows(u: np.ndarray, test_rows: np.ndarray) -> np.ndarray:
  """The rows of a cell's stored ``u`` a constant copula is fitted on.

  Every row in an i.i.d. cell. In a forecasting cell, whose ``test_rows``
  are not empty, the rows before the first test step with all ``d``
  transforms.
  """
  if test_rows.size == 0:
    return np.arange(u.shape[0])
  before = u[: int(test_rows[0])]
  return np.flatnonzero(np.isfinite(before).all(axis=1))


def _largest(a: np.ndarray, b: np.ndarray) -> float:
  """The largest absolute difference of two arrays; infinite if unequal."""
  if a.shape != b.shape:
    return float("inf")
  if a.size == 0:
    return 0.0
  return float(np.abs(a - b).max())


def _truth_check(
  test: runner.TestDesign, points: pd.DataFrame
) -> dict[str, float]:
  """How far the truth drawn again is from the one the cell stored."""
  points = points.sort_values("test_index")
  columns = [f"x{k + 1}" for k in range(int(test.x.shape[1]))]
  x_diff = float("nan")
  if set(columns) <= set(points.columns):
    x_diff = _largest(test.x.numpy(), points[columns].to_numpy(np.float64))
  return {
    "true_copula_logpdf_diff": _largest(
      test.true_copula_logpdf.numpy(),
      points["true_copula_logpdf"].to_numpy(np.float64),
    ),
    "true_logpdf_diff": _largest(
      test.true_logpdf.numpy(), points["true_logpdf"].to_numpy(np.float64)
    ),
    "x_diff": x_diff,
  }


def _stored_u(points: pd.DataFrame, d: int) -> np.ndarray | None:
  """The margins' test transforms the cell's points table holds, if any."""
  columns = [f"u_{j}" for j in range(d)]
  if not set(columns) <= set(points.columns):
    return None
  return points.sort_values("test_index")[columns].to_numpy(np.float64)


def cell_pseudo_obs(
  cell: Cell,
  config: StudyConfig,
  cell_dir: Path,
  *,
  base_seed: int,
  fmt: str = "parquet",
  truths: runner.Truths = runner.DGPS,
) -> tuple[PseudoObs | None, dict[str, object]]:
  """Read one finished cell's pseudo-observations and check its truth.

  Parameters
  ----------
  cell : Cell
      The cell, as :func:`~npcc.experiments.study.runner.resolve_cells`
      gives it.
  config : StudyConfig
      A study, or a part of one, that holds the cell.
  cell_dir : pathlib.Path
      The folder to read it from, ``<run>/cells/<key>``.
  base_seed : int
      The run's base seed.
  fmt : str, default="parquet"
      The run's table format.
  truths : Truths, optional
      The DGP factory and test design.

  Returns
  -------
  PseudoObs, or None
      ``None`` for a cell without
      :data:`~npcc.experiments.study.runner.COPULA_DATA`, or one whose
      stored covariates its seeds no longer draw.
  dict
      Its row of the check table; see the module's docstring.
  """
  row: dict[str, object] = {
    "cell": cell.key,
    "status": "unstored",
    "reason": f"no {runner.COPULA_DATA}",
  }
  data = runner.read_copula_data(cell_dir)
  if data is None:
    return None, row
  try:
    fitted = runner._refit_inputs(  # noqa: SLF001 - the stored cell, read back
      cell, config, base_seed, torch.device("cpu"), truths, data
    )
  except ValueError as error:
    row |= {"status": "fail", "reason": str(error)}
    return None, row
  points = read_table(cell_dir / "points", fmt)
  check = _truth_check(fitted.test, points)
  test = data["u_test"].astype(np.float64)
  stored = _stored_u(points, cell.d)
  check["u_test_diff"] = float("nan") if stored is None else _largest(
    stored, test
  )
  rows = _train_rows(data["u"], data["test_rows"])
  train = data["u"][rows].astype(np.float64)
  # A table without per-margin transforms or covariates leaves them NaN.
  passed = max(v for v in check.values() if not math.isnan(v)) <= (
    TRUTH_TOLERANCE
  )
  row |= check | {
    "status": "pass" if passed else "fail",
    "reason": "" if passed else "the stored truth or test design differs",
    "n_train": int(train.shape[0]),
    "n_test": int(test.shape[0]),
  }
  meta: dict[str, object] = {
    "cell": cell.key,
    "study": config.name,
    "source": "fit",
    "npcc_commit": str(data["commit"]),
    "written_by": code_provenance()["npcc_commit"] or "",
    "device": str(data["device"]),
    "setting": cell.setting,
    "n": cell.n,
    "d": cell.d,
    "pit_folds": cell.pit_folds,
    "n_train": int(train.shape[0]),
    "n_test": int(test.shape[0]),
    "train_rows": _runs(rows),
    "clip": runner._TRIM,  # noqa: SLF001 - the runner's clamp, recorded
    "truth_check": check,
  }
  test_true = fitted.test.u_true.numpy().astype(np.float64)
  return PseudoObs(train, test, test_true, meta), row


def _save(path: Path, obs: PseudoObs) -> None:
  """Write ``obs`` to ``path`` whole, creating its folder."""
  path.parent.mkdir(parents=True, exist_ok=True)

  def write(partial: Path) -> None:
    with partial.open("wb") as f:
      np.savez(
        f,
        allow_pickle=False,
        train=obs.train,
        test=obs.test,
        test_true=obs.test_true,
        meta=np.array(json.dumps(obs.meta, sort_keys=True)),
      )

  replace_file(path, write)


def read_pseudo_obs(path: Path) -> PseudoObs | None:
  """Read a cell's :data:`PSEUDO_OBS`, as :func:`write_pseudo_obs` wrote it.

  Parameters
  ----------
  path : pathlib.Path
      The file, or the cell's folder under ``<out>/cells``.

  Returns
  -------
  PseudoObs, or None
      ``None`` where there is no file: a cell that stored no transforms,
      or one that failed its check.
  """
  if path.is_dir():
    path = path / PSEUDO_OBS
  if not path.exists():
    return None
  with np.load(path, allow_pickle=False) as stored:
    return PseudoObs(
      train=stored["train"],
      test=stored["test"],
      test_true=stored["test_true"],
      meta=json.loads(str(stored["meta"])),
    )


def _signature(source: Path) -> object:
  """The study signature a run folder's manifest holds, read only."""
  path = source / "manifest.json"
  if not path.exists():
    return None
  return json.loads(path.read_text()).get("signature")


def write_pseudo_obs(
  collected: Collected,
  configs: Sequence[StudyConfig],
  out: Path,
  *,
  base_seed: int,
  truths: runner.Truths = runner.DGPS,
) -> pd.DataFrame:
  """Write every collected cell's :data:`PSEUDO_OBS` under ``out``.

  Parameters
  ----------
  collected : Collected
      The cells a summary reads, each from the folder
      :func:`~npcc.experiments.summary.collect.collect` chose for it.
  configs : sequence of StudyConfig
      The study's parts; each cell must be one of theirs, and its run
      folder's signature that of the part holding it.
  out : pathlib.Path
      The output root, outside every input.
  base_seed : int
      The runs' base seed.
  truths : Truths, optional
      The DGP factory and test design.

  Returns
  -------
  pandas.DataFrame
      The check table, one row per collected cell, also written to
      ``out/pseudo_obs_check.csv`` with a count per status in
      ``out/pseudo_obs_check.json``.
  """
  index: dict[str, tuple[Cell, StudyConfig]] = {}
  for config in configs:
    for cell in runner.resolve_cells(config, base_seed, truths):
      index.setdefault(cell.key, (cell, config))
  rows: list[dict[str, object]] = []
  sources = collected.sources[["cell", "part", "source"]]
  for key, part, source in sources.itertuples(index=False):
    root = Path(str(source))
    where: dict[str, object] = {
      "cell": str(key),
      "part": str(part),
      "source_dir": str(root),
    }
    found = index.get(str(key))
    if found is None:
      rows.append(
        where | {"status": "fail", "reason": "no --config holds the cell"}
      )
      continue
    cell, config = found
    if _signature(root) != config.signature(base_seed):
      reason = f"{root} holds another study's signature or base seed"
      rows.append(where | {"status": "fail", "reason": reason})
      continue
    obs, row = cell_pseudo_obs(
      cell,
      config,
      root / "cells" / cell.key,
      base_seed=base_seed,
      fmt=collected.fmt,
      truths=truths,
    )
    rows.append(row | where)
    if row["status"] == "fail":
      logger.error("cell %s: %s; %s", key, row["reason"], row)
    if obs is None:
      continue
    obs.meta.update(part=str(part), source_dir=str(root))
    base = out / str(part) if str(part) else out
    ok = row["status"] == "pass"
    _save(base / ("cells" if ok else "failed") / cell.key / PSEUDO_OBS, obs)
    stale = base / ("failed" if ok else "cells") / cell.key / PSEUDO_OBS
    stale.unlink(missing_ok=True)
  table = pd.DataFrame(rows, columns=list(_COLUMNS))
  out.mkdir(parents=True, exist_ok=True)
  replace_text(out / f"{PSEUDO_OBS_CHECK}.csv", table.to_csv(index=False))
  counts = {str(k): int(v) for k, v in table["status"].value_counts().items()}
  replace_text(
    out / f"{PSEUDO_OBS_CHECK}.json", json.dumps(counts, indent=2) + "\n"
  )
  return table
