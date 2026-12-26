"""The constant copulas as arms of finished S1, S2 and S3 cells, on a CPU.

``python -m npcc.experiments.study.constant --in RUN [--in RERUN
--supersede RUN=RERUN --adopt vine-folds10] --config study.toml
--base-seed 317 --out NEW`` fits the constant copulas of
:mod:`npcc.experiments.constant` on each finished cell's training
pseudo-observations and scores them at its test points as every other arm
is scored, with no fit of a margin or of a regression. The cells are chosen
as ``npcc-summary`` chooses them, from the same ``--in``, ``--supersede``
and ``--adopt`` (:func:`~npcc.experiments.summary.collect.collect`), so a
rerun's copy of a cell is read where one exists. The vine mixture's
selection criterion is
:data:`~npcc.experiments.constant.SELECTION_CRITERION`; ``--criterion
none`` fits the Gaussian copula and the TLL vine alone.

**Inputs, per cell** (:func:`cell_transforms`). With ``--pseudo-obs
ROOT``, each cell's :data:`PSEUDO_OBS` is read from the root
``npcc-summary --pseudo-obs`` wrote it into, which must name the same run
folder, or the run an overlay copied
(:func:`~npcc.experiments.study.overlay.runs_copied`); otherwise from the cell itself. The training rows and the
margins' test transforms come from :data:`PSEUDO_OBS` where the cell holds
it (``train``, ``test`` and, where known, ``test_true``), and otherwise
from the runner's ``copula_data.npz``: ``u``, every row in S1 and S2 (the
``n`` cross-fitted transforms) and, in S3, the steps before the first test
step with all ``d`` transforms; and ``u_test``. The test transforms must
match the ``points`` table's ``u_<j>``. Where no true test transforms are
stored, they are drawn again from the study's configuration (``--config``,
one per part config, and ``--base-seed``) and checked against the truth's
copula log densities the cell's ``points`` table stored; without a
configuration, a cell gets the joint divergence alone. The vine arm's
structures come from the cell's ``members`` table, in its order
(:func:`vine_structures`).

**S3's recalibrated reference.** Where a cell holds :data:`RECAL_PITS`
(the transforms ``V = F(U | Z)`` of the recalibrated independence copula's
factors, as :func:`~npcc.experiments.study.runner.recal_pits` writes them;
:func:`read_recal_pits`) and the ``recal`` arm, the mixture and the
Gaussian copula are also fitted on ``V``: on the training steps' ``V`` at
the margins' transforms, and scored at the test steps', at the margins' and
at the true transforms. Each such arm's density
is recalibrated independence's times ``c(V)``, so its log ratio to the
truth is the ``recal`` arm's plus ``log c(V)``.

**Outputs.** Rows in the cell's own tables, as an added arm's
(:func:`~npcc.experiments.study.runner.add_arms`): ``scores`` at every test
size the cell scores (the mixture at every ``k``, as the vine mixture),
``pointwise``, ``members``, ``timing`` and ``arms``, under the
decomposition :data:`DECOMPOSITION` and the copula backends
:data:`BACKENDS` and :data:`RECAL_BACKENDS`, so that ``npcc-summary``
names them ``constant-vine``, ``constant-gaussian``,
``constant-tll-vine``, ``constant-recal-vine`` and
``constant-recal-gaussian``, and reads them with ``--arm constant``. The
``arms`` rows record the criterion in ``settings`` and count each arm's
test points whose density is zero or not finite (``nonfinite_fitted``,
``nonfinite_true``): such a point enters the scores as it is, never
floored; and they count the test points with a transform outside
``[EPS, 1 - EPS]``, where every copula of the cell clamps it, the chain's
and the vine's as well (``clipped_fitted``, ``clipped_true``;
:func:`clipped_points`). ``pointwise`` flags each such point (``clipped``,
``clipped_true``; :func:`clipped_flags`), for a summary to mask the same
points in every arm. They also count, for the two vines, the test points
and the training rows at which some fitted pair copula's log density is
at the floor of ``float64`` or, on the training rows, not finite
(``floor_fitted``, ``floor_true``, ``floor_train``, ``nonfinite_train``;
:meth:`~npcc.experiments.constant.ConstantCopulas.broken`). Every fitted
pair copula of the vines is a row of the cell's :data:`PAIRS` table: its
member, tree and edge, family, rotation and parameters, the TLL vine's
family alone; ``--out`` gathers them at its root (:func:`gather_pairs`). ``--out NEW`` writes a copy of every cell's tables,
the constant rows merged in and ``DONE`` last, under ``NEW/cells/<key>``,
for the summary to read with ``--supersede DIR=NEW`` for each input
``DIR``; ``--in-place`` merges them into the input cells. Either replaces an
earlier attempt's constant rows and writes ``arms`` last.
``NEW/constant.json`` lists the cells written and those left out, with the
reason, and the criterion.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.experiments._study import code_provenance, read_table, write_table
from npcc.experiments.constant import (
  CRITERIA,
  EPS,
  GAUSSIAN,
  SELECTION_CRITERION,
  TLL_VINE,
  VINE,
  ConstantCopulas,
  GaussianCopula,
  fit_constant,
  fit_mixture,
  log_mean_exp,
  pair_table_csv,
  structure_from_json,
  structure_json,
)
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.overlay import runs_copied

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

  import pyvinecopulib as pv

  from npcc.experiments.dgps import ConditionalDGP
  from npcc.experiments.study.config import Cell, StudyConfig
  from npcc.experiments.summary.collect import Adopted

__all__ = [
  "BACKENDS",
  "COPULA_DATA",
  "DECOMPOSITION",
  "PAIRS",
  "PSEUDO_OBS",
  "RECAL_BACKENDS",
  "RECAL_PITS",
  "Transforms",
  "add_constant",
  "cell_rows",
  "cell_transforms",
  "clipped_flags",
  "clipped_points",
  "gather_pairs",
  "main",
  "read_recal_pits",
  "read_transforms",
  "true_design",
  "vine_structures",
]

logger = logging.getLogger(__name__)

#: The decomposition every constant copula's rows carry.
DECOMPOSITION = "constant"
#: The copula backend of each constant copula on the margins' transforms.
BACKENDS: dict[str, str] = {
  VINE: "vine",
  GAUSSIAN: "gaussian",
  TLL_VINE: "tll-vine",
}
#: The copula backend of each constant copula on the recalibrated transforms.
RECAL_BACKENDS: dict[str, str] = {
  VINE: "recal-vine",
  GAUSSIAN: "recal-gaussian",
}
#: The file of a cell's training and test pseudo-observations.
PSEUDO_OBS = "pseudo_obs.npz"
#: The runner's file of what a cell's arms were fitted and scored on.
COPULA_DATA = "copula_data.npz"
#: The file of a cell's recalibrated transforms, S3's.
RECAL_PITS = "recal_pits.npz"
#: The recalibrated independence copula's decomposition.
_RECAL = "recal"
#: The columns of a ``scores`` row that describe the score, not the arm.
_SCORE_COLUMNS = ("k", "metric", "n_test", "value", "se")
#: The tables the constant rows are merged into, ``arms`` last.
_TABLES = ("pointwise", "members", "scores", "timing", "arms")
#: The table of every fitted pair copula of the constant vines, written
#: beside a cell's tables and, gathered, at the root of ``--out``.
PAIRS = "constant_pairs"
#: How far the stored test transforms may be from the ``points`` table's.
_TRANSFORM_TOL = 1e-9
#: How far a truth drawn again may put its copula log density from the
#: stored one, relative to ``1 + |stored|``.
_TRUTH_TOL = 1e-6


@dataclass(frozen=True)
class Transforms:
  """One cell's training and test transforms.

  Attributes
  ----------
  train : numpy.ndarray, shape (n_train, d)
      The training rows the copulas are fitted on, complete.
  test : numpy.ndarray, shape (n_test, d)
      The fitted transforms of the test points.
  test_true : numpy.ndarray, shape (n_test, d), or None
      Their true transforms, where stored.
  source : str
      The file they were read from.
  """

  train: np.ndarray
  test: np.ndarray
  test_true: np.ndarray | None
  source: str


def _checked(
  path: Path, train: np.ndarray, test: np.ndarray, true: np.ndarray | None
) -> Transforms:
  """Transforms of agreeing shapes, the training rows' incomplete dropped."""
  d = test.shape[1] if test.ndim == 2 else -1
  if (
    train.ndim != 2
    or train.shape[1] != d
    or (true is not None and true.shape != test.shape)
  ):
    raise ValueError(
      f"{path} must hold (n_train, d) and (n_test, d) arrays of one d; got "
      f"train {train.shape}, test {test.shape} and test_true "
      f"{None if true is None else true.shape}"
    )
  complete = train[np.isfinite(train).all(axis=1)]
  return Transforms(complete, test, true, path.name)


def read_transforms(path: Path) -> Transforms:
  """Read a cell's :data:`PSEUDO_OBS`.

  Parameters
  ----------
  path : pathlib.Path
      The ``.npz`` file, holding ``train`` and ``test`` and, where known,
      ``test_true``.

  Returns
  -------
  Transforms
      Its arrays, as float64, the training rows' incomplete ones dropped.

  Raises
  ------
  ValueError
      If ``train`` or ``test`` is missing, or the shapes do not agree.
  """
  with np.load(path, allow_pickle=False) as stored:
    names = set(stored.files)
    if not {"train", "test"} <= names:
      raise ValueError(f"{path} must hold train and test; got {sorted(names)}")
    train = np.asarray(stored["train"], dtype=np.float64)
    test = np.asarray(stored["test"], dtype=np.float64)
    true = (
      np.asarray(stored["test_true"], dtype=np.float64)
      if "test_true" in names
      else None
    )
  return _checked(path, train, test, true)


def read_recal_pits(path: Path) -> Transforms:
  """Read a cell's :data:`RECAL_PITS` as the transforms ``V`` are fitted on.

  The runner stores ``V`` at every step of the series
  (:func:`~npcc.experiments.study.runner.recal_pits`): ``v_fitted`` and
  ``v_true``, ``(T, d)``, at the margins' and at the true transforms, ``nan``
  where a factor forecasts nothing, and ``test_rows``, the test steps' rows.
  The training rows are the steps before the first test step at which every
  factor forecast, as for the runner's ``copula_data.npz``.

  Parameters
  ----------
  path : pathlib.Path
      The ``.npz`` file.

  Returns
  -------
  Transforms
      The training steps' ``v_fitted``, complete, and the test steps'
      ``v_fitted`` and ``v_true``, as float64.

  Raises
  ------
  ValueError
      If an array is missing, or a test step's ``V`` is not finite.
  """
  with np.load(path, allow_pickle=False) as stored:
    names = set(stored.files)
    need = {"v_fitted", "v_true", "test_rows"}
    if not need <= names:
      raise ValueError(f"{path} must hold {sorted(need)}; got {sorted(names)}")
    v_fitted = np.asarray(stored["v_fitted"], dtype=np.float64)
    v_true = np.asarray(stored["v_true"], dtype=np.float64)
    test_rows = np.asarray(stored["test_rows"], dtype=np.int64)
  if v_true.shape != v_fitted.shape or test_rows.size == 0:
    raise ValueError(
      f"{path} must hold v_fitted and v_true of one shape and some test "
      f"rows; got {v_fitted.shape}, {v_true.shape} and {test_rows.size} rows"
    )
  test, true = v_fitted[test_rows], v_true[test_rows]
  if not (np.isfinite(test).all() and np.isfinite(true).all()):
    raise ValueError(
      f"{path} must hold a finite V at every test step; got "
      f"{int((~np.isfinite(test)).any(axis=1).sum())} fitted and "
      f"{int((~np.isfinite(true)).any(axis=1).sum())} true rows that are not"
    )
  return _checked(path, v_fitted[: int(test_rows.min())], test, true)


def cell_transforms(cell_dir: Path) -> Transforms:
  """A cell's training rows and test transforms, from what it stored.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's folder.

  Returns
  -------
  Transforms
      From :data:`PSEUDO_OBS` where the cell holds it, otherwise from
      :data:`COPULA_DATA`: ``u``'s complete rows -- in a forecasting cell
      those before the first test step -- and ``u_test``.

  Raises
  ------
  ValueError
      If the cell holds neither file.
  """
  if (cell_dir / PSEUDO_OBS).is_file():
    return read_transforms(cell_dir / PSEUDO_OBS)
  path = cell_dir / COPULA_DATA
  if not path.is_file():
    raise ValueError(
      f"cell {cell_dir.name} must hold {PSEUDO_OBS} or {COPULA_DATA}, its "
      "training transforms; got neither. Its margins must be fitted again."
    )
  with np.load(path, allow_pickle=False) as stored:
    u = np.asarray(stored["u"], dtype=np.float64)
    test = np.asarray(stored["u_test"], dtype=np.float64)
    rows = np.asarray(stored["test_rows"])
  if len(rows):
    u = u[: int(rows[0])]
  return _checked(path, u, test, None)


def vine_structures(members: pd.DataFrame) -> list[pv.RVineStructure]:
  """The structures of a cell's vine arm, in its members' order.

  The vine arm is the decomposition ``vine``, or, where the cell holds it
  only in another training, such as ``vine-folds10``, that one, on its ICL
  backend (never the TLL vine). Every training of the vine draws the same
  structures, which is checked.

  Parameters
  ----------
  members : pandas.DataFrame
      The cell's ``members`` table.

  Returns
  -------
  list of pyvinecopulib.RVineStructure
      Dissmann's first, then the drawn ones.

  Raises
  ------
  ValueError
      If the cell holds no vine, two trainings disagree, or the vine is on
      two copula backends.
  """
  if members.empty:
    raise ValueError("members must hold the vine arm's rows; got none")
  label = members["decomposition"].astype(str)
  backend = members["copula_backend"].astype(str)
  vines = members[
    ((label == "vine") | label.str.fullmatch(r"vine-[^-]+"))
    & (backend != "tll")
    & members["structure"].notna()
  ]
  if vines.empty:
    raise ValueError(
      f"members must hold the vine arm's structures; got the arms "
      f"{sorted(set(label))}"
    )
  if vines["copula_backend"].nunique() != 1:
    raise ValueError(
      f"the vine arm must be on one copula backend; got "
      f"{sorted(vines['copula_backend'].astype(str).unique())}"
    )
  drawn = {
    str(name): tuple(group.sort_values("member")["structure"].astype(str))
    for name, group in vines.groupby("decomposition")
  }
  if len(set(drawn.values())) != 1:
    raise ValueError(
      f"every training of the vine must hold the same structures; got "
      f"different ones for {sorted(drawn)}"
    )
  chosen = "vine" if "vine" in drawn else sorted(drawn)[0]
  return [structure_from_json(s) for s in drawn[chosen]]


def true_design(
  config: StudyConfig, cell: Cell, base_seed: int
) -> tuple[np.ndarray, np.ndarray]:
  """A cell's true test transforms, drawn again on the CPU.

  Parameters
  ----------
  config : StudyConfig
      The study the cell belongs to.
  cell : Cell
      The cell, its truth resolved.
  base_seed : int
      The run's base seed.

  Returns
  -------
  u_true : numpy.ndarray, shape (n_test, d)
      The true transforms, clamped as the runner clamps them.
  true_copula_logpdf : numpy.ndarray, shape (n_test,)
      The truth's copula log density there, to check against the cell's.
  """
  from npcc.experiments.study.runner import (
    DGPS,
    _series_design,
    _test_design,
    cell_seeds,
    draw_truth,
  )

  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(torch.device("cpu"), cell.axes())
  if cell.setting == "forecasting":
    test = _series_design(cell, config, seeds, timer, DGPS)[4]
  else:
    truth = cast("ConditionalDGP", draw_truth(cell, seeds["truth"], DGPS))
    test = _test_design(truth, config, seeds["test"], timer, DGPS.test_points)
  return test.u_true.numpy(), test.true_copula_logpdf.numpy()


def _labels(scores: pd.DataFrame, key: str) -> dict[str, object]:
  """The cell's axis columns, read off any of its ``scores`` rows."""
  if scores.empty:
    raise ValueError(f"cell {key} must hold scores to add an arm to; got none")
  drop = {*_SCORE_COLUMNS, "decomposition", "copula_backend", "part"}
  row = scores.iloc[0]
  return {str(c): row[c] for c in scores.columns if c not in drop}


def _score_rows(
  labels: dict[str, object],
  backend: str,
  joint: np.ndarray,
  copula: np.ndarray | None,
  sizes: Sequence[int],
) -> list[dict[str, object]]:
  """The ``scores`` rows of one arm, as the runner writes them.

  ``joint`` and ``copula`` are the members' log ratios to the truth,
  ``(k, n_test)``; the mixture of the first ``k`` is scored for every
  ``k``, each divergence the negated mean of its log ratios.
  """
  rows: list[dict[str, object]] = []
  for k in range(1, joint.shape[0] + 1):
    metrics = {"kl": log_mean_exp(joint[:k])}
    if copula is not None:
      metrics["copula_kl"] = log_mean_exp(copula[:k])
    for metric, ratio in metrics.items():
      for size in sizes:
        head = ratio[:size]
        rows.append(
          {
            **labels,
            "decomposition": DECOMPOSITION,
            "copula_backend": backend,
            "k": k,
            "metric": metric,
            "n_test": int(head.shape[0]),
            "value": float(-head.mean()),
            "se": float(head.std(ddof=1) / math.sqrt(head.shape[0])),
          }
        )
  return rows


def _pointwise_rows(
  key: str,
  backend: str,
  joint: np.ndarray,
  copula: np.ndarray | None,
  points: tuple[np.ndarray, np.ndarray | None],
) -> pd.DataFrame:
  """The ``pointwise`` rows of one arm: each member's log ratios.

  ``clipped`` and ``clipped_true`` flag the test points whose transforms,
  fitted and true, :func:`clipped_flags` marks; ``clipped_true`` is missing
  where the true transforms are.
  """
  k, n = joint.shape
  fitted = clipped_flags(points[0])
  true = (
    np.full(n, pd.NA, dtype=object)
    if points[1] is None
    else clipped_flags(points[1])
  )
  return pd.DataFrame(
    {
      "cell": key,
      "decomposition": DECOMPOSITION,
      "copula_backend": backend,
      "member": np.repeat(np.arange(k), n),
      "test_index": np.tile(np.arange(n), k),
      "log_ratio": joint.reshape(-1),
      "copula_log_ratio": (
        np.full(k * n, np.nan) if copula is None else copula.reshape(-1)
      ),
      "clipped": pd.array(np.tile(fitted, k), dtype="boolean"),
      "clipped_true": pd.array(np.tile(true, k), dtype="boolean"),
    }
  )


def clipped_flags(u: np.ndarray) -> np.ndarray:
  """Whether each point has a coordinate outside ``[EPS, 1 - EPS]``.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      Copula arguments.

  Returns
  -------
  numpy.ndarray of bool, shape (n,)
      ``True`` where a coordinate is below ``EPS`` or above ``1 - EPS``.
  """
  return np.any((u < EPS) | (u > 1.0 - EPS), axis=1, keepdims=False).reshape(-1)


def clipped_points(u: np.ndarray) -> int:
  """The points with a coordinate outside ``[EPS, 1 - EPS]``.

  Every copula of the cell, constant or not, clamps its arguments there
  (:data:`~npcc.experiments.constant.EPS`), so these are the points whose
  density is read at a moved argument.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      Copula arguments.

  Returns
  -------
  int
      The number of rows with a coordinate below ``EPS`` or above
      ``1 - EPS``.
  """
  return int(clipped_flags(u).sum())


def _nonfinite(logs: np.ndarray) -> int:
  """The test points at which some member's density is zero or not finite."""
  return int((~np.isfinite(logs)).any(axis=0).sum())


def _recal_ratios(
  pointwise: pd.DataFrame, key: str, n: int
) -> tuple[np.ndarray, np.ndarray]:
  """The recalibrated independence arm's log ratios, ``(n,)`` each."""
  rows = pointwise[pointwise["decomposition"].astype(str) == _RECAL]
  if rows.empty or rows["member"].nunique() != 1 or len(rows) != n:
    raise ValueError(
      f"cell {key} must hold one member of the recal arm at its {n} test "
      f"points for the recalibrated constant copulas; got {len(rows)} rows"
    )
  rows = rows.sort_values("test_index")
  return (
    rows["log_ratio"].to_numpy(dtype=np.float64),
    rows["copula_log_ratio"].to_numpy(dtype=np.float64),
  )


def _ratios(
  copulas: ConstantCopulas, arm: str, u: np.ndarray, base: np.ndarray
) -> np.ndarray:
  """One arm's ``(k, n)`` log densities at ``u``, ``base`` added."""
  if arm == VINE:
    return copulas.member_logpdf(u) + base
  return (copulas.logpdf(u)[arm] + base)[None]


def _described(copulas: ConstantCopulas, arm: str) -> list[str | None]:
  """Each member's structure as JSON, ``None`` for the Gaussian copula."""
  if arm == VINE:
    return [structure_json(m.structure) for m in copulas.members]
  if arm == TLL_VINE:
    return [structure_json(copulas.tll_vine.structure)]
  return [None]


def cell_rows(
  cell_dir: Path,
  fmt: str,
  *,
  criterion: str | None,
  truth: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
  transforms: Path | None = None,
) -> dict[str, pd.DataFrame]:
  """The constant copulas' rows of one finished cell, for every table.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's folder.
  fmt : str
      The format of its tables, ``"parquet"`` or ``"csv"``.
  criterion : str or None
      The vine mixture's selection criterion, one of
      :data:`~npcc.experiments.constant.CRITERIA`; ``None`` fits no
      mixture.
  truth : callable, optional
      Draws the cell's true test transforms and the truth's copula log
      densities there (:func:`true_design`), where the cell stored no
      ``test_true``. ``None``: such a cell gets the joint divergence alone.
  transforms : pathlib.Path, optional
      The cell's :data:`PSEUDO_OBS` where it is written elsewhere, as
      ``npcc-summary --pseudo-obs`` writes it; by default the cell's own
      files (:func:`cell_transforms`).

  Returns
  -------
  dict of str to pandas.DataFrame
      The new rows of ``pointwise``, ``members``, ``scores``, ``timing``
      and ``arms``.

  Raises
  ------
  ValueError
      If an input is missing or does not match the cell's tables.
  """
  key = cell_dir.name
  stored = (
    cell_transforms(cell_dir)
    if transforms is None
    else read_transforms(transforms)
  )
  points = read_table(cell_dir / "points", fmt).sort_values("test_index")
  scores = read_table(cell_dir / "scores", fmt)
  n, d = stored.test.shape
  if len(points) != n:
    raise ValueError(
      f"cell {key}'s {stored.source} must hold one test row per point of "
      f"its points table; got {n} against {len(points)}"
    )
  columns = [f"u_{j}" for j in range(d)]
  if set(columns) <= set(points.columns):
    gap = np.abs(points[columns].to_numpy(dtype=np.float64) - stored.test)
    if not gap.max(initial=0.0) <= _TRANSFORM_TOL:
      raise ValueError(
        f"cell {key}'s {stored.source} test transforms must be the points "
        f"table's u_<j>; got a gap of {gap.max()}"
      )
  margin = points["margin_logpdf"].to_numpy(dtype=np.float64)
  true_joint = points["true_logpdf"].to_numpy(dtype=np.float64)
  true_copula = points["true_copula_logpdf"].to_numpy(dtype=np.float64)
  u_true = stored.test_true
  if u_true is None and truth is not None:
    u_true, redrawn = truth()
    gap = np.abs(redrawn - true_copula) / (1.0 + np.abs(true_copula))
    if not gap.max(initial=0.0) <= _TRUTH_TOL:
      raise ValueError(
        f"cell {key}'s truth drawn again must give the copula log densities "
        f"its points table stored; got a relative gap of {gap.max()}. Pass "
        "the configuration and base seed the run used."
      )
  structures = vine_structures(read_table(cell_dir / "members", fmt))
  labels = _labels(scores, key)
  sizes = sorted({int(s) for s in scores["n_test"]})
  timer = StepTimer(torch.device("cpu"), labels)
  provenance = code_provenance()
  finished = datetime.now().astimezone().isoformat(timespec="seconds")
  out: dict[str, list[pd.DataFrame]] = {name: [] for name in (*_TABLES, PAIRS)}

  def record(
    arm: str,
    backend: str,
    joint: np.ndarray,
    copula: np.ndarray | None,
    described: list[str | None],
    source: str,
    points: tuple[np.ndarray, np.ndarray | None],
    copulas: ConstantCopulas,
  ) -> None:
    fitted_broken = copulas.broken(points[0])[arm]
    true_broken = None if points[1] is None else copulas.broken(points[1])[arm]
    train = copulas.train_broken().get(arm)
    out["scores"].append(
      pd.DataFrame(_score_rows(labels, backend, joint, copula, sizes))
    )
    out["pointwise"].append(
      _pointwise_rows(key, backend, joint, copula, points)
    )
    out["members"].append(
      pd.DataFrame(
        {
          "cell": key,
          "decomposition": DECOMPOSITION,
          "copula_backend": backend,
          "member": np.arange(len(described)),
          "order": None,
          "structure": described,
        }
      )
    )
    settings = {
      "criterion": criterion if arm == VINE else None,
      "transforms": source,
    }
    row = {
      **labels,
      "decomposition": DECOMPOSITION,
      "copula_backend": backend,
      "training": None,
      "settings": json.dumps(settings, sort_keys=True),
      "arm_key": None,
      "status": "done",
      "added": True,
      "margins": "stored",
      "commit": provenance["npcc_commit"],
      "uncommitted": json.dumps(provenance["uncommitted"]),
      "device": "cpu",
      "device_name": "cpu",
      "finished": finished,
      "nonfinite_fitted": _nonfinite(joint),
      "nonfinite_true": None if copula is None else _nonfinite(copula),
      "clipped_fitted": clipped_points(points[0]),
      "clipped_true": None if points[1] is None else clipped_points(points[1]),
      "floor_fitted": int(fitted_broken[1].sum()),
      "floor_true": None if true_broken is None else int(true_broken[1].sum()),
      "nonfinite_train": None if train is None else train[0],
      "floor_train": None if train is None else train[1],
    }
    out["arms"].append(pd.DataFrame([row]))
    if arm != GAUSSIAN:
      pairs = copulas.pairs()
      pairs = pairs[pairs["arm"] == arm].drop(columns="arm")
      out["constant_pairs"].append(
        pairs.assign(
          cell=key, decomposition=DECOMPOSITION, copula_backend=backend
        )
      )

  with timer.step("copula_fit", decomposition=DECOMPOSITION):
    fitted = fit_constant(stored.train, structures, criterion=criterion)
  for arm in fitted.arms:
    backend = BACKENDS[arm]
    with timer.step(
      "copula_eval", decomposition=DECOMPOSITION, copula_backend=backend
    ):
      joint = _ratios(fitted, arm, stored.test, margin - true_joint)
      copula = (
        None if u_true is None else _ratios(fitted, arm, u_true, -true_copula)
      )
    record(
      arm,
      backend,
      joint,
      copula,
      _described(fitted, arm),
      stored.source,
      (stored.test, u_true),
      fitted,
    )

  if (cell_dir / RECAL_PITS).is_file():
    recal = read_recal_pits(cell_dir / RECAL_PITS)
    if recal.test.shape != stored.test.shape:
      raise ValueError(
        f"cell {key}'s {RECAL_PITS} must hold its {n} test points in d = "
        f"{d}; got {recal.test.shape}"
      )
    pointwise = read_table(cell_dir / "pointwise", fmt)
    recal_joint, recal_copula = _recal_ratios(pointwise, key, n)
    with timer.step("copula_fit", decomposition=DECOMPOSITION, member=1):
      members = (
        ()
        if criterion is None
        else tuple(fit_mixture(recal.train, structures, criterion=criterion))
      )
      on_v = ConstantCopulas(
        members=members,
        criterion=criterion,
        gaussian=GaussianCopula.from_data(recal.train),
        tll_vine=fitted.tll_vine,
      )
    for arm in (a for a in on_v.arms if a in RECAL_BACKENDS):
      joint = _ratios(on_v, arm, recal.test, recal_joint)
      copula = (
        None
        if recal.test_true is None
        else _ratios(on_v, arm, recal.test_true, recal_copula)
      )
      record(
        arm,
        RECAL_BACKENDS[arm],
        joint,
        copula,
        _described(on_v, arm),
        RECAL_PITS,
        (recal.test, recal.test_true),
        on_v,
      )
  frames = {
    name: pd.concat(parts, ignore_index=True)
    for name, parts in out.items()
    if name != "timing"
  }
  frames["timing"] = pd.DataFrame(timer.rows)
  return frames


def _merge(
  source: Path, new: dict[str, pd.DataFrame], dest: Path, fmt: str
) -> None:
  """Write ``source``'s tables with the constant rows into ``dest``.

  An earlier attempt's constant rows are replaced, every other row is kept
  in its order, and ``arms`` is written last.
  """
  write_table(new[PAIRS], dest / PAIRS, fmt)
  for name in _TABLES:
    old = read_table(source / name, fmt)
    if not old.empty and "decomposition" in old.columns:
      old = old[old["decomposition"].astype(str) != DECOMPOSITION]
    write_table(
      pd.concat([old, new[name]], ignore_index=True), dest / name, fmt
    )


@dataclass(frozen=True)
class _Job:
  """One cell to add the constant copulas to."""

  source: Path
  dest: Path
  fmt: str
  criterion: str | None
  config: StudyConfig | None
  cell: Cell | None
  base_seed: int | None
  transforms: Path | None


def _run(job: _Job) -> str:
  """Add the constant copulas to one cell, writing into ``job.dest``."""
  torch.set_num_threads(1)
  config, cell, seed = job.config, job.cell, job.base_seed
  truth = None
  if config is not None and cell is not None and seed is not None:
    study, at, base = config, cell, seed

    def truth() -> tuple[np.ndarray, np.ndarray]:
      return true_design(study, at, base)

  new = cell_rows(
    job.source,
    job.fmt,
    criterion=job.criterion,
    truth=truth,
    transforms=job.transforms,
  )
  if job.dest != job.source:
    if job.dest.exists():
      shutil.rmtree(job.dest)
    shutil.copytree(
      job.source,
      job.dest,
      ignore=shutil.ignore_patterns("DONE", "*.npz", ".*"),
    )
  _merge(job.source, new, job.dest, job.fmt)
  if job.dest != job.source:
    (job.dest / "DONE").touch()
  return job.source.name


def add_constant(
  dirs: Sequence[Path],
  fmt: str,
  *,
  criterion: str | None,
  out: Path | None,
  labels: Sequence[str] | None = None,
  supersede: Sequence[tuple[Path, Path]] = (),
  adopt: Sequence[Adopted] = (),
  configs: Sequence[StudyConfig] = (),
  base_seed: int | None = None,
  cells: Sequence[str] | None = None,
  workers: int = 1,
  pseudo_obs: Path | None = None,
  dims: Sequence[int] | None = None,
) -> dict[str, object]:
  """Add the constant copulas to the finished cells a summary would read.

  Parameters
  ----------
  dirs : sequence of pathlib.Path
      The study's output directories.
  fmt : str
      The format of the cells' tables.
  criterion : str or None
      The vine mixture's selection criterion; ``None`` fits no mixture.
  out : pathlib.Path or None
      A new folder for each cell's merged tables, ``out/cells/<key>``;
      ``None`` merges them into the input cells.
  labels : sequence of str, optional
      As :func:`~npcc.experiments.summary.collect.collect` takes them.
  supersede : sequence of (pathlib.Path, pathlib.Path), default=()
      As :func:`~npcc.experiments.summary.collect.collect` takes them.
  adopt : sequence of Adopted, default=()
      As :func:`~npcc.experiments.summary.collect.collect` takes them.
  configs : sequence of StudyConfig, default=()
      The study's configurations, to draw the true test transforms again;
      a cell of none of them gets the joint divergence alone.
  base_seed : int, optional
      The run's base seed, with ``configs``.
  cells : sequence of str, optional
      The keys to write; every cell read by default.
  workers : int, default=1
      Cells computed at once, one process each.
  pseudo_obs : pathlib.Path, optional
      The root ``npcc-summary --pseudo-obs`` wrote: each cell's
      transforms are read from ``<root>[/<part>]/cells/<key>/``
      :data:`PSEUDO_OBS`, which must have been written from the same run
      folder. A cell without one there -- unstored, or failed its check --
      is left out.
  dims : sequence of int, optional
      The dimensions ``d`` whose cells to write; every one by default.

  Returns
  -------
  dict
      ``written``, the keys written; ``left_out``, each key left out with
      the reason; and ``criterion``.

  Raises
  ------
  ValueError
      If the criterion is unknown, ``out`` lies inside an input directory,
      or two parts hold one key and ``out`` is given.
  """
  from npcc.experiments.summary.collect import (
    collect,
  )

  if criterion is not None and criterion not in CRITERIA:
    raise ValueError(f"criterion must be one of {CRITERIA}; got {criterion!r}")
  collected = collect(
    dirs,
    ("cells", "members"),
    fmt,
    labels=labels,
    supersede=supersede,
    adopt=adopt,
  )
  sources = collected.sources
  if cells is not None:
    sources = sources[sources["cell"].isin(list(cells))]
  if dims is not None:
    wanted = "|".join(f"__d{int(d)}__" for d in dims)
    sources = sources[sources["cell"].astype(str).str.contains(wanted)]
  if out is not None:
    resolved = out.resolve()
    for root in dirs:
      inside = Path(root).resolve()
      if resolved == inside or inside in resolved.parents:
        raise ValueError(f"out must lie outside every input; got {out}")
    if sources["cell"].duplicated().any():
      raise ValueError(
        "out must receive each key once; got a key in two parts. Run once "
        "per part."
      )
  index: dict[str, tuple[StudyConfig, Cell]] = {}
  if configs and base_seed is not None:
    from npcc.experiments.study.runner import (
      resolve_cells,
    )

    for config in configs:
      for cell in resolve_cells(config, base_seed):
        index.setdefault(cell.key, (config, cell))
  jobs: list[_Job] = []
  left_out: dict[str, str] = {}
  for key, part, source in sources[["cell", "part", "source"]].itertuples(
    index=False
  ):
    cell_dir = Path(str(source)) / "cells" / str(key)
    transforms = None
    if pseudo_obs is not None:
      base = pseudo_obs / str(part) if str(part) else pseudo_obs
      transforms = base / "cells" / str(key) / PSEUDO_OBS
      reason = _pseudo_obs_refusal(transforms, Path(str(source)))
      if reason is not None:
        left_out[str(key)] = reason
        continue
    elif not any((cell_dir / f).is_file() for f in (PSEUDO_OBS, COPULA_DATA)):
      left_out[str(key)] = f"neither {PSEUDO_OBS} nor {COPULA_DATA}"
      continue
    config, cell = index.get(str(key), (None, None))
    dest = cell_dir if out is None else out / "cells" / str(key)
    jobs.append(
      _Job(cell_dir, dest, fmt, criterion, config, cell, base_seed, transforms)
    )
  for key, reason in left_out.items():
    logger.warning("cell %s left out: %s", key, reason)
  if workers <= 1:
    written = [_run(job) for job in jobs]
  else:
    with ProcessPoolExecutor(workers) as pool:
      written = list(pool.map(_run, jobs))
  if out is not None and written:
    gather_pairs([out / "cells" / key for key in written], fmt, out)
  return {"written": written, "left_out": left_out, "criterion": criterion}


def gather_pairs(cell_dirs: Sequence[Path], fmt: str, out: Path) -> None:
  """Gather the cells' :data:`PAIRS` tables at the root of ``out``.

  Writes ``out/constant_pairs.<fmt>``, every row of every cell, and
  ``out/constant_pairs_parametric.csv``, the distinct parametric pair copulas of the
  constant vines in the columns an exact-density check reads
  (:func:`~npcc.experiments.constant.pair_table_csv`).

  Parameters
  ----------
  cell_dirs : sequence of pathlib.Path
      The cells written.
  fmt : str
      The format of their tables.
  out : pathlib.Path
      The root to write into.
  """
  pairs = pd.concat(
    [read_table(c / PAIRS, fmt) for c in cell_dirs], ignore_index=True
  )
  write_table(pairs, out / PAIRS, fmt)
  pair_table_csv(pairs).to_csv(out / f"{PAIRS}_parametric.csv", index=False)


def _pseudo_obs_refusal(path: Path, source: Path) -> str | None:
  """Why a cell's written pseudo-observations cannot be read, if they cannot."""
  if not path.is_file():
    return f"no {path} (unstored, or failed its check)"
  with np.load(path, allow_pickle=False) as stored:
    meta = json.loads(str(stored["meta"])) if "meta" in stored.files else {}
  written = meta.get("source_dir")
  if written is None or Path(str(written)).resolve() not in runs_copied(source):
    return f"{path} was written from {written}, not from {source}"
  return None


def _criterion(text: str) -> str | None:
  """Parse ``--criterion``: one of the criteria, or ``none``."""
  if text == "none":
    return None
  if text not in CRITERIA:
    raise argparse.ArgumentTypeError(
      f"--criterion must be one of {[*CRITERIA, 'none']}; got {text!r}"
    )
  return text


def main(argv: list[str] | None = None) -> int:
  """Add the constant copulas to a study's cells from the command line.

  Parameters
  ----------
  argv : list of str, optional
      The arguments; ``None`` reads them from ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  from npcc.experiments.study.config import (
    load_study,
  )
  from npcc.experiments.summary.cli import (
    _adopting,
    _labeled,
    _superseding,
  )

  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.study.constant",
    description="Add the constant copulas to a study's finished cells.",
  )
  parser.add_argument(
    "--in",
    dest="inputs",
    action="append",
    required=True,
    type=_labeled,
    metavar="[LABEL=]DIR",
  )
  parser.add_argument(
    "--supersede", action="append", default=[], type=_superseding
  )
  parser.add_argument("--adopt", action="append", default=[], type=_adopting)
  parser.add_argument(
    "--criterion",
    default=SELECTION_CRITERION,
    type=_criterion,
    help=(
      f"The vine mixture's selection criterion, {SELECTION_CRITERION} by the "
      "plan's rule; none fits no mixture."
    ),
  )
  parser.add_argument(
    "--format", dest="fmt", default="parquet", choices=["csv", "parquet"]
  )
  where = parser.add_mutually_exclusive_group(required=True)
  where.add_argument(
    "--out",
    type=Path,
    help="A new folder for the merged cells, read with --supersede DIR=OUT.",
  )
  where.add_argument(
    "--in-place",
    action="store_true",
    help="Merge the constant rows into the input cells themselves.",
  )
  parser.add_argument(
    "--config",
    action="append",
    default=[],
    type=Path,
    help="A study TOML, to draw the true test transforms again; repeatable.",
  )
  parser.add_argument("--base-seed", type=int, default=None)
  parser.add_argument(
    "--pseudo-obs",
    type=Path,
    default=None,
    metavar="ROOT",
    help=(
      "The root npcc-summary --pseudo-obs wrote; each cell's transforms are "
      "read from it, and a cell it lacks is left out."
    ),
  )
  parser.add_argument("--cells", nargs="+", default=None, help="Cell keys.")
  parser.add_argument(
    "--d", dest="dims", nargs="+", type=int, default=None, help="Dimensions."
  )
  parser.add_argument("--workers", type=int, default=1)
  parser.add_argument(
    "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"]
  )
  args = parser.parse_args(argv)
  logging.basicConfig(level=args.log_level)
  if bool(args.config) != (args.base_seed is not None):
    parser.error("--config and --base-seed must be given together")
  if args.out is not None and args.out.exists():
    print(
      f"constant: --out must be a new folder; got {args.out}, which exists",
      file=sys.stderr,
    )
    return 1
  result = add_constant(
    [path for _, path in args.inputs],
    args.fmt,
    criterion=args.criterion,
    out=args.out,
    labels=[label for label, _ in args.inputs],
    supersede=args.supersede,
    adopt=args.adopt,
    configs=[load_study(p) for p in args.config],
    base_seed=args.base_seed,
    cells=args.cells,
    workers=args.workers,
    pseudo_obs=args.pseudo_obs,
    dims=args.dims,
  )
  logger.info("constant copulas added to %s", result["written"])
  if args.out is not None:
    record = {
      "inputs": [str(p) for _, p in args.inputs],
      **result,
      "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
      **code_provenance(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "constant.json").write_text(json.dumps(record, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
