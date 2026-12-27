"""S3 on corrected PITs: every copula estimator on the same corrected margins.

``python -m npcc.experiments.study.corrected run`` refits S3's copula step on
the PITs its cells stored (:func:`~npcc.experiments.corrected.fit_corrected`):
the time series learner's margins are kept, their PITs corrected given ``Z``
by TabPFN-3 out of fold on the training days, and every copula estimator is
fitted on the corrected PITs ``V`` with S1's controls, the copula features
untransformed (:func:`~npcc.experiments.corrected.tabular_controls`). No
margin and no time series learner is fitted again.

**Inputs, per cell.** ``--stored``'s ``copula_data.npz`` (the PITs of the
whole series, the covariates, the test rows, the margins' test log
densities and the random state the margins left). The truth -- its joint
and copula log densities and true PITs at the test days -- is drawn again
from the cell's own series (``--config``, ``--base-seed``), and the drawn
covariates and test rows must match the stored ones
(:func:`check_design`); where ``--points`` holds the cell's ``points``
table, the drawn truth must match it too.

**Arms** (a table's ``decomposition`` and ``copula_backend``), every one on
the corrected margins but the last:

- ``chain``: the chain rule given ``Z`` along the cell's ``K`` orders, drawn
  from its member seed as the S3 run drew them;
- ``chain-noz``: the same without ``Z``;
- ``vine-folds10``, read as itself and as ``-onedir`` and ``-orders``: the
  vine on structures selected and drawn on ``V`` at the cell's vine seed,
  its h-functions over ``--hfunc-folds`` folds;
- ``constant`` / ``recal-vine`` and ``recal-gaussian``: the constant vine
  on the same structures, and the constant Gaussian copula;
- ``recal``: the independence copula on the corrected margins;
- ``independence``: the independence copula on the uncorrected margins.

The joint divergence (``kl``) is read at the fitted PITs: the margins, the
correction and the copula at ``V``. The copula divergence (``copula_kl``)
is read at the true PITs, the copula factor alone evaluated at them, so it
holds no correction, the constant copulas' neither. Every member's log
densities are stored (``pointwise``), and ``scores`` holds the mixture of
the first ``k`` members for every ``k``.

**Outputs**, under a new ``--out``, per cell: the runner's tables
(``cells``, ``pits``, ``members``, ``scores``, ``timing``, ``arms``,
``points``, ``pointwise``), read by ``npcc-summary s3``; ``factors``, every
chain member's factor log densities at the corrected and the true PITs;
``corrected_pits``, the SD of the corrected and uncorrected PITs per
variable on the training and the test days; ``check.json``; ``DONE`` last.

``python -m npcc.experiments.study.corrected table --out OUT`` writes the
S3 tables of the finished cells at ``OUT`` (:func:`tables`), the arms under
the names of the paper's tables (:func:`arm_name`).

**The truth given the covariates.** Every copula estimator here conditions
on ``Z``, the day's forecasts and phase, and not on the series' past, which
reveals the hidden regime. ``python -m npcc.experiments.study.corrected
truth-covariates --config C --base-seed B --d 3 5 --out OUT`` writes, on the
CPU and from the truth alone, the copula of the true PITs given ``Z``
(:func:`covariate_truth`) scored as an arm (:func:`truth_scores`); ``table
--truth OUT/truth_covariates.csv`` adds it to the ``copula_kl`` tables as
``truth-covariates``, and as the reference of ``X - truth-covariates``,
never negative in expectation for an estimator given ``Z`` alone.

**The limits of that check.** It bounds an estimator from below at the
true PITs alone (``copula_kl``), not in the joint divergence (``kl``). It
holds only for a copula of mass one: the chain, the one-direction and the
all-orders vine, the constant copulas and independence; the averaged vine
is not a density and can fall below it with no error. It is read as arm
less reference, paired within a series, on the mean over the series, and
flagged where that mean is below minus twice its standard error
(``below_2se``): one series can fall below it by chance, since the regime
path of a single test year is far from its stationary law (at ``d = 5``
the strong regime's probability averages 0.17 to 0.55 over the test
year).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.core import draw_orders
from npcc.experiments._study import (
  code_provenance,
  read_table,
  replace_text,
  write_table,
)
from npcc.experiments.constant import log_mean_exp
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  NOZ_CHAIN,
  OUTPUTS,
  VINE_ARM,
  CopulaData,
  CorrectedFit,
  CorrectedSettings,
  fit_corrected,
  spread_summary,
  tabular_controls,
  vine_label,
)
from npcc.experiments.dgps.timeseries import OneStepLaw
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import load_study
from npcc.experiments.study.constant import RECAL_BACKENDS
from npcc.experiments.study.runner import (
  COPULA_DATA,
  DGPS,
  INDEPENDENCE,
  NO_BACKEND,
  RECAL,
  ArmSpec,
  Truths,
  _ks_uniform,
  _series_design,
  cell_seeds,
  member_seed,
  resolve_cells,
)
from npcc.experiments.summary.simulation import (
  A1_RULE_BACKENDS,
  A1_RULE_D,
  A1_RULE_DEVICE,
  A1_RULE_LENGTHS,
  A1_RULE_REPS,
  describe,
)

if TYPE_CHECKING:
  from collections.abc import Sequence

  from npcc.experiments.study.config import Cell, StudyConfig
  from npcc.experiments.study.runner import SeriesTruth, TestDesign

__all__ = [
  "TRUTH_COVARIATES",
  "UNCORRECTED",
  "CorrectedCell",
  "CorrectedRefit",
  "arm_name",
  "check_design",
  "check_truth",
  "corrected_cell",
  "covariate_truth",
  "main",
  "read_stored",
  "refit_cell",
  "run",
  "table",
  "tables",
  "truth_covariates",
  "truth_scores",
]

logger = logging.getLogger(__name__)

#: How far the drawn design may be from the stored one: absolute on the
#: covariates, relative to ``1 + |stored|`` on log densities.
ABS_TOL = 1e-9
REL_TOL = 1e-6
#: The tables written per cell, beside ``check.json``.
TABLES: tuple[str, ...] = (
  "cells",
  "pits",
  "members",
  "scores",
  "timing",
  "arms",
  "points",
  "pointwise",
  "factors",
  "corrected_pits",
)
#: Each constant copula's backend label on corrected PITs.
CONSTANT_BACKENDS = {
  CONSTANT_VINE: RECAL_BACKENDS["vine"],
  CONSTANT_GAUSSIAN: RECAL_BACKENDS["gaussian"],
}


def read_stored(cell_dir: Path) -> dict[str, np.ndarray]:
  """A cell's stored copula data, as the runner wrote it.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's folder, holding ``copula_data.npz``.

  Returns
  -------
  dict of str to numpy.ndarray
      ``u``, ``x``, ``u_test``, ``margin_logs``, ``test_rows``,
      ``rng_cpu`` and ``rng_cuda``.

  Raises
  ------
  ValueError
      If the file is missing or lacks one of them.
  """
  path = cell_dir / COPULA_DATA
  if not path.is_file():
    raise ValueError(
      f"cell {cell_dir.name} must hold {COPULA_DATA}; got none in {cell_dir}"
    )
  with np.load(path, allow_pickle=False) as z:
    data = {k: z[k] for k in z.files}
  wanted = {"u", "x", "u_test", "margin_logs", "test_rows", "rng_cpu"}
  if not wanted <= set(data):
    raise ValueError(
      f"cell {cell_dir.name}'s {COPULA_DATA} must hold {sorted(wanted)}; got "
      f"{sorted(data)}"
    )
  data.setdefault("rng_cuda", np.zeros(0, np.uint8))
  return data


def _gap(a: np.ndarray, b: np.ndarray, relative: bool = False) -> float:
  """The largest gap between two arrays of one shape, ``nan`` alike."""
  a = np.asarray(a, dtype=np.float64)
  b = np.asarray(b, dtype=np.float64)
  if a.shape != b.shape:
    return math.inf
  both = np.isnan(a) & np.isnan(b)
  diff = np.abs(a - b)
  if relative:
    diff = diff / (1.0 + np.abs(b))
  diff = np.where(both, 0.0, diff)
  return float(np.nan_to_num(diff, nan=math.inf).max(initial=0.0))


def check_design(
  stored: dict[str, np.ndarray],
  x: np.ndarray,
  rows: np.ndarray,
  points: pd.DataFrame | None,
  truth: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, float]:
  """Check a drawn design against what the cell stored; refuse a mismatch.

  Parameters
  ----------
  stored : dict of str to numpy.ndarray
      From :func:`read_stored`.
  x : numpy.ndarray, shape (T, p)
      The drawn covariates of every row.
  rows : numpy.ndarray, shape (n_test,)
      The drawn test rows.
  points : pandas.DataFrame or None
      The cell's ``points`` table, sorted by test index, where available.
  truth : tuple of numpy.ndarray
      The drawn truth's joint and copula log densities and true PITs at the
      test rows.

  Returns
  -------
  dict of str to float
      Every gap checked.

  Raises
  ------
  ValueError
      If a gap is above :data:`ABS_TOL`, or :data:`REL_TOL` for a log
      density.
  """
  same_rows = np.array_equal(rows, stored["test_rows"])
  gaps = {
    "x": _gap(x, stored["x"]),
    "rows": 0.0 if same_rows else math.inf,
    "u_test": (
      _gap(stored["u"][stored["test_rows"]], stored["u_test"])
      if same_rows
      else math.inf
    ),
  }
  relative = {"true_logpdf", "true_copula_logpdf", "margin_logpdf"}
  if points is not None:
    d = stored["u"].shape[1]
    gaps["true_logpdf"] = _gap(truth[0], points["true_logpdf"].to_numpy(), True)
    gaps["true_copula_logpdf"] = _gap(
      truth[1], points["true_copula_logpdf"].to_numpy(), True
    )
    gaps["margin_logpdf"] = _gap(
      stored["margin_logs"].sum(axis=1),
      points["margin_logpdf"].to_numpy(),
      True,
    )
    columns = [f"u_{j}" for j in range(d)]
    if set(columns) <= set(points.columns):
      gaps["u_points"] = _gap(stored["u_test"], points[columns].to_numpy())
  failed = {
    name: gap
    for name, gap in gaps.items()
    if not gap <= (REL_TOL if name in relative else ABS_TOL)
  }
  if failed:
    raise ValueError(
      f"the drawn design must match the stored cell; got gaps {failed}. Pass "
      "the configuration and base seed the run used."
    )
  return gaps


class CorrectedCell:
  """One S3 cell's corrected copula step, as rows.

  Parameters
  ----------
  cell : Cell
      The cell.
  fit : CorrectedFit
      Its fit.
  margin_logs : numpy.ndarray, shape (n_test, d)
      The margins' log densities at the test days.
  truth : tuple of numpy.ndarray
      The truth's joint and copula log densities at the test days, and the
      drawn covariates of every row.
  """

  def __init__(
    self,
    cell: Cell,
    fit: CorrectedFit,
    margin_logs: np.ndarray,
    truth: tuple[np.ndarray, np.ndarray],
  ) -> None:
    self.cell = cell
    self.fit = fit
    self.margin = margin_logs.sum(axis=1)
    self.margin_logs = margin_logs
    self.true_joint, self.true_copula = truth

  def label(self, arm: str, backend: str) -> tuple[str, str]:
    """An arm's ``decomposition`` and ``copula_backend`` in the tables.

    Parameters
    ----------
    arm : str
        The arm's label in the fit.
    backend : str
        The copula learner.

    Returns
    -------
    tuple of str
        ``("constant", "recal-vine")`` and the like for a constant copula
        on corrected PITs (``"vine"`` on the margins' own), the label and
        the learner otherwise.
    """
    if arm in CONSTANT_BACKENDS:
      if self.fit.settings.correct:
        return "constant", CONSTANT_BACKENDS[arm]
      return "constant", arm.removeprefix("constant-")
    return arm, backend

  def arms(self) -> list[tuple[str, str, np.ndarray, np.ndarray | None]]:
    """Every arm's label, backend and members' log ratios to the truth.

    Returns
    -------
    list of tuple
        ``(decomposition, copula_backend, joint, copula)``: ``joint`` the
        members' joint log ratios at the fitted PITs, ``(k, n_test)``, and
        ``copula`` the copula factor's log ratios at the true PITs, or
        ``None`` without them.
    """
    fit = self.fit
    backend = fit.settings.controls.backend
    corrected = fit.settings.correct
    correction = fit.correction_logs.sum(axis=0)
    base = self.margin + correction - self.true_joint
    out: list[tuple[str, str, np.ndarray, np.ndarray | None]] = []
    for label, arm in fit.arms.items():
      decomposition, copula_backend = self.label(label, backend)
      joint = arm.fitted + base
      copula = None if arm.true is None else arm.true - self.true_copula
      out.append((decomposition, copula_backend, joint, copula))
    zeros = np.zeros((1, len(self.margin)))
    has_true = fit.data.u_true is not None
    if corrected:
      out.append(
        (
          RECAL,
          backend,
          base[None],
          -self.true_copula[None] if has_true else None,
        )
      )
    out.append(
      (
        INDEPENDENCE,
        NO_BACKEND,
        zeros + (self.margin - self.true_joint),
        -self.true_copula[None] if has_true else None,
      )
    )
    return out

  def score_rows(self) -> list[dict[str, object]]:
    """The ``scores`` rows: the first ``k`` members' mixture, every ``k``.

    Returns
    -------
    list of dict
        One row per arm, ``k`` and metric, as the runner writes them.
    """
    rows: list[dict[str, object]] = []
    labels = self.cell.axes()
    for decomposition, backend, joint, copula in self.arms():
      metrics = {"kl": joint, "copula_kl": copula}
      for k in range(1, joint.shape[0] + 1):
        for metric, ratios in metrics.items():
          if ratios is None:
            continue
          ratio = log_mean_exp(ratios[:k])
          rows.append(
            {
              **labels,
              "decomposition": decomposition,
              "copula_backend": backend,
              "k": k,
              "metric": metric,
              "n_test": int(ratio.shape[0]),
              "value": float(-ratio.mean()),
              "se": float(ratio.std(ddof=1) / math.sqrt(ratio.shape[0])),
            }
          )
    return rows

  def pointwise(self) -> pd.DataFrame:
    """The ``pointwise`` table: every member's log ratios at every day.

    Returns
    -------
    pandas.DataFrame
        As the runner's.
    """
    n = len(self.margin)
    frames = []
    for decomposition, backend, joint, copula in self.arms():
      k = joint.shape[0]
      frames.append(
        pd.DataFrame(
          {
            "cell": self.cell.key,
            "decomposition": decomposition,
            "copula_backend": backend,
            "member": np.repeat(np.arange(k), n),
            "test_index": np.tile(np.arange(n), k),
            "log_ratio": joint.reshape(-1),
            "copula_log_ratio": (
              np.full(k * n, np.nan) if copula is None else copula.reshape(-1)
            ),
          }
        )
      )
    return pd.concat(frames, ignore_index=True)

  def member_rows(self) -> pd.DataFrame:
    """The ``members`` table: each member's order or structure.

    Returns
    -------
    pandas.DataFrame
        One row per member of every arm but the two independence copulas.
    """
    backend = self.fit.settings.controls.backend
    rows = []
    for label, arm in self.fit.arms.items():
      chain = label in (CHAIN, NOZ_CHAIN)
      decomposition, copula_backend = self.label(label, backend)
      for j, described in enumerate(arm.described):
        rows.append(
          {
            "cell": self.cell.key,
            "decomposition": decomposition,
            "copula_backend": copula_backend,
            "member": j,
            "order": described if chain else None,
            "structure": None if chain else described,
          }
        )
    return pd.DataFrame(rows)

  def factor_rows(self) -> pd.DataFrame:
    """Every chain member's factor log densities, fitted and true, per day.

    Returns
    -------
    pandas.DataFrame
        ``arm``, ``member``, ``factor`` (1-based), ``variable`` (1-based),
        ``test_index``, ``logpdf_fitted`` and ``logpdf_true``, as the
        pilot's ``factors.csv``.
    """
    frames = []
    for label, arm in self.fit.arms.items():
      if arm.factors_fitted is None:
        continue
      k, factors, n = arm.factors_fitted.shape
      for m in range(k):
        order = json.loads(cast("str", arm.described[m]))
        for j in range(factors):
          frames.append(
            pd.DataFrame(
              {
                "cell": self.cell.key,
                "arm": label,
                "member": m,
                "factor": j + 1,
                "variable": int(order[j + 1]),
                "test_index": np.arange(n),
                "logpdf_fitted": arm.factors_fitted[m, j],
                "logpdf_true": (
                  np.full(n, np.nan)
                  if arm.factors_true is None
                  else arm.factors_true[m, j]
                ),
              }
            )
          )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

  def spread_rows(self) -> pd.DataFrame:
    """The ``corrected_pits`` table: each split's PITs' SD, per variable.

    Returns
    -------
    pandas.DataFrame
        ``source`` (``corrected``, ``uncorrected``), ``split`` (``train``,
        ``test``), ``variable``, ``rows``, ``mean`` and ``sd``.
    """
    spread = cast("dict[str, list[dict[str, float]]]", self.fit.info["spread"])
    rows = []
    for name, values in spread.items():
      source, split = name.split("_")
      rows.extend(
        {**self.cell.axes(), "source": source, "split": split, **v}
        for v in values
      )
    return pd.DataFrame(rows)


def _arm_rows(
  cell: Cell, fit: CorrectedFit, decompositions: Sequence[tuple[str, str]]
) -> pd.DataFrame:
  """The ``arms`` rows, every arm done, with its settings."""
  provenance = code_provenance()
  finished = datetime.now().astimezone().isoformat(timespec="seconds")
  settings = fit.settings
  common = {
    "corrected": settings.correct,
    "correction_folds": settings.correction_folds,
    "hfunc_folds": settings.hfunc_folds,
    "feature_transform": settings.controls.feature_transform,
  }
  rows = []
  for decomposition, backend in decompositions:
    spec = None
    if decomposition not in ("constant", INDEPENDENCE):
      spec = ArmSpec.from_label(decomposition)
    rows.append(
      {
        **cell.axes(),
        "decomposition": decomposition,
        "copula_backend": backend,
        "training": None if spec is None else spec.training,
        "settings": json.dumps(common, sort_keys=True),
        "arm_key": None if spec is None else spec.key,
        "status": "done",
        "added": True,
        "margins": "corrected" if settings.correct else "stored",
        "commit": provenance["npcc_commit"],
        "uncommitted": json.dumps(provenance["uncommitted"]),
        "device": str(fit.device),
        "device_name": fit.timer.device_name,
        "finished": finished,
      }
    )
  return pd.DataFrame(rows)


@dataclass(frozen=True)
class CorrectedRefit:
  """One S3 cell's corrected copula step, fitted from its stored PITs.

  Attributes
  ----------
  cell : Cell
      The cell.
  truth : SeriesTruth
      Its truth, drawn again from the cell's seeds.
  y : torch.Tensor, shape (T, d)
      The series, simulated again.
  known : torch.Tensor, shape (T, p)
      Its known covariates.
  test : TestDesign
      The truth at the test days.
  stored : dict of str to numpy.ndarray
      The stored copula data (:func:`read_stored`).
  gaps : dict of str to float
      The design's gaps to the stored cell (:func:`check_design`).
  fit : CorrectedFit
      The fit.
  result : CorrectedCell
      The fit as rows.
  timer : StepTimer
      Every timed step of the fit.
  start : float
      When the refit started, by :func:`time.perf_counter`.
  """

  cell: Cell
  truth: SeriesTruth
  y: torch.Tensor
  known: torch.Tensor
  test: TestDesign
  stored: dict[str, np.ndarray]
  gaps: dict[str, float]
  fit: CorrectedFit
  result: CorrectedCell
  timer: StepTimer
  start: float


def refit_cell(
  config: StudyConfig,
  cell: Cell,
  base_seed: int,
  stored_dir: Path,
  *,
  settings: CorrectedSettings,
  device: torch.device,
  points_dir: Path | None = None,
  truths: Truths = DGPS,
) -> CorrectedRefit:
  """Fit one S3 cell's corrected copula step from its stored PITs.

  The truth is drawn again from the cell's seeds and checked against the
  stored cell (:func:`check_design`), and the random state the margins left
  is restored before the fit, as the S3 command fits every cell.

  Parameters
  ----------
  config : StudyConfig
      The S3 study the cell belongs to.
  cell : Cell
      The cell.
  base_seed : int
      The run's base seed.
  stored_dir : pathlib.Path
      The cell's stored folder (``copula_data.npz``).
  settings : CorrectedSettings
      The copula step; its ``orders`` and ``structure_seed`` are replaced by
      the cell's.
  device : torch.device
      The device.
  points_dir : pathlib.Path, optional
      A folder holding the cell's ``points`` table, to check the drawn truth
      against.
  truths : Truths, optional
      The DGP factory, the runner's by default.

  Returns
  -------
  CorrectedRefit
      The fit, with the truth and the stored data it was fitted from.
  """
  start = time.perf_counter()
  stored = read_stored(stored_dir)
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(device, cell.axes())
  truth, y_t, x_t, rows_t, test = _series_design(
    cell, config, seeds, StepTimer(torch.device("cpu"), cell.axes()), truths
  )
  points = None
  if points_dir is not None and (points_dir / "points.csv").exists():
    points = pd.read_csv(points_dir / "points.csv").sort_values("test_index")
    points = points.reset_index(drop=True)
  elif points_dir is not None and (points_dir / "points.parquet").exists():
    points = pd.read_parquet(points_dir / "points.parquet")
    points = points.sort_values("test_index").reset_index(drop=True)
  joint = test.true_logpdf.numpy()
  copula = test.true_copula_logpdf.numpy()
  u_true = test.u_true.numpy()
  gaps = check_design(
    stored, x_t.numpy(), rows_t.numpy(), points, (joint, copula, u_true)
  )
  rows = stored["test_rows"].astype(np.int64)
  first = int(rows[0])
  u = stored["u"]
  data = CopulaData(
    u=u,
    x=stored["x"],
    train=np.arange(u.shape[0]) < first,
    test=rows,
    u_true=u_true,
  )
  chain_seed = member_seed(cell, config, base_seed, "chain")
  orders = draw_orders(cell.d, [chain_seed + j for j in range(config.k_max)])
  cell_settings = CorrectedSettings(
    controls=settings.controls,
    correct=settings.correct,
    correction_folds=settings.correction_folds,
    hfunc_folds=settings.hfunc_folds,
    orders=tuple(tuple(int(v) for v in o) for o in orders),
    structure_seed=member_seed(cell, config, base_seed, "vine"),
    k_max=config.k_max,
    arms=settings.arms,
    criterion=settings.criterion,
  )

  def restore() -> None:
    torch.set_rng_state(torch.from_numpy(stored["rng_cpu"].copy()))
    if device.type == "cuda" and stored["rng_cuda"].size:
      torch.cuda.set_rng_state(
        torch.from_numpy(stored["rng_cuda"].copy()), device
      )

  if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
  fit = fit_corrected(
    data, cell_settings, device=device, timer=timer, before_fit=restore
  )
  result = CorrectedCell(cell, fit, stored["margin_logs"], (joint, copula))
  return CorrectedRefit(
    cell=cell,
    truth=truth,
    y=y_t,
    known=x_t[:, : truth.p],
    test=test,
    stored=stored,
    gaps=gaps,
    fit=fit,
    result=result,
    timer=timer,
    start=start,
  )


def corrected_cell(
  config: StudyConfig,
  cell: Cell,
  base_seed: int,
  stored_dir: Path,
  *,
  settings: CorrectedSettings,
  device: torch.device,
  points_dir: Path | None = None,
  truths: Truths = DGPS,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
  """One S3 cell's corrected copula step, its tables and its check record.

  Parameters
  ----------
  config : StudyConfig
      The S3 study the cell belongs to.
  cell : Cell
      The cell.
  base_seed : int
      The run's base seed.
  stored_dir : pathlib.Path
      The cell's stored folder (``copula_data.npz``).
  settings : CorrectedSettings
      The copula step; its ``orders`` and ``structure_seed`` are replaced by
      the cell's.
  device : torch.device
      The device.
  points_dir : pathlib.Path, optional
      A folder holding the cell's ``points`` table, to check the drawn truth
      against.
  truths : Truths, optional
      The DGP factory, the runner's by default.

  Returns
  -------
  tables : dict of str to pandas.DataFrame
      Every table of :data:`TABLES`.
  record : dict of str to object
      The design's gaps, the fit's information and the seconds.
  """
  refit = refit_cell(
    config,
    cell,
    base_seed,
    stored_dir,
    settings=settings,
    device=device,
    points_dir=points_dir,
    truths=truths,
  )
  start, stored, fit, result = (
    refit.start,
    refit.stored,
    refit.fit,
    refit.result,
  )
  truth, test, timer, gaps = refit.truth, refit.test, refit.timer, refit.gaps
  joint = test.true_logpdf.numpy()
  copula = test.true_copula_logpdf.numpy()
  u_true = test.u_true.numpy()
  rows = stored["test_rows"].astype(np.int64)
  u = stored["u"]
  seeds = cell_seeds(cell, config, base_seed)
  cell_settings = fit.settings
  arms = result.arms()
  scores = pd.DataFrame(result.score_rows())
  finite = np.isfinite(u).all(axis=1)
  pits = pd.DataFrame(
    [
      {
        **cell.axes(),
        "variable": j,
        "rows": int(finite.sum()),
        "mean": float(u[finite, j].mean()),
        "sd": float(u[finite, j].std(ddof=1)),
        "ks": _ks_uniform(u[finite, j]),
      }
      for j in range(cell.d)
    ]
  )
  cells = pd.DataFrame(
    [
      {
        **cell.axes(),
        "kind": cell.dgp.kind,
        "dgp_params": json.dumps(
          cell.dgp.params_for(cell.setting), sort_keys=True, default=str
        ),
        "p": truth.p,
        "n_test": len(rows),
        **{f"{role}_seed": seed for role, seed in seeds.items()},
      }
    ]
  )
  x_test = stored["x"][rows]
  point_columns: dict[str, object] = {
    "cell": cell.key,
    "test_index": np.arange(len(rows)),
    "row": rows,
    **{f"x{j + 1}": x_test[:, j] for j in range(x_test.shape[1])},
    "margin_logpdf": result.margin,
    "true_logpdf": joint,
    "true_copula_logpdf": copula,
  }
  for j in range(cell.d):
    point_columns[f"margin_logpdf_{j}"] = stored["margin_logs"][:, j]
    point_columns[f"correction_logpdf_{j}"] = fit.correction_logs[j]
    point_columns[f"u_{j}"] = stored["u_test"][:, j]
    point_columns[f"v_{j}"] = fit.v_test[:, j]
    point_columns[f"u_true_{j}"] = u_true[:, j]
  timing = pd.DataFrame(timer.rows)
  if device.type == "cuda":
    timing["gpu_peak_alloc_mb"] = (
      torch.cuda.max_memory_allocated(device) / 2**20
    )
  tables = {
    "cells": cells,
    "pits": pits,
    "members": result.member_rows(),
    "scores": scores,
    "timing": timing,
    "arms": _arm_rows(cell, fit, [(a[0], a[1]) for a in arms]),
    "points": pd.DataFrame(point_columns),
    "pointwise": result.pointwise(),
    "factors": result.factor_rows(),
    "corrected_pits": result.spread_rows(),
  }
  record: dict[str, object] = {
    "cell": cell.key,
    "gaps": gaps,
    "orders": [list(o) for o in cell_settings.orders],
    "structures": fit.info["structures"],
    **{k: v for k, v in fit.info.items() if k not in ("spread", "structures")},
    "cell_seconds": time.perf_counter() - start,
    "device_name": timer.device_name,
  }
  return tables, record


def _write(dest: Path, tables: dict[str, pd.DataFrame], fmt: str) -> None:
  """Write a cell's tables, then its ``DONE`` marker."""
  dest.mkdir(parents=True, exist_ok=True)
  for name, frame in tables.items():
    write_table(frame, dest / name, fmt)
  replace_text(dest / "DONE", "")


def _reps(text: str) -> list[int]:
  """``3-12`` or ``3,4,5`` as a list of replicates."""
  if "-" in text:
    lo, hi = (int(v) for v in text.split("-"))
    return list(range(lo, hi + 1))
  return [int(v) for v in text.split(",")]


def run(args: argparse.Namespace) -> int:
  """Fit every matching cell not yet ``DONE`` under ``--out``.

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      The exit status.
  """
  out = cast("Path", args.out)
  for root in (args.stored, args.points):
    if root is not None and (
      out.resolve() == root.resolve() or root.resolve() in out.resolve().parents
    ):
      raise ValueError(f"--out must lie outside {root}; got {out}")
  config = load_study(args.config)
  cells = [
    c
    for c in resolve_cells(config, args.base_seed, reps=_reps(args.reps))
    if c.d == args.d
    and (args.backend is None or c.backend == args.backend)
    and (args.context_length is None or c.context_length == args.context_length)
  ]
  if args.limit is not None:
    cells = cells[: args.limit]
  if args.dry_run:
    return _plan(cells, args)
  device = torch.device(args.device)
  settings = CorrectedSettings(
    controls=tabular_controls(args.s1_config, args.copula_backend, device),
    correction_folds=args.correction_folds,
    hfunc_folds=args.hfunc_folds,
    arms=tuple(args.arms),
  )
  (out / "cells").mkdir(parents=True, exist_ok=True)
  replace_text(
    out / "corrected.json",
    json.dumps(
      {
        "config": str(args.config),
        "s1_config": str(args.s1_config),
        "copula_backend": args.copula_backend,
        "correction_folds": args.correction_folds,
        "hfunc_folds": args.hfunc_folds,
        "feature_transform": settings.controls.feature_transform,
        "arms": list(settings.arms),
        "vine": vine_label(args.hfunc_folds),
        "commit": code_provenance()["npcc_commit"],
      },
      indent=2,
    )
    + "\n",
  )
  for cell in cells:
    dest = out / "cells" / cell.key
    if (dest / "DONE").exists():
      continue
    tables, record = corrected_cell(
      config,
      cell,
      args.base_seed,
      args.stored / "cells" / cell.key,
      settings=settings,
      device=device,
      points_dir=(
        None if args.points is None else args.points / "cells" / cell.key
      ),
    )
    dest.mkdir(parents=True, exist_ok=True)
    replace_text(
      dest / "check.json", json.dumps(record, indent=2, default=str) + "\n"
    )
    _write(dest, tables, args.format)
    logger.info(
      "%s: %.1f s on %s",
      cell.key,
      record["cell_seconds"],
      record["device_name"],
    )
  return 0


def _plan(cells: Sequence[Cell], args: argparse.Namespace) -> int:
  """Print what ``run`` would fit, and refuse a cell without its inputs."""
  out = cast("Path", args.out)
  missing = [
    c.key
    for c in cells
    if not (args.stored / "cells" / c.key / COPULA_DATA).exists()
    or (
      args.points is not None
      and not any(
        (args.points / "cells" / c.key / f"points.{fmt}").exists()
        for fmt in ("csv", "parquet")
      )
    )
  ]
  done = [c.key for c in cells if (out / "cells" / c.key / "DONE").exists()]
  print(
    f"plan: d = {args.d}, {len(cells)} cells, {len(done)} already done, "
    f"{len(missing)} without inputs; out {out} "
    f"({'exists' if out.exists() else 'new'})"
  )
  for key in missing:
    print(f"missing inputs: {key}")
  return 1 if missing else 0


#: The independence copula on the margins' own PITs, beside a correction.
UNCORRECTED = "independence-uncorrected"
#: The truth given the covariates alone, an arm of the copula divergence.
TRUTH_COVARIATES = "truth-covariates"
#: The series an S3 table averages over.
SERIES: tuple[str, ...] = ("setting", "dgp", "d", "n", "rep")
#: Every entry of an S3 table besides the arm or quantity.
ENTRY: tuple[str, ...] = ("d", "context_length", "native_levels", "backend")
#: The vines the paired tables read as the paper's.
PAPER_VINES: tuple[str, ...] = ("onedir", "orders")
#: ``table_s3a``'s columns, those of today's S3 table; ``ref_*`` and
#: ``cv_*`` are left blank here.
S3A_COLUMNS: tuple[str, ...] = (
  "d",
  "context_length",
  "native_levels",
  "backend",
  "arm",
  "metric",
  "units",
  "mean",
  "se",
  "gain_units",
  "gain_mean",
  "gain_se",
  "ref_units",
  "ref_mean",
  "ref_se",
  "cv_units",
  "cv_mean",
  "cv_se",
)


def arm_name(decomposition: str, copula_backend: str, corrected: bool) -> str:
  """An arm's name in the tables, from its ``scores`` row.

  Parameters
  ----------
  decomposition, copula_backend : str
      The row's columns.
  corrected : bool
      Whether the cell's copulas are on corrected PITs; there the
      recalibrated independence copula is ``independence`` and the
      margins' own is ``independence-uncorrected``.

  Returns
  -------
  str
      One of ``chain``, ``chain-noz``, ``vine-averaged``, ``vine-onedir``,
      ``vine-orders``, ``constant-vine``, ``constant-gaussian``,
      ``independence`` and ``independence-uncorrected``.
  """
  if decomposition == "constant":
    return "constant-" + copula_backend.removeprefix("recal-")
  if decomposition == RECAL:
    return INDEPENDENCE
  if decomposition == INDEPENDENCE:
    return UNCORRECTED if corrected else INDEPENDENCE
  if decomposition.startswith(VINE_ARM):
    for output in OUTPUTS:
      if decomposition.endswith(f"-{output}"):
        return f"vine-{output}"
    return "vine-averaged"
  return decomposition


def _pooled(long: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
  """Each series' values averaged over ``L``, kept with every ``L``."""
  groups = [
    *SERIES,
    *(b for b in by if b not in SERIES and b != "context_length"),
  ]
  lengths = long.groupby(groups)["context_length"].transform("nunique")
  complete = long[lengths == long["context_length"].nunique()]
  return cast(
    "pd.DataFrame", complete.groupby(groups, as_index=False)["value"].mean()
  )


def _beyond(table: pd.DataFrame) -> pd.DataFrame:
  table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  # An arm less a lower limit, ``X - truth-covariates``, is read here.
  table["below_2se"] = table["mean"] < -2.0 * table["se"]
  return table


#: The columns :func:`learner_rule` takes from the first version's
#: ``a1_backend.csv``.
RULE_TIMES: tuple[str, ...] = (
  "seconds_per_row",
  *(
    f"{name}_{length}"
    for length in A1_RULE_LENGTHS
    for name in ("cells", "minutes_per_cell")
  ),
  "minutes_per_cell",
  "device",
)
#: Where :func:`learner_rule`'s times come from, and why they still hold.
TIMES_NOTE = (
  "times from the first version's a1_backend.csv: the margins are the "
  "same and were not recomputed"
)
#: ``learner_rule``'s columns, the first version's then ``vine`` and ``note``.
RULE_COLUMNS: tuple[str, ...] = (
  "backend",
  "units",
  "kl_mean",
  "diff_mean",
  "diff_se",
  "seconds_per_row",
  "within_one_se",
  *RULE_TIMES[1:-2],
  "minutes_per_cell",
  "device",
  "chosen",
  "verdict",
  "vine",
  "note",
)


def learner_rule(
  frame: pd.DataFrame, paper_vine: str, times: pd.DataFrame | None = None
) -> pd.DataFrame:
  """The rule for A1's learner, on the estimator of corrected PITs.

  The counterpart of
  :func:`~npcc.experiments.summary.simulation.a1_backend_choice`, with its
  rule unchanged: among the learners whose joint KL is within one paired
  standard error of the best, the fastest per whole cell. A unit is one
  learner, ``L`` and series at d = 3; its joint KL is the mean of the chain
  and the vine ``vine-<paper_vine>``, each a whole mixture. A series
  averages its units over both ``L``, and each learner is paired with the
  best over the series. The times are the first version's, for the margins
  are the same, and the verdict is given only once every unit is in.

  Parameters
  ----------
  frame : pandas.DataFrame
      The arms' rows, with ``arm``, each at its largest ``k``.
  paper_vine : {"orders", "onedir"}
      The vine averaged with the chain.
  times : pandas.DataFrame, optional
      The first version's ``a1_backend.csv``; without it the verdict is
      withheld.

  Returns
  -------
  pandas.DataFrame
      One row per learner, in :data:`RULE_COLUMNS`: those of
      ``a1_backend.csv``, then ``vine`` and ``note``
      (:data:`TIMES_NOTE`). Empty if no unit is in.
  """
  vine = f"vine-{paper_vine}"
  joint = frame[
    (frame["metric"] == "kl")
    & frame["arm"].isin([CHAIN, vine])
    & (frame["d"] == A1_RULE_D)
    & frame["backend"].isin(A1_RULE_BACKENDS)
    & frame["context_length"].isin(A1_RULE_LENGTHS)
    & frame["rep"].isin(A1_RULE_REPS)
  ]
  if joint.empty:
    return pd.DataFrame(columns=list(RULE_COLUMNS))
  unit = ["backend", "context_length", *SERIES]
  arms = joint.groupby(unit, as_index=False).agg(
    value=("value", "mean"), arms=("arm", "nunique")
  )
  units = arms[arms["arms"] == 2]
  expected = len(A1_RULE_BACKENDS) * len(A1_RULE_LENGTHS) * len(A1_RULE_REPS)
  per_series = cast(
    "pd.DataFrame",
    units.groupby(["backend", *SERIES], as_index=False)["value"].mean(),
  )
  means = per_series.groupby("backend")["value"].mean()
  best = str(means.idxmin())
  wide = per_series.set_index([*SERIES, "backend"])["value"].unstack("backend")
  rows: list[dict[str, object]] = []
  for backend, mean in means.items():
    diff = (wide[backend] - wide[best]).dropna()
    se = (
      float(diff.std(ddof=1) / math.sqrt(len(diff)))
      if len(diff) > 1
      else math.nan
    )
    gap = float(diff.mean()) if len(diff) else math.nan
    rows.append(
      {
        "backend": backend,
        "units": int(units["backend"].eq(backend).sum()),
        "kl_mean": float(mean),
        "diff_mean": gap,
        "diff_se": se,
        "within_one_se": backend == best
        or (bool(np.isfinite(se)) and gap <= se),
      }
    )
  table = pd.DataFrame(rows)
  if times is not None:
    kept = [c for c in RULE_TIMES if c in times.columns]
    table = table.merge(times[["backend", *kept]], on="backend", how="left")
  for column in RULE_COLUMNS:
    if column not in table.columns:
      table[column] = np.nan
  table["vine"] = vine
  table["note"] = TIMES_NOTE
  withheld = (
    f"{len(units)} of {expected} backend x L x rep units"
    if len(units) < expected
    else "no times"
    if times is None
    else ""
  )
  if withheld:
    table["chosen"] = None
    table["verdict"] = f"verdict withheld: {withheld}"
    return cast("pd.DataFrame", table[list(RULE_COLUMNS)])
  eligible = table[table["within_one_se"]]
  timed = bool(eligible["minutes_per_cell"].notna().all())
  fastest = eligible.sort_values(
    "minutes_per_cell" if timed else "seconds_per_row",
    kind="stable",
    na_position="last",
  )
  chosen = str(fastest["backend"].iloc[0])
  device = table["device"].dropna()
  card = str(device.iloc[0]) if len(device) else A1_RULE_DEVICE
  table["chosen"] = table["backend"] == chosen
  speed = f"per cell on the {card}" if timed else "per row"
  table["verdict"] = (
    f"{chosen}: the fastest {speed} within one paired SE of the best, {best}"
  )
  return cast("pd.DataFrame", table[list(RULE_COLUMNS)])


def tables(
  scores: pd.DataFrame,
  paper_vine: str = "orders",
  truth: pd.DataFrame | None = None,
  times: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
  """S3's tables on corrected PITs, in today's columns.

  Each arm is read as its whole mixture (its largest ``k``) on every
  native level.

  Parameters
  ----------
  scores : pandas.DataFrame
      The cells' ``scores`` rows.
  paper_vine : {"orders", "onedir"}, default="orders"
      The vine the paired quantities read as the paper's.
  truth : pandas.DataFrame, optional
      The truth given the covariates alone (:func:`truth_scores`), one row
      per series: the arm ``truth-covariates`` of every entry of its series,
      in ``copula_kl`` alone, and a reference of the paired quantities
      (``X - truth-covariates``), a lower limit in expectation for the
      copulas of mass one given ``Z`` (see the module docstring).
  times : pandas.DataFrame, optional
      The first version's ``a1_backend.csv``, for :func:`learner_rule`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_s3a``: each arm's divergence by ``d``, ``L``, native levels,
      backend and metric (``kl`` at the fitted PITs, ``copula_kl`` at the
      true ones), with its gain over ``independence`` (on corrected PITs,
      paired within a series); ``table_s3a_pooled``: the same with each
      series averaging its ``L``; ``table_s3a_constant``: every arm less
      ``chain`` and less the paper's vine, as ``quantity`` (``X - chain``),
      paired within a series, and the correction's worth, ``independence -
      independence-uncorrected``, with ``beyond_2se`` and ``below_2se``;
      ``table_s3a_constant_pooled``: the same averaged over ``L``; and
      ``a1_backend_onedir`` and ``a1_backend_orders``, the rule for A1's
      learner with each vine (:func:`learner_rule`).

  Raises
  ------
  ValueError
      If ``paper_vine`` is neither vine output, or ``truth`` misses a
      series of ``scores``.
  """
  if paper_vine not in PAPER_VINES:
    raise ValueError(
      f"paper_vine must be one of {list(PAPER_VINES)}; got {paper_vine!r}"
    )
  frame = scores[scores["native_levels"] == "native"].copy()
  corrected = frame.groupby("cell")["decomposition"].transform(
    lambda c: (c == RECAL).any()
  )
  frame["arm"] = [
    arm_name(d, b, bool(c))
    for d, b, c in zip(
      frame["decomposition"], frame["copula_backend"], corrected, strict=True
    )
  ]
  keys = list(dict.fromkeys([*SERIES, *ENTRY, "metric"]))
  largest = frame.groupby([*keys, "arm"])["k"].transform("max")
  frame = frame[frame["k"] == largest]
  if truth is not None:
    frame = pd.concat([frame, _truth_rows(frame, truth)], ignore_index=True)
  by = [*ENTRY, "arm", "metric"]
  levels = describe(frame, by)
  wide = frame.pivot_table(index=keys, columns="arm", values="value")
  gains = []
  if INDEPENDENCE in wide.columns:
    gain = wide.rsub(wide[INDEPENDENCE], axis=0).drop(columns=INDEPENDENCE)
    gains = [gain.stack().dropna().rename("value").reset_index()]
  gain_table = (
    describe(gains[0], by).rename(
      columns={"units": "gain_units", "mean": "gain_mean", "se": "gain_se"}
    )
    if gains
    else pd.DataFrame(columns=[*by, "gain_units", "gain_mean", "gain_se"])
  )
  table = levels.merge(gain_table, on=by, how="left")
  for column in S3A_COLUMNS:
    if column not in table.columns:
      table[column] = np.nan
  out: dict[str, pd.DataFrame] = {
    "table_s3a": cast("pd.DataFrame", table[list(S3A_COLUMNS)])
  }
  long = frame[[*keys, "arm", "value"]]
  pooled = _pooled(long, [*ENTRY, "arm", "metric"])
  out["table_s3a_pooled"] = describe(
    pooled, [b for b in by if b != "context_length"]
  )
  vine = f"vine-{paper_vine}"
  quantities = []
  for reference in (CHAIN, vine, TRUTH_COVARIATES):
    if reference not in wide.columns:
      continue
    diff = wide.sub(wide[reference], axis=0).drop(columns=reference)
    diff.columns = pd.Index(
      [f"{arm} - {reference}" for arm in diff.columns], name="quantity"
    )
    quantities.append(diff.stack().dropna().rename("value").reset_index())
  if {INDEPENDENCE, UNCORRECTED} <= set(wide.columns):
    worth = (wide[INDEPENDENCE] - wide[UNCORRECTED]).rename("value")
    quantities.append(
      worth.reset_index().assign(quantity=f"{INDEPENDENCE} - {UNCORRECTED}")
    )
  if quantities:
    paired = pd.concat(quantities, ignore_index=True)
    q_by = [*ENTRY, "metric", "quantity"]
    out["table_s3a_constant"] = _beyond(describe(paired, q_by))
    out["table_s3a_constant_pooled"] = _beyond(
      describe(
        _pooled(paired, q_by), [b for b in q_by if b != "context_length"]
      )
    )
  for output in PAPER_VINES:
    out[f"a1_backend_{output}"] = learner_rule(frame, output, times)
  return out


def _truth_rows(frame: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
  """The truth given the covariates on every ``copula_kl`` entry of a series.

  The truth depends on the series alone, so each series' value is repeated
  on every ``L``, native levels and backend its cells were fitted at.
  """
  entry = list(dict.fromkeys([*SERIES, *ENTRY]))
  entries = frame.loc[frame["metric"] == "copula_kl", entry].drop_duplicates()
  values = truth.loc[truth["metric"] == "copula_kl", [*SERIES, "value"]]
  rows = entries.merge(values, on=list(SERIES), how="left", validate="m:1")
  missing = rows.loc[rows["value"].isna(), list(SERIES)].drop_duplicates()
  if len(missing):
    raise ValueError(
      "truth must hold every series of the scores; got none for "
      f"{missing.to_dict('records')}"
    )
  return cast(
    "pd.DataFrame",
    rows.assign(metric="copula_kl", arm=TRUTH_COVARIATES, k=1),
  )


def covariate_truth(
  config: StudyConfig, cell: Cell, base_seed: int, truths: Truths = DGPS
) -> pd.DataFrame:
  """The copula given the covariates alone at a series' test days.

  The cell's series is drawn again from its seeds, as the S3 run drew it;
  every cell of one series gives the same rows. At each test day, the
  truth's copula log densities at the true PITs: given the past (the
  one-step law's) and given the covariates alone
  (:meth:`~npcc.experiments.dgps.OneStepLaw.copula_given_covariates`).
  Nothing an estimator computed is read.

  Parameters
  ----------
  config : StudyConfig
      The S3 study.
  cell : Cell
      Any cell of the series.
  base_seed : int
      The run's base seed.
  truths : Truths, optional
      The DGP factory, the runner's by default.

  Returns
  -------
  pandas.DataFrame
      One row per test day: the series' columns (:data:`SERIES`),
      ``test_index``, ``row``, ``true_copula_logpdf`` (given the past),
      ``covariate_copula_logpdf`` and the true PITs ``u_true_0``, ...

  Raises
  ------
  TypeError
      If the truth's laws have no copula given the covariates alone.
  """
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(torch.device("cpu"), cell.axes())
  truth, y, x, rows, test = _series_design(cell, config, seeds, timer, truths)
  law = truth.one_step_law(y, x[:, : truth.p])
  if not isinstance(law, OneStepLaw):
    raise TypeError(
      f"cell {cell.key}'s truth must give a OneStepLaw, whose copula given "
      f"the covariates is known; got {type(law).__name__}"
    )
  at = rows.numpy()
  given = law.copula_given_covariates().copula_logpdf(test.u_true, t=at)
  axes = cell.axes()
  u_true = test.u_true.numpy()
  return pd.DataFrame(
    {
      **{key: axes[key] for key in SERIES},
      "test_index": np.arange(len(at)),
      "row": at,
      "true_copula_logpdf": test.true_copula_logpdf.numpy(),
      "covariate_copula_logpdf": given.numpy(),
      **{f"u_true_{j}": u_true[:, j] for j in range(u_true.shape[1])},
    }
  )


def truth_scores(pointwise: pd.DataFrame) -> pd.DataFrame:
  """The truth given the covariates as ``scores`` rows, one per series.

  Its log ratio to the truth at test day ``t`` is ``log c(u_t | x_t) - log
  c(u_t | past)``, and its ``copula_kl`` the negated mean over the test days,
  as every arm's: never negative in expectation, it is the information the
  series' past holds about the true PITs beyond the covariates. It is a
  lower limit for a copula of mass one given the covariates alone, at the
  true PITs and in expectation; see the module docstring for how it is
  read.

  Parameters
  ----------
  pointwise : pandas.DataFrame
      The rows of :func:`covariate_truth`, of any number of series.

  Returns
  -------
  pandas.DataFrame
      The series' columns, ``decomposition`` (``truth-covariates``),
      ``copula_backend`` (``none``), ``k``, ``metric`` (``copula_kl``),
      ``n_test``, ``value`` and ``se``.
  """
  ratio = pointwise["covariate_copula_logpdf"] - pointwise["true_copula_logpdf"]
  grouped = ratio.groupby([pointwise[key] for key in SERIES])
  out = grouped.agg(n_test="size", mean="mean", sd="std").reset_index()
  return pd.DataFrame(
    {
      **{key: out[key] for key in SERIES},
      "decomposition": TRUTH_COVARIATES,
      "copula_backend": NO_BACKEND,
      "k": 1,
      "metric": "copula_kl",
      "n_test": out["n_test"],
      "value": -out["mean"],
      "se": out["sd"] / np.sqrt(out["n_test"]),
    }
  )


def check_truth(
  pointwise: pd.DataFrame, points: pd.DataFrame
) -> dict[str, float]:
  """Check a series' drawn truth against a stored ``points`` table.

  Only the truth's columns are read: the copula log density given the past
  and, where the table holds them, the true PITs (the corrected run's do,
  the first S3 run's do not), never an estimator's.

  Parameters
  ----------
  pointwise : pandas.DataFrame
      One series' rows of :func:`covariate_truth`.
  points : pandas.DataFrame
      A cell's ``points`` table of that series, holding ``test_index``,
      ``true_copula_logpdf`` and possibly ``u_true_0``, ...

  Returns
  -------
  dict of str to float
      The gaps: ``true_copula_logpdf``, and ``u_true`` where checked.

  Raises
  ------
  ValueError
      If a gap is above :data:`REL_TOL` on the log density, or
      :data:`ABS_TOL` on the PITs.
  """
  points = points.sort_values("test_index").reset_index(drop=True)
  drawn = pointwise.sort_values("test_index").reset_index(drop=True)
  gaps = {
    "true_copula_logpdf": _gap(
      drawn["true_copula_logpdf"].to_numpy(),
      points["true_copula_logpdf"].to_numpy(),
      True,
    )
  }
  columns = [c for c in drawn.columns if c.startswith("u_true_")]
  if set(columns) <= set(points.columns):
    gaps["u_true"] = _gap(drawn[columns].to_numpy(), points[columns].to_numpy())
  if not (
    gaps["true_copula_logpdf"] <= REL_TOL and gaps.get("u_true", 0.0) <= ABS_TOL
  ):
    raise ValueError(
      "the drawn truth must match the stored points; got gaps "
      f"{gaps}. Pass the configuration and base seed the run used."
    )
  return gaps


def _truth_points(root: Path, key: str, d: int) -> pd.DataFrame | None:
  """A cell's stored ``points``, its truth's columns alone, if it has any."""
  wanted = ["test_index", "true_copula_logpdf"]
  wanted += [f"u_true_{j}" for j in range(d)]
  cell_dir = root / "cells" / key
  if (cell_dir / "points.csv").exists():
    path = cell_dir / "points.csv"
    header = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, usecols=[c for c in wanted if c in header])
  if (cell_dir / "points.parquet").exists():
    import pyarrow.parquet as pq

    path = cell_dir / "points.parquet"
    header = pq.read_schema(path).names
    return pd.read_parquet(path, columns=[c for c in wanted if c in header])
  return None


def truth_covariates(args: argparse.Namespace) -> int:
  """Write the truth given the covariates of every series, on the CPU.

  One cell per series draws it (:func:`covariate_truth`); where
  ``--points`` holds a cell of the series, the drawn truth is checked
  against its ``points`` table (:func:`check_truth`).

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      The exit status.

  Raises
  ------
  ValueError
      If ``--out`` holds files, or no cell matches.
  """
  out = cast("Path", args.out)
  if out.exists() and any(out.iterdir()):
    raise ValueError(f"--out must be a new or empty folder; {out} holds files")
  config = load_study(args.config)
  series: dict[tuple[int, int], list[Cell]] = {}
  for c in resolve_cells(config, args.base_seed, reps=_reps(args.reps)):
    if c.d in args.d:
      series.setdefault((c.d, c.rep), []).append(c)
  if not series:
    raise ValueError(f"--d and --reps must match a cell; got none for {args.d}")
  frames = []
  checks: dict[str, object] = {}
  for (d, rep), cells in sorted(series.items()):
    frame = covariate_truth(config, cells[0], args.base_seed)
    if args.points is not None:
      for c in cells:
        points = _truth_points(args.points, c.key, d)
        if points is not None:
          checks[f"d{d}-r{rep}"] = {
            "cell": c.key,
            **check_truth(frame, points),
          }
          break
    frames.append(frame)
  pointwise = pd.concat(frames, ignore_index=True)
  scores = truth_scores(pointwise)
  summary = describe(scores, ["d", "metric"])
  out.mkdir(parents=True, exist_ok=True)
  pointwise.to_csv(out / "truth_covariates_pointwise.csv", index=False)
  scores.to_csv(out / "truth_covariates.csv", index=False)
  summary.to_csv(out / "truth_covariates_summary.csv", index=False)
  record = {
    "config": str(args.config),
    "base_seed": args.base_seed,
    "series": len(series),
    "points": None if args.points is None else str(args.points),
    "checks": checks,
    "commit": code_provenance()["npcc_commit"],
  }
  replace_text(
    out / "truth_covariates.json", json.dumps(record, indent=2) + "\n"
  )
  for row in summary.to_dict("records"):
    logger.info(
      "d = %s: truth-covariates copula_kl %.4f (SE %.4f, %s series)",
      row["d"],
      row["mean"],
      row["se"],
      row["units"],
    )
  return 0


def table(args: argparse.Namespace) -> int:
  """Write :func:`tables` at ``--out`` from its finished cells.

  Beside them, ``pit_spread.csv`` gives the SD of the PITs before and after
  the correction over the series, by ``d``, learner and ``L``
  (:func:`~npcc.experiments.corrected.spread_summary`).

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      The exit status.

  Raises
  ------
  ValueError
      If ``--out`` holds no finished cell.
  """
  out = cast("Path", args.out)
  done = sorted(p.parent for p in (out / "cells").glob("*/DONE"))
  if not done:
    raise ValueError(f"--out must hold finished cells; got none in {out}")
  scores = pd.concat(
    [read_table(p / "scores", args.format) for p in done], ignore_index=True
  )
  truth = None if args.truth is None else pd.read_csv(args.truth)
  times = None if args.times is None else pd.read_csv(args.times)
  for name, frame in tables(
    scores, args.paper_vine, truth=truth, times=times
  ).items():
    frame.to_csv(out / f"{name}.csv", index=False)
  spread = [p / "corrected_pits" for p in done]
  if all(p.with_suffix(f".{args.format}").exists() for p in spread):
    rows = pd.concat(
      [read_table(p, args.format) for p in spread], ignore_index=True
    )
    spread_summary(rows, ["d", "backend", "context_length"], "series").to_csv(
      out / "pit_spread.csv", index=False
    )
  logger.info("%d cells tabulated under %s", len(done), out)
  return 0


def main(argv: Sequence[str] | None = None) -> int:
  """Run the command line.

  Parameters
  ----------
  argv : sequence of str, or None
      The arguments; ``None`` reads ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.study.corrected",
    description=(__doc__ or "").split("\n")[0],
  )
  sub = parser.add_subparsers(dest="command", required=True)
  p = sub.add_parser("run", help="fit every matching cell not yet done")
  p.add_argument("--stored", type=Path, required=True)
  p.add_argument("--points", type=Path)
  p.add_argument("--config", type=Path, required=True)
  p.add_argument("--s1-config", type=Path, required=True)
  p.add_argument("--base-seed", type=int, required=True)
  p.add_argument("--d", type=int, required=True)
  p.add_argument("--reps", default="3-12")
  p.add_argument("--backend")
  p.add_argument("--context-length", type=int)
  p.add_argument("--copula-backend", default="tabpfn-quantiles")
  p.add_argument("--correction-folds", type=int, default=5)
  p.add_argument("--hfunc-folds", type=int, default=10)
  p.add_argument(
    "--arms",
    nargs="+",
    default=[CHAIN, NOZ_CHAIN, "vine", CONSTANT_VINE, CONSTANT_GAUSSIAN],
  )
  p.add_argument("--device", default="cuda")
  p.add_argument("--limit", type=int)
  p.add_argument(
    "--dry-run", action="store_true", help="print the plan, fit nothing"
  )
  p.add_argument("--format", default="csv", choices=["csv", "parquet"])
  p.add_argument("--out", type=Path, required=True)
  t = sub.add_parser("table", help="write the S3 tables of the done cells")
  t.add_argument("--paper-vine", default="orders", choices=PAPER_VINES)
  t.add_argument(
    "--times",
    type=Path,
    help="the first version's a1_backend.csv, for the learner rule's times",
  )
  t.add_argument("--format", default="csv", choices=["csv", "parquet"])
  t.add_argument(
    "--truth",
    type=Path,
    help="truth_covariates.csv, the truth given the covariates alone",
  )
  t.add_argument("--out", type=Path, required=True)
  c = sub.add_parser(
    "truth-covariates",
    help="the truth given the covariates alone, on the CPU",
  )
  c.add_argument("--config", type=Path, required=True)
  c.add_argument("--base-seed", type=int, required=True)
  c.add_argument("--d", type=int, nargs="+", required=True)
  c.add_argument("--reps", default="3-12")
  c.add_argument("--points", type=Path)
  c.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
  )
  try:
    commands = {
      "run": run,
      "table": table,
      "truth-covariates": truth_covariates,
    }
    return commands[args.command](args)
  except ValueError as error:
    parser.error(str(error))
  return 2


if __name__ == "__main__":
  sys.exit(main())
