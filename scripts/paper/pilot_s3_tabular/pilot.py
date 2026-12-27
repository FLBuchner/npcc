"""Pilot: S3's copula step fitted by a tabular learner on S3's stored PITs.

In S3 (forecasting), a constant vine on recalibrated PITs beats the chain rule
whose factors are the cell's own time-series learner. The PITs of a good
forecast carry little serial structure, so the copula step is mostly a
regression on the known covariates; this pilot fits that regression with
TabPFN-3 (``tabpfn-quantiles``) on every training day at once, instead of a
forecaster given ``L`` days of context. No margin and no time-series learner
is fitted again: every input is read from S3's stored cells.

**Inputs, per cell.** ``--stored`` (``copula_data.npz``: the fitted PITs
``u`` of the whole series and the test rows; ``recal_pits.npz``: the stored
recalibration's ``V`` at the fitted and the true PITs); ``--overlay``
(``points``, the truth's log densities; ``pointwise``, the stored ``recal``
arm; ``members``, the chain's orders; ``scores``); ``--constant``
(``members``, the constant recalibrated vine's structures; ``scores``). The
covariates ``Z`` -- the forecasts ``X_t`` and the phase -- are drawn again
from the cell's own series through the S3 runner's ``_series_design``, with
``--config`` and ``--base-seed``, and must match the stored ``x``, the test
rows, the truth's test log densities and the true PITs
(:func:`check_design`) before they are used.

**Model.** The chain rule along each of the cell's ``K`` stored orders (checked
against :func:`~npcc.core.draw_orders` at the cell's member seed), every
factor a TabPFN-3 regression with S1's settings (``--s1-config``) and the
probit feature transform, each fitted once on the training days after the
forecasters' warm-up and evaluated on the test days. Every version starts
from the random state the cell's margins left (``rng_cpu``). Versions:

- ``a``: the fitted PITs ``U``, given ``Z``;
- ``b``: as ``a``, given also the fitted PITs of the previous
  :data:`LAGS` days (:func:`lag_features`), probit-transformed as every
  conditioning score is;
- ``c``: ``U`` with no ``Z``;
- ``d-stored``, ``d-tabpfn``: the recalibrated PITs ``V`` given ``Z``, on the
  stored recalibration and on TabPFN-3's, times the recalibrated
  independence each belongs to;
- ``e-stored``, ``e-tabpfn``: the same with no ``Z``.

**TabPFN-3's recalibration** (``recal-tabpfn``): ``d`` regressions of the
normal scores of ``U_i`` on ``Z`` (a recalibrated independence copula with
S1's settings), read out of fold on the training days (S1's five folds) and
off the fit on every training day at the test days. On its ``V`` the constant
vine (the stored constant recalibrated vine's structures,
:func:`~npcc.experiments.constant.fit_mixture` with
:data:`~npcc.experiments.constant.SELECTION_CRITERION`) and the constant
Gaussian copula are fitted, each times that recalibration
(``constant-recal-vine-tabpfn``, ``constant-recal-gaussian-tabpfn``).

**Outputs**, in a new ``--out``: per cell, ``days.csv`` (each arm's joint log
density at the fitted PITs and copula log density at the true PITs, per test
day, and their log ratios to the truth), ``factors.csv`` (every member's and
every variable's log densities, fitted and true), ``scores.csv`` (the
divergences, as the runner's), ``timing.csv`` and ``check.json``; at the
root, after ``table``, ``table.csv`` -- every version against every
reference, paired within a series, by learner and ``L`` and pooled over
``L`` as ``npcc-summary s3``'s ``table_s3a_constant_pooled.csv`` is
(``A - B`` is ``A``'s divergence less ``B``'s, negative where ``A`` is the
closer to the truth; ``se`` the standard error over series), with each
recalibration's chain given ``Z`` less the same without it
(:data:`RECAL_PAIRS`) -- and ``decision.txt``, one line per entry of
:data:`RULES` (:func:`decision`). ``--table-out`` writes both into a new
folder instead, to recompute the table from the cells' files.

Usage::

    python scripts/paper/pilot_s3_tabular/pilot.py run --backend timesfm \\
      --context-length 365 --stored $R/s3-d3-onedir-1b69cf6 \\
      --overlay $R/s3-d3-onedir-overlay-20261227 \\
      --constant $R/constant-s3-d3-20261227/s3 --config RUN.toml \\
      --s1-config configs/study_s1.toml --base-seed 317 --d 3 --reps 3-12 \\
      --out $R/pilot-s3-tabular-20261227
    python scripts/paper/pilot_s3_tabular/pilot.py table --overlay ... \\
      --constant ... --out $R/pilot-s3-tabular-20261227 [--table-out NEW]

At ``d = 5`` the stored run holds the PITs, the recalibration and the stored
arms at once: ``--stored`` and ``--overlay`` are both
``$R/s3-d5-20261224-probit``, ``--constant`` is
``$R/constant-s3-d5-20261227/s3``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch

from npcc.core import (
  FitControlsRosenblattVinecop,
  RosenblattChaincop,
  draw_orders,
)
from npcc.core._transform import TRANSFORMS
from npcc.experiments.constant import (
  SELECTION_CRITERION,
  GaussianCopula,
  fit_mixture,
  log_mean_exp,
  structure_from_json,
)
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import Cell, StudyConfig, load_study
from npcc.experiments.study.runner import (
  DGPS,
  Truths,
  _series_design,
  cell_seeds,
  copula_controls,
  member_seed,
  resolve_cells,
)
from npcc.experiments.summary.simulation import (
  _pool_lengths,
  _series_wide,
  describe,
  full_scores,
)

#: The days of fitted PITs version ``b`` conditions on.
LAGS = 7
#: The versions, in the order they are fitted.
VERSIONS: tuple[str, ...] = (
  "a",
  "b",
  "c",
  "d-stored",
  "d-tabpfn",
  "e-stored",
  "e-tabpfn",
  "d-tabpfn-raw",
  "e-tabpfn-raw",
)
#: The versions fitted with S1's controls unchanged, whose chains read
#: their conditioning scores untransformed (identity); every other
#: regression reads them through the probit.
RAW_VERSIONS: tuple[str, ...] = ("d-tabpfn-raw", "e-tabpfn-raw")
#: The references this script fits, on TabPFN-3's recalibration.
TABPFN_REFERENCES: tuple[str, ...] = (
  "recal-tabpfn",
  "constant-recal-vine-tabpfn",
  "constant-recal-gaussian-tabpfn",
)
#: The stored arms read from the overlay and the constant folder.
STORED_OVERLAY: tuple[str, ...] = ("chain", "recal")
STORED_CONSTANT: tuple[str, ...] = ("constant-vine", "constant-recal-vine")
#: What every version is compared with.
COMPARATORS: tuple[str, ...] = (
  "chain",
  "constant-vine",
  "constant-recal-vine",
  "recal",
  "constant-recal-vine-tabpfn",
  "constant-recal-gaussian-tabpfn",
  "recal-tabpfn",
)
#: TabPFN-3's references against the stored ones, ``(minuend, subtrahend)``.
REFERENCE_PAIRS: tuple[tuple[str, str], ...] = (
  ("recal-tabpfn", "recal"),
  ("constant-recal-vine-tabpfn", "constant-recal-vine"),
  ("constant-recal-vine-tabpfn", "chain"),
)
#: Each recalibration's chain with ``Z`` against the same without it.
RECAL_PAIRS: tuple[tuple[str, str], ...] = (
  ("pilot-d-stored", "pilot-e-stored"),
  ("pilot-d-tabpfn", "pilot-e-tabpfn"),
  ("pilot-d-tabpfn-raw", "pilot-e-tabpfn-raw"),
)
#: The decision lines, each fixed before its run: a name, then the version
#: and the arms it must be more than two standard errors below, on
#: :data:`RULE_BACKEND`'s cells pooled over ``L`` in :data:`RULE_METRIC`.
#: ``decides`` is the test at ``d = 5``; ``varying dependence``, for the
#: sentence on what ``Z`` adds once the margins are recalibrated, adds the
#: same chain without ``Z``. Both read the version on S1's controls
#: unchanged. At ``d = 3`` both are information.
RULE_BACKEND = "timesfm"
RULE_METRIC = "kl"
RULES: dict[str, tuple[str, tuple[str, ...]]] = {
  "decides": (
    "d-tabpfn-raw",
    ("chain", "constant-recal-vine-tabpfn", "constant-recal-gaussian-tabpfn"),
  ),
  "varying dependence": (
    "d-tabpfn-raw",
    (
      "chain",
      "constant-recal-vine-tabpfn",
      "constant-recal-gaussian-tabpfn",
      "pilot-e-tabpfn-raw",
    ),
  ),
}
#: How far the rebuilt design may be from the stored one: absolute on the
#: covariates and PITs, relative to ``1 + |stored|`` on log densities.
ABS_TOL = 1e-9
REL_TOL = 1e-6
#: The label of the pooled rows' ``context_length``.
POOLED = "pooled"


def arm_name(version: str) -> str:
  """A version's arm name in every table, ``pilot-<version>``."""
  return f"pilot-{version}"


def lag_features(u: np.ndarray, lags: int) -> np.ndarray:
  """Each row's previous ``lags`` rows of ``u``, the latest first.

  Parameters
  ----------
  u : numpy.ndarray, shape (T, d)
      A series of PITs, ``nan`` where none is available.
  lags : int
      The number of previous rows.

  Returns
  -------
  numpy.ndarray, shape (T, lags * d)
      Columns ``(k - 1) d`` to ``k d - 1`` of row ``t`` hold ``u[t - k]``;
      ``nan`` where ``t - k < 0``.
  """
  if lags < 1:
    raise ValueError(f"lags must be at least 1; got {lags}")
  t, d = u.shape
  out = np.full((t, lags * d), np.nan)
  for k in range(1, lags + 1):
    out[k:, (k - 1) * d : k * d] = u[:-k] if k < t else u[:0]
  return out


@dataclass(frozen=True)
class Stored:
  """What a cell stored, as this pilot reads it."""

  u: np.ndarray
  x: np.ndarray
  u_test: np.ndarray
  margin_logs: np.ndarray
  test_rows: np.ndarray
  rng_cpu: np.ndarray
  rng_cuda: np.ndarray
  v_fitted: np.ndarray
  v_true: np.ndarray
  u_true: np.ndarray
  recal_test_rows: np.ndarray
  points: pd.DataFrame
  recal_fitted: np.ndarray
  recal_true: np.ndarray
  orders: list[list[int]]
  structures: list[str]


def read_stored(stored: Path, overlay: Path, constant: Path) -> Stored:
  """Read one cell's stored inputs from its three folders.

  Parameters
  ----------
  stored : pathlib.Path
      The cell's folder holding ``copula_data.npz`` and ``recal_pits.npz``.
  overlay : pathlib.Path
      The cell's folder holding ``points``, ``pointwise`` and ``members``.
  constant : pathlib.Path
      The cell's folder holding the constant copulas' ``members``.

  Returns
  -------
  Stored
      The arrays, the stored ``recal`` arm's log densities at the fitted and
      the true test PITs, the chain's orders and the constant recalibrated
      vine's structures.
  """
  with np.load(stored / "copula_data.npz", allow_pickle=False) as z:
    data = {k: z[k] for k in z.files}
  with np.load(stored / "recal_pits.npz", allow_pickle=False) as z:
    recal = {k: z[k] for k in z.files}
  points = pd.read_csv(overlay / "points.csv").sort_values("test_index")
  points = points.reset_index(drop=True)
  pointwise = pd.read_csv(overlay / "pointwise.csv")
  rows = pointwise[pointwise["decomposition"] == "recal"]
  rows = rows.sort_values("test_index")
  if len(rows) != len(points) or set(rows["member"]) != {0}:
    raise ValueError(
      f"{overlay.name}'s pointwise must hold one recal member at each of its "
      f"{len(points)} test days; got {len(rows)} rows"
    )
  margin = points["margin_logpdf"].to_numpy(dtype=np.float64)
  true_joint = points["true_logpdf"].to_numpy(dtype=np.float64)
  true_copula = points["true_copula_logpdf"].to_numpy(dtype=np.float64)
  recal_fitted = rows["log_ratio"].to_numpy(dtype=np.float64) + true_joint
  recal_fitted -= margin
  recal_true = rows["copula_log_ratio"].to_numpy(dtype=np.float64)
  recal_true = recal_true + true_copula
  members = pd.read_csv(overlay / "members.csv")
  chain = members[members["decomposition"] == "chain"].sort_values("member")
  orders = [json.loads(o) for o in chain["order"]]
  constants = pd.read_csv(constant / "members.csv")
  vine = constants[
    (constants["decomposition"] == "constant")
    & (constants["copula_backend"] == "recal-vine")
  ].sort_values("member")
  return Stored(
    u=data["u"],
    x=data["x"],
    u_test=data["u_test"],
    margin_logs=data["margin_logs"],
    test_rows=data["test_rows"],
    rng_cpu=data["rng_cpu"],
    rng_cuda=data["rng_cuda"],
    v_fitted=recal["v_fitted"],
    v_true=recal["v_true"],
    u_true=recal["u_true"],
    recal_test_rows=recal["test_rows"],
    points=points,
    recal_fitted=recal_fitted,
    recal_true=recal_true,
    orders=orders,
    structures=[str(s) for s in vine["structure"]],
  )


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
  stored: Stored,
  x: np.ndarray,
  rows: np.ndarray,
  true_logpdf: np.ndarray,
  true_copula_logpdf: np.ndarray,
  u_true: np.ndarray,
) -> dict[str, float]:
  """Check a rebuilt design against what the cell stored; refuse a mismatch.

  Parameters
  ----------
  stored : Stored
      The cell's stored inputs.
  x : numpy.ndarray, shape (T, p)
      The rebuilt covariates of every day.
  rows : numpy.ndarray, shape (n_test,)
      The rebuilt test rows.
  true_logpdf, true_copula_logpdf : numpy.ndarray, shape (n_test,)
      The rebuilt truth's log densities at the test days.
  u_true : numpy.ndarray, shape (n_test, d)
      The rebuilt true PITs of the test days.

  Returns
  -------
  dict of str to float
      Every gap checked: ``x`` (all days, against ``copula_data``'s),
      ``x_points`` (the test days, against ``points``' ``x<j>``), ``rows``,
      ``true_logpdf`` and ``true_copula_logpdf`` (relative), ``u_true``
      (against ``recal_pits``'), and the stored PITs' own consistency,
      ``u_test`` and ``margin_logpdf``.

  Raises
  ------
  ValueError
      If a gap is above :data:`ABS_TOL`, or :data:`REL_TOL` for the log
      densities.
  """
  points = stored.points
  p = x.shape[1]
  x_points = points[[f"x{j + 1}" for j in range(p)]].to_numpy(np.float64)
  d = stored.u.shape[1]
  u_points = points[[f"u_{j}" for j in range(d)]].to_numpy(np.float64)
  same_rows = np.array_equal(rows, stored.test_rows) and np.array_equal(
    rows, stored.recal_test_rows
  )
  gaps = {
    "x": _gap(x, stored.x),
    "x_points": _gap(x[rows], x_points) if same_rows else math.inf,
    "rows": 0.0 if same_rows else math.inf,
    "true_logpdf": _gap(true_logpdf, points["true_logpdf"].to_numpy(), True),
    "true_copula_logpdf": _gap(
      true_copula_logpdf, points["true_copula_logpdf"].to_numpy(), True
    ),
    "u_true": (
      _gap(u_true, stored.u_true[stored.recal_test_rows])
      if same_rows
      else math.inf
    ),
    "u_test": max(
      _gap(stored.u[stored.test_rows], stored.u_test),
      _gap(stored.u_test, u_points),
    ),
    "margin_logpdf": _gap(
      stored.margin_logs.sum(axis=1), points["margin_logpdf"].to_numpy()
    ),
  }
  relative = {"true_logpdf", "true_copula_logpdf"}
  failed = {
    name: gap
    for name, gap in gaps.items()
    if not gap <= (REL_TOL if name in relative else ABS_TOL)
  }
  if failed:
    raise ValueError(
      f"the rebuilt design must match the stored cell; got gaps {failed}. "
      "Pass the configuration and base seed the run used."
    )
  return gaps


def rebuild_design(
  config: StudyConfig, cell: Cell, base_seed: int, truths: Truths = DGPS
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """A forecasting cell's covariates and test truth, drawn again on the CPU.

  Parameters
  ----------
  config : StudyConfig
      The study the cell belongs to.
  cell : Cell
      The cell, its truth resolved.
  base_seed : int
      The run's base seed.
  truths : Truths, optional
      The DGP factory, the runner's by default.

  Returns
  -------
  tuple of numpy.ndarray
      ``x`` of every day, the test rows, and the truth's joint and copula
      log densities and true PITs at the test days.
  """
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(torch.device("cpu"), cell.axes())
  _, _, x, rows, test = _series_design(cell, config, seeds, timer, truths)
  return (
    x.numpy(),
    rows.numpy(),
    test.true_logpdf.numpy(),
    test.true_copula_logpdf.numpy(),
    test.u_true.numpy(),
  )


def s1_controls(
  path: Path,
  backend: str,
  device: torch.device,
  feature_transform: str | None = "probit",
) -> FitControlsRosenblattVinecop:
  """S1's copula controls on ``backend``, with a feature transform.

  Parameters
  ----------
  path : pathlib.Path
      S1's study configuration.
  backend : str
      The copula backend.
  device : torch.device
      The device.
  feature_transform : str, or None, default="probit"
      The transform of the conditioning scores; ``None`` keeps S1's own.

  Returns
  -------
  FitControlsRosenblattVinecop
      What an S1 cell's chain on ``backend`` is fitted with, but the
      feature transform where one is given.
  """
  config = load_study(path)
  if feature_transform is not None:
    config = replace(config, feature_transform=feature_transform)
  cell = config.cells()[0]
  return copula_controls(config, cell, backend, device)


@dataclass
class Fitted:
  """One arm's log densities at the test days."""

  #: Each member's factors' log densities at the fitted arguments,
  #: ``(k, factors, n)``, and at the true ones.
  fitted: np.ndarray
  true: np.ndarray
  #: Each factor's variable, 1-based; ``0`` for a constant copula's member.
  variables: list[list[int]]


def _restore_rng(stored: Stored, device: torch.device) -> None:
  """Set the global random state to the one the cell's margins left."""
  torch.set_rng_state(torch.from_numpy(stored.rng_cpu.copy()))
  if device.type == "cuda" and stored.rng_cuda.size:
    torch.cuda.set_rng_state(torch.from_numpy(stored.rng_cuda.copy()), device)


def fit_chain(
  orders: Sequence[Sequence[int]],
  controls: FitControlsRosenblattVinecop,
  train: tuple[np.ndarray, np.ndarray | None],
  test: tuple[np.ndarray, np.ndarray, np.ndarray | None],
  device: torch.device,
) -> Fitted:
  """Fit one chain per order and read its factors at the test days.

  Parameters
  ----------
  orders : sequence of sequence of int
      The orders, 1-based.
  controls : FitControlsRosenblattVinecop
      Every factor's controls.
  train : tuple
      The training PITs ``(n_train, d)`` and covariates, or ``None``.
  test : tuple
      The test days' fitted and true PITs, ``(n_test, d)``, and covariates,
      or ``None``.
  device : torch.device
      The device.

  Returns
  -------
  Fitted
      Every member's factor log densities.
  """

  def on(a: np.ndarray | None) -> torch.Tensor | None:
    return None if a is None else torch.as_tensor(a, device=device)

  fitted, true, variables = [], [], []
  for order in orders:
    chain = RosenblattChaincop(order, device=device)
    chain.fit(on(train[0]), controls, x=on(train[1]))
    with torch.inference_mode():
      at = chain.factor_pdfs(on(test[0]), x=on(test[2]))
      at_true = chain.factor_pdfs(on(test[1]), x=on(test[2]))
    fitted.append(torch.log(at).cpu().numpy())
    true.append(torch.log(at_true).cpu().numpy())
    variables.append([int(v) for v in order[1:]])
  return Fitted(np.stack(fitted), np.stack(true), variables)


def open_unit(v: np.ndarray, eps: float) -> tuple[np.ndarray, int]:
  """``v`` clamped into ``[eps, 1 - eps]``, and how many rows moved."""
  moved = np.any((v < eps) | (v > 1.0 - eps), axis=1)
  return np.clip(v, eps, 1.0 - eps), int(moved.sum())


def _probit(u: np.ndarray, eps: float) -> np.ndarray:
  """The probit of ``u`` clamped at ``eps``, as a conditioning score's."""
  clamped = torch.as_tensor(np.clip(u, eps, 1.0 - eps))
  return TRANSFORMS["probit"].forward(clamped).numpy()


def run_cell(
  stored: Stored,
  x: np.ndarray,
  controls: FitControlsRosenblattVinecop,
  device: torch.device,
  raw_controls: FitControlsRosenblattVinecop | None = None,
  versions: Sequence[str] = VERSIONS,
) -> tuple[dict[str, Fitted], dict[str, np.ndarray], dict[str, object]]:
  """Fit the versions and TabPFN-3's references on one cell.

  Parameters
  ----------
  stored : Stored
      The cell's stored inputs.
  x : numpy.ndarray, shape (T, p)
      The covariates of every day, checked by :func:`check_design`.
  controls : FitControlsRosenblattVinecop
      Every regression's controls but those of :data:`RAW_VERSIONS`.
  device : torch.device
      The device.
  raw_controls : FitControlsRosenblattVinecop, or None, default=None
      The chains' controls in :data:`RAW_VERSIONS`, S1's unchanged;
      required where ``versions`` names one.
  versions : sequence of str, default=VERSIONS
      The versions to fit. TabPFN-3's recalibration and its constant
      copulas are fitted whichever are named.

  Returns
  -------
  fitted : dict of str to Fitted
      Each version's chains and the constant recalibrated vine and Gaussian
      copula on TabPFN-3's ``V``, keyed by arm.
  recal : dict of str to numpy.ndarray
      TabPFN-3's recalibration's per-variable log densities, ``(d, n)``, at
      the fitted (``fitted``) and the true (``true``) test PITs.
  info : dict of str to object
      The training rows of each version, the rows whose ``V`` was clamped,
      and the seconds of each step.
  """
  eps = controls.eps
  rows = stored.test_rows
  first = int(rows[0])
  u, u_test, u_true = stored.u, stored.u_test, stored.u_true[rows]
  z_test = x[rows]
  before = np.arange(u.shape[0]) < first
  plain = before & np.isfinite(u).all(axis=1)
  lags = lag_features(u, LAGS)
  lagged = plain & np.isfinite(lags).all(axis=1)
  z_lags = np.concatenate([x, _probit(np.nan_to_num(lags, nan=0.5), eps)], 1)
  v_rows = before & np.isfinite(stored.v_fitted).all(axis=1)
  v_train, moved_stored = open_unit(stored.v_fitted[v_rows], eps)
  v_test, moved_test = open_unit(stored.v_fitted[rows], eps)
  v_true, moved_true = open_unit(stored.v_true[rows], eps)
  train_rows = {
    "a": int(plain.sum()),
    "b": int(lagged.sum()),
    "stored_v": int(v_rows.sum()),
  }
  info: dict[str, object] = {
    "train_rows": train_rows,
    "first_train_row": int(np.argmax(plain)),
    "clamped_stored_v": [moved_stored, moved_test, moved_true],
  }
  seconds: dict[str, float] = {}

  def timed(name: str, fit: Callable[[], object]) -> object:
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    start = time.perf_counter()
    _restore_rng(stored, device)
    out = fit()
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    seconds[name] = time.perf_counter() - start
    return out

  def recalibrate() -> tuple[np.ndarray, ...]:
    def on(a: np.ndarray) -> torch.Tensor:
      return torch.as_tensor(a, device=device)

    model = RecalibratedIndependence(u.shape[1], device=device)
    model.fit(on(u[plain]), controls, x=on(x[plain]))
    oof = torch.stack([f.fitted_cdf() for f in model.factors_], dim=1)
    with torch.inference_mode():
      v_at = model.rosenblatt(on(u_test), x=on(z_test))
      v_at_true = model.rosenblatt(on(u_true), x=on(z_test))
      dens = model.factor_pdfs(on(u_test), x=on(z_test))
      dens_true = model.factor_pdfs(on(u_true), x=on(z_test))
    return tuple(
      t.detach().cpu().numpy()
      for t in (oof, v_at, v_at_true, torch.log(dens), torch.log(dens_true))
    )

  oof, tv_test, tv_true, rl_fit, rl_true = cast(
    "tuple[np.ndarray, ...]", timed("recal-tabpfn", recalibrate)
  )
  t_rows = np.isfinite(oof).all(axis=1)
  tv_train, moved_tab = open_unit(oof[t_rows], eps)
  tv_test, moved_tab_test = open_unit(tv_test, eps)
  tv_true, moved_tab_true = open_unit(tv_true, eps)
  train_rows["tabpfn_v"] = int(t_rows.sum())
  info["clamped_tabpfn_v"] = [moved_tab, moved_tab_test, moved_tab_true]
  z_t = x[plain][t_rows]
  orders = stored.orders
  plans = {
    "a": ((u[plain], x[plain]), (u_test, u_true, z_test)),
    "b": ((u[lagged], z_lags[lagged]), (u_test, u_true, z_lags[rows])),
    "c": ((u[plain], None), (u_test, u_true, None)),
    "d-stored": ((v_train, x[v_rows]), (v_test, v_true, z_test)),
    "d-tabpfn": ((tv_train, z_t), (tv_test, tv_true, z_test)),
    "e-stored": ((v_train, None), (v_test, v_true, None)),
    "e-tabpfn": ((tv_train, None), (tv_test, tv_true, None)),
  }
  plans["d-tabpfn-raw"] = plans["d-tabpfn"]
  plans["e-tabpfn-raw"] = plans["e-tabpfn"]
  unknown = sorted(set(versions) - set(plans))
  if unknown:
    raise ValueError(f"versions must be among {list(plans)}; got {unknown}")
  fitted: dict[str, Fitted] = {}
  for version in versions:
    train, test = plans[version]
    chosen = controls
    if version in RAW_VERSIONS:
      if raw_controls is None:
        raise ValueError(
          f"run_cell must be given raw_controls to fit {version}; got None"
        )
      chosen = raw_controls
    fitted[arm_name(version)] = cast(
      "Fitted",
      timed(
        version,
        lambda train=train, test=test, chosen=chosen: fit_chain(
          orders, chosen, train, test, device
        ),
      ),
    )
  start = time.perf_counter()
  structures = [structure_from_json(s) for s in stored.structures]
  members = fit_mixture(tv_train, structures, criterion=SELECTION_CRITERION)
  gaussian = GaussianCopula.from_data(tv_train)
  fitted["constant-recal-vine-tabpfn"] = Fitted(
    np.stack([m.logpdf(tv_test) for m in members])[:, None, :],
    np.stack([m.logpdf(tv_true) for m in members])[:, None, :],
    [[0] for _ in members],
  )
  fitted["constant-recal-gaussian-tabpfn"] = Fitted(
    gaussian.logpdf(tv_test)[None, None, :],
    gaussian.logpdf(tv_true)[None, None, :],
    [[0]],
  )
  seconds["constant-tabpfn"] = time.perf_counter() - start
  info["seconds"] = seconds
  return fitted, {"fitted": rl_fit, "true": rl_true}, info


def compose(
  stored: Stored,
  fitted: dict[str, Fitted],
  recal: dict[str, np.ndarray],
) -> pd.DataFrame:
  """Each arm's log densities and log ratios to the truth, per test day.

  A version on recalibrated PITs is the recalibrated independence it
  belongs to times its chain; the mixture of ``K`` members is the
  log-mean-exp of their log densities.

  Parameters
  ----------
  stored : Stored
      The cell's stored inputs.
  fitted : dict of str to Fitted
      From :func:`run_cell`.
  recal : dict of str to numpy.ndarray
      TabPFN-3's recalibration's per-variable log densities.

  Returns
  -------
  pandas.DataFrame
      ``arm``, ``test_index``, ``logpdf`` (joint, at the fitted PITs),
      ``copula_logpdf_true`` (at the true PITs), ``log_ratio`` and
      ``copula_log_ratio``.
  """
  points = stored.points
  margin = points["margin_logpdf"].to_numpy(np.float64)
  true_joint = points["true_logpdf"].to_numpy(np.float64)
  true_copula = points["true_copula_logpdf"].to_numpy(np.float64)
  tab = (recal["fitted"].sum(axis=0), recal["true"].sum(axis=0))
  base = {
    "stored": (stored.recal_fitted, stored.recal_true),
    "tabpfn": tab,
    "none": (np.zeros_like(margin), np.zeros_like(margin)),
  }
  arms: dict[str, tuple[np.ndarray, np.ndarray]] = {"recal-tabpfn": tab}
  for arm, f in fitted.items():
    which = (
      "stored" if "-stored" in arm else "tabpfn" if "tabpfn" in arm else "none"
    )
    r_fit, r_true = base[which]
    arms[arm] = (
      r_fit + log_mean_exp(f.fitted.sum(axis=1)),
      r_true + log_mean_exp(f.true.sum(axis=1)),
    )
  frames = []
  for arm, (cop_fit, cop_true) in arms.items():
    joint = margin + cop_fit
    frames.append(
      pd.DataFrame(
        {
          "arm": arm,
          "test_index": points["test_index"].to_numpy(),
          "logpdf": joint,
          "copula_logpdf_true": cop_true,
          "log_ratio": joint - true_joint,
          "copula_log_ratio": cop_true - true_copula,
        }
      )
    )
  return pd.concat(frames, ignore_index=True)


def factor_table(
  fitted: dict[str, Fitted], recal: dict[str, np.ndarray]
) -> pd.DataFrame:
  """Every member's and variable's log densities, fitted and true, per day.

  Parameters
  ----------
  fitted : dict of str to Fitted
      From :func:`run_cell`.
  recal : dict of str to numpy.ndarray
      TabPFN-3's recalibration's per-variable log densities.

  Returns
  -------
  pandas.DataFrame
      ``arm``, ``member``, ``factor`` (1-based), ``variable`` (1-based; ``0``
      for a constant copula's whole member), ``test_index``,
      ``logpdf_fitted`` and ``logpdf_true``.
  """
  frames = []
  every = dict(fitted)
  d = recal["fitted"].shape[0]
  every["recal-tabpfn"] = Fitted(
    recal["fitted"][None], recal["true"][None], [list(range(1, d + 1))]
  )
  for arm, f in every.items():
    k, factors, n = f.fitted.shape
    for m in range(k):
      for j in range(factors):
        frames.append(
          pd.DataFrame(
            {
              "arm": arm,
              "member": m,
              "factor": j + 1,
              "variable": f.variables[m][j],
              "test_index": np.arange(n),
              "logpdf_fitted": f.fitted[m, j],
              "logpdf_true": f.true[m, j],
            }
          )
        )
  return pd.concat(frames, ignore_index=True)


def score_rows(days: pd.DataFrame, labels: dict[str, object]) -> pd.DataFrame:
  """Each arm's divergences, as the runner scores a full mixture.

  Parameters
  ----------
  days : pandas.DataFrame
      From :func:`compose`.
  labels : dict of str to object
      The cell's axis columns.

  Returns
  -------
  pandas.DataFrame
      One row per arm and metric: ``value`` is the negated mean log ratio,
      ``se`` its standard error over the test days.
  """
  rows = []
  for arm, group in days.groupby("arm", sort=False):
    for metric, column in (
      ("kl", "log_ratio"),
      ("copula_kl", "copula_log_ratio"),
    ):
      ratio = group[column].to_numpy(np.float64)
      rows.append(
        {
          **labels,
          "arm": arm,
          "metric": metric,
          "n_test": int(ratio.shape[0]),
          "value": float(-ratio.mean()),
          "se": float(ratio.std(ddof=1) / math.sqrt(ratio.shape[0])),
        }
      )
  return pd.DataFrame(rows)


def check_orders(
  stored: Stored, config: StudyConfig, cell: Cell, base_seed: int
) -> None:
  """Refuse stored orders other than those drawn at the cell's member seed."""
  seed = member_seed(cell, config, base_seed, "chain")
  drawn = draw_orders(cell.d, [seed + j for j in range(len(stored.orders))])
  if [list(o) for o in drawn] != stored.orders:
    raise ValueError(
      f"cell {cell.key}'s chain orders must be those drawn at its member "
      f"seed; got {stored.orders} against {drawn}"
    )


def _reps(text: str) -> list[int]:
  """``3-12`` or ``3,4,5`` as a list of replicates."""
  if "-" in text:
    lo, hi = (int(v) for v in text.split("-"))
    return list(range(lo, hi + 1))
  return [int(v) for v in text.split(",")]


def _labels(scores: pd.DataFrame) -> dict[str, object]:
  """A cell's axis columns, read off its first ``scores`` row."""
  drop = {
    "decomposition",
    "copula_backend",
    "k",
    "metric",
    "n_test",
    "value",
    "se",
  }
  row = scores.iloc[0]
  return {str(c): row[c] for c in scores.columns if c not in drop}


def run(args: argparse.Namespace) -> int:
  """Fit every matching cell not yet ``DONE`` under ``--out``."""
  config = load_study(args.config)
  reps = _reps(args.reps)
  cells = [
    c
    for c in resolve_cells(config, args.base_seed, reps=reps)
    if c.d == args.d
    and c.backend == args.backend
    and (args.context_length is None or c.context_length == args.context_length)
  ]
  if args.limit is not None:
    cells = cells[: args.limit]
  device = torch.device(args.device)
  controls = s1_controls(args.s1_config, args.copula_backend, device)
  raw = s1_controls(args.s1_config, args.copula_backend, device, None)
  versions = VERSIONS if args.versions is None else args.versions.split(",")
  out = args.out / "cells"
  out.mkdir(parents=True, exist_ok=True)
  for cell in cells:
    dest = out / cell.key
    if (dest / "DONE").exists():
      continue
    start = time.perf_counter()
    stored = read_stored(
      args.stored / "cells" / cell.key,
      args.overlay / "cells" / cell.key,
      args.constant / "cells" / cell.key,
    )
    x, rows, joint, copula, u_true = rebuild_design(
      config, cell, args.base_seed
    )
    gaps = check_design(stored, x, rows, joint, copula, u_true)
    check_orders(stored, config, cell, args.base_seed)
    if device.type == "cuda":
      torch.cuda.reset_peak_memory_stats(device)
    fit_start = time.perf_counter()
    fitted, recal, info = run_cell(stored, x, controls, device, raw, versions)
    gpu_seconds = time.perf_counter() - fit_start
    days = compose(stored, fitted, recal)
    labels = _labels(
      pd.read_csv(args.overlay / "cells" / cell.key / "scores.csv")
    )
    dest.mkdir(parents=True, exist_ok=True)
    days.insert(0, "cell", cell.key)
    days.to_csv(dest / "days.csv", index=False)
    factors = factor_table(fitted, recal)
    factors.insert(0, "cell", cell.key)
    factors.to_csv(dest / "factors.csv", index=False)
    score_rows(days, labels).to_csv(dest / "scores.csv", index=False)
    seconds = cast("dict[str, float]", info.pop("seconds"))
    name = (
      torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )
    peak = (
      torch.cuda.max_memory_allocated(device) / 2**20
      if device.type == "cuda"
      else math.nan
    )
    timing = pd.DataFrame(
      [
        {"cell": cell.key, "step": step, "seconds": s, "device_name": name}
        for step, s in {
          **seconds,
          "fit_total": gpu_seconds,
          "cell_total": time.perf_counter() - start,
        }.items()
      ]
    ).assign(gpu_peak_alloc_mb=peak)
    timing.to_csv(dest / "timing.csv", index=False)
    record = {
      "cell": cell.key,
      "gaps": gaps,
      **info,
      "orders": stored.orders,
      "commit": args.commit,
    }
    (dest / "check.json").write_text(json.dumps(record, indent=2) + "\n")
    (dest / "DONE").touch()
    print(
      f"{cell.key}: {gpu_seconds:.1f} s on {name}; gaps "
      f"{max(gaps.values()):.2e}",
      flush=True,
    )
  return 0


def check(args: argparse.Namespace) -> int:
  """Check every matching cell's rebuilt design and orders; fit nothing."""
  config = load_study(args.config)
  rows = []
  for cell in resolve_cells(config, args.base_seed, reps=_reps(args.reps)):
    if cell.d != args.d:
      continue
    stored = read_stored(
      args.stored / "cells" / cell.key,
      args.overlay / "cells" / cell.key,
      args.constant / "cells" / cell.key,
    )
    gaps = check_design(stored, *rebuild_design(config, cell, args.base_seed))
    check_orders(stored, config, cell, args.base_seed)
    rows.append({"cell": cell.key, **gaps})
  table = pd.DataFrame(rows)
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(args.out / "check.csv", index=False)
  print(f"{len(table)} cells pass; largest gaps:")
  print(table.drop(columns="cell").max().to_string())
  return 0


def _stored_scores(
  root: Path, keys: Sequence[str], arms: Sequence[str]
) -> pd.DataFrame:
  """The full-mixture scores of ``arms`` in the cells ``keys`` of ``root``."""
  frames = [pd.read_csv(root / "cells" / k / "scores.csv") for k in keys]
  scores = full_scores(pd.concat(frames, ignore_index=True))
  return cast("pd.DataFrame", scores[scores["arm"].isin(arms)])


def paired_table(scores: pd.DataFrame) -> pd.DataFrame:
  """Every version against every comparator, by ``L`` and pooled over it.

  Parameters
  ----------
  scores : pandas.DataFrame
      One row per cell, arm and metric, with the cell's axes, ``arm`` and
      ``value``.

  Returns
  -------
  pandas.DataFrame
      ``d``, ``context_length`` (:data:`POOLED` for the pooled rows),
      ``native_levels``, ``backend``, ``metric``, ``quantity`` (``A - B``),
      ``units``, ``mean``, ``se`` and ``beyond_2se``.
  """
  wide, keys = _series_wide(scores)
  pairs = [
    (f"{arm_name(v)} - {c}", arm_name(v), c)
    for v in VERSIONS
    for c in COMPARATORS
  ]
  pairs += [(f"{a} - {b}", a, b) for a, b in (*REFERENCE_PAIRS, *RECAL_PAIRS)]
  for name, minuend, subtrahend in pairs:
    wide[name] = (
      wide[minuend] - wide[subtrahend]
      if {minuend, subtrahend} <= set(wide.columns)
      else np.nan
    )
  long = wide.melt(
    id_vars=keys, value_vars=[p[0] for p in pairs], var_name="quantity"
  ).dropna(subset=["value"])
  by = ("d", "context_length", "native_levels", "backend", "metric", "quantity")
  per_length = describe(long, by)
  pooled = describe(
    _pool_lengths(long, ("backend", "quantity")),
    [b for b in by if b != "context_length"],
  ).assign(context_length=POOLED)
  per_length["context_length"] = per_length["context_length"].astype(str)
  table = pd.concat([per_length, pooled], ignore_index=True)[
    [*by[:5], "quantity", "units", "mean", "se"]
  ]
  table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  order = {p[0]: i for i, p in enumerate(pairs)}
  table["_q"] = table["quantity"].map(order)
  table = table.sort_values(["metric", "backend", "_q", "context_length"])
  return table.drop(columns="_q").reset_index(drop=True)


def decision(
  table: pd.DataFrame,
  units: int,
  name: str,
  version: str,
  against: Sequence[str],
) -> str:
  """Whether a version beats every reference of its rule.

  Parameters
  ----------
  table : pandas.DataFrame
      From :func:`paired_table`.
  units : int
      The series every entry of the rule must hold.
  name : str
      The line's name, a key of :data:`RULES`.
  version : str
      The version.
  against : sequence of str
      The arms it must beat.

  Returns
  -------
  str
      One line: ``HOLDS`` where every ``pilot-<version> - <arm>``, on
      :data:`RULE_BACKEND`'s cells pooled over ``L`` in :data:`RULE_METRIC`,
      is more than two standard errors below zero on all ``units`` series;
      ``FAILS`` otherwise, naming each entry; ``INCOMPLETE`` where an entry
      lacks a series.
  """
  parts, holds, complete = [], True, True
  for ref in against:
    q = f"{arm_name(version)} - {ref}"
    row = table[
      (table["backend"] == RULE_BACKEND)
      & (table["context_length"] == POOLED)
      & (table["metric"] == RULE_METRIC)
      & (table["quantity"] == q)
    ]
    if len(row) != 1 or int(row["units"].iloc[0]) != units:
      complete = False
      parts.append(f"{q}: missing")
      continue
    mean, se = float(row["mean"].iloc[0]), float(row["se"].iloc[0])
    beats = mean < -2.0 * se
    holds &= beats
    parts.append(
      f"{q} = {mean:+.4f} (SE {se:.4f}){'' if beats else ' NOT'} < -2 SE"
    )
  verdict = "INCOMPLETE" if not complete else "HOLDS" if holds else "FAILS"
  d = sorted({int(v) for v in table["d"]}) if len(table) else []
  return (
    f"decision line ({name}) {verdict}: version {version} must beat "
    f"{', '.join(against)} by more than 2 SE, {RULE_BACKEND}, pooled over "
    f"L, {RULE_METRIC}, d = {d}, {units} series; " + "; ".join(parts)
  )


def edge_list(structure: str) -> str:
  """A vine structure's edges, tree by tree, as ``a,b|c,...; ...``.

  Parameters
  ----------
  structure : str
      The structure's matrix, as JSON (``structure_json``).

  Returns
  -------
  str
      Each edge's conditioned pair, then ``|`` and its conditioning set
      from the second tree on, the edges separated by ``; `` in
      pyvinecopulib's tree and edge order.
  """
  s = structure_from_json(structure)
  order, d = s.order, int(s.dim)
  edges = []
  for t in range(d - 1):
    for e in range(d - 1 - t):
      pair = f"{order[e]},{s.struct_array(t, e)}"
      given = ",".join(str(s.struct_array(k, e)) for k in range(t))
      edges.append(f"{pair}|{given}" if given else pair)
  return "; ".join(edges)


def structure_table(constant: Path, keys: Sequence[str]) -> pd.DataFrame:
  """The constant recalibrated vine's structures each cell's test used.

  Parameters
  ----------
  constant : pathlib.Path
      The constant copulas' run, whose cells' ``members`` hold them.
  keys : sequence of str
      The cells.

  Returns
  -------
  pandas.DataFrame
      ``cell``, ``member``, ``structure`` (the matrix, as JSON) and
      ``edges`` (:func:`edge_list`), in the members' order: the structures
      ``constant-recal-vine-tabpfn`` is fitted on.
  """
  frames = []
  for key in keys:
    members = pd.read_csv(constant / "cells" / key / "members.csv")
    vine = members[
      (members["decomposition"] == "constant")
      & (members["copula_backend"] == "recal-vine")
    ].sort_values("member")
    frames.append(
      pd.DataFrame(
        {
          "cell": key,
          "member": vine["member"].to_numpy(),
          "structure": vine["structure"].astype(str).to_numpy(),
          "edges": [edge_list(str(v)) for v in vine["structure"]],
        }
      )
    )
  return pd.concat(frames, ignore_index=True)


def added_scores(
  scores: pd.DataFrame, extra: Path, keys: Sequence[str]
) -> pd.DataFrame:
  """``scores`` with the arms a second run of the same cells adds.

  Parameters
  ----------
  scores : pandas.DataFrame
      The first run's ``scores`` rows.
  extra : pathlib.Path
      The second run's ``--out``, such as a run of
      :data:`RAW_VERSIONS` alone.
  keys : sequence of str
      The cells, each of which the second run must have finished.

  Returns
  -------
  pandas.DataFrame
      ``scores`` and each arm of the second run's that ``scores`` does not
      hold for the cell; an arm both hold is read from the first run.

  Raises
  ------
  ValueError
      If a cell is not finished in ``extra``, so that no table is read off
      a partial run.
  """
  missing = [k for k in keys if not (extra / "cells" / k / "DONE").exists()]
  if missing:
    raise ValueError(
      f"{extra} must have finished every cell of the table; got "
      f"{len(missing)} missing, such as {missing[0]}"
    )
  frames = [scores]
  held = set(zip(scores["cell"], scores["arm"], strict=True))
  for key in keys:
    rows = pd.read_csv(extra / "cells" / key / "scores.csv")
    pairs = zip(rows["cell"], rows["arm"], strict=True)
    frames.append(rows[[pair not in held for pair in pairs]])
  return pd.concat(frames, ignore_index=True)


def table(args: argparse.Namespace) -> int:
  """Write ``table.csv`` and ``decision.txt`` from the finished cells.

  They go into ``--table-out`` (``--out`` by default), which must not
  hold either file already, with ``structures.csv``, every cell's
  constant recalibrated vine structures (:func:`structure_table`), and the
  same per cell in ``cells/<key>/structures.csv``.
  """
  done = sorted(p.parent for p in (args.out / "cells").glob("*/DONE"))
  keys = [p.name for p in done]
  pilot = pd.concat(
    [pd.read_csv(p / "scores.csv") for p in done], ignore_index=True
  )
  for extra in args.add or []:
    pilot = added_scores(pilot, extra, keys)
  scores = pd.concat(
    [
      pilot,
      _stored_scores(args.overlay, keys, STORED_OVERLAY),
      _stored_scores(args.constant, keys, STORED_CONSTANT),
    ],
    ignore_index=True,
  )
  scores = scores[scores["native_levels"] == "native"]
  out = paired_table(scores)
  dest = args.out if args.table_out is None else args.table_out
  dest.mkdir(parents=True, exist_ok=True)
  written = [
    dest / name for name in ("table.csv", "decision.txt", "structures.csv")
  ] + [dest / "cells" / k / "structures.csv" for k in keys]
  held = [str(p) for p in written if p.exists()]
  if held:
    raise ValueError(
      f"--table-out must not hold the files table writes; got {held[:3]}. "
      "Name a new folder."
    )
  out.to_csv(dest / "table.csv", index=False)
  structures = structure_table(args.constant, keys)
  structures.to_csv(dest / "structures.csv", index=False)
  for key, rows in structures.groupby("cell", sort=False):
    (dest / "cells" / str(key)).mkdir(parents=True, exist_ok=True)
    rows.to_csv(dest / "cells" / str(key) / "structures.csv", index=False)
  lines = [
    decision(out, args.units, name, version, against)
    for name, (version, against) in RULES.items()
  ]
  (dest / "decision.txt").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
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
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = parser.add_subparsers(dest="command", required=True)
  for name in ("run", "check", "table"):
    p = sub.add_parser(name)
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--constant", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    if name == "table":
      p.add_argument("--units", type=int, default=10)
      p.add_argument("--table-out", type=Path)
      p.add_argument("--add", type=Path, action="append")
      continue
    p.add_argument("--stored", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--base-seed", type=int, required=True)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--reps", default="3-12")
    if name == "run":
      p.add_argument("--s1-config", type=Path, required=True)
      p.add_argument("--backend", required=True)
      p.add_argument("--context-length", type=int)
      p.add_argument("--copula-backend", default="tabpfn-quantiles")
      p.add_argument("--device", default="cuda")
      p.add_argument("--limit", type=int)
      p.add_argument("--commit", default="")
      p.add_argument("--versions", help="comma-separated; default all")
  args = parser.parse_args(argv)
  command = {"run": run, "check": check, "table": table}[args.command]
  return command(args)


if __name__ == "__main__":
  sys.exit(main())
