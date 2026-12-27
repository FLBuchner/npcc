"""The copula step on corrected PITs, shared by S3 and A1.

A forecast's PITs need not be uniform given the covariates ``Z``. The
**correction** regresses each PIT on ``Z`` alone, a recalibrated independence
copula (:class:`~npcc.experiments.study._recal.RecalibratedIndependence`),
and the corrected PITs ``V = F(U | Z)`` are the data of every copula
estimator: the chain rule, the chain rule without ``Z``, the vine (read as
its averaged, one-direction and all-orders densities), the constant vine and
the constant Gaussian copula. The corrected margins are the margins times
the correction, so an estimator's joint log density at a test day is the
margins', plus the correction's, plus its copula's at ``V``. At the true
PITs the score is the copula factor alone, evaluated at the true PITs
themselves: the correction belongs to the margins, so it enters neither the
argument nor the density.

**Two learners, one path.** :func:`fit_corrected` takes the PITs and the
copula learner as inputs:

- a *tabular* learner (TabPFN-3) is fitted on the training rows, and read at
  the test rows from their covariates. The correction's values at the
  training rows are read out of fold, over ``correction_folds`` folds, and
  the vine's h-functions over ``hfunc_folds`` (S1's ``folds10``). Its
  controls are S1's (:func:`tabular_controls`), the copula features
  untransformed whatever the study's configuration says.
- a *chronological* learner (a time series forecaster) is fitted on the
  whole series and read prequentially, each test row off its own one-step
  forecast. It takes no correction: its PITs are the margins' own, as A1
  stored them; nor a chain without ``Z``, whose window columns ride with the
  covariates.

**Folds.** Every cross-fitted regression deals its rows to folds by one
permutation, seeded alike (:func:`~npcc.core._crossfit.fold_assignment`),
a row's fold its position in it modulo the fold count. On the same rows, in
the same order and with no duplicate, the ``hfunc_folds`` folds then split
each of the correction's ``correction_folds`` folds whenever the first count
is a multiple of the second; :func:`fold_nesting` checks it on a series' own
rows, and :func:`fit_corrected` refuses a series where it fails. A
duplicated row changes the permutation, and so does another row order, so
the check is made, never assumed.

**Members.** The chain's orders come from the seed alone
(:func:`~npcc.core.draw_orders`), so they are the stored ones. The vine's
structures are selected and drawn on the corrected training PITs, Dissmann's
first (:func:`~npcc.experiments.study.runner._draw_structures`), and the
constant vine takes the same ones. Every member's log densities are kept, so
the first member, the first structure and the mixture of the first ``k`` of
them, for every ``k``, are all read from one fit.

**Draws.** :meth:`CorrectedFit.sample` draws ``V`` from a copula arm at given
uniforms, and :meth:`CorrectedFit.invert_correction` maps ``V`` back to the margins'
PITs through the correction's inverse, checking that the correction gives
the draws back (:data:`ROUND_TRIP_TOLERANCE`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc.core import (
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  RosenblattChaincop,
  RosenblattVinecop,
  forecast_at,
)
from npcc.core._crossfit import fold_assignment
from npcc.core.registry import backend_spec
from npcc.experiments.constant import (
  GAUSSIAN,
  SELECTION_CRITERION,
  VINE,
  ConstantCopulas,
  fit_constant,
  structure_json,
)
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import (
  TRAININGS,
  _draw_structures,
  copula_controls,
)

if TYPE_CHECKING:
  from pathlib import Path

  import pyvinecopulib as pv

  from npcc.experiments.study._timing import StepTimer

__all__ = [
  "ARMS",
  "CHAIN",
  "CONSTANT_GAUSSIAN",
  "CONSTANT_VINE",
  "FEATURE_TRANSFORM",
  "INDEPENDENCE",
  "NOZ_CHAIN",
  "OUTPUTS",
  "ROUND_TRIP_TOLERANCE",
  "VINE_ARM",
  "ArmFit",
  "CopulaData",
  "CorrectedFit",
  "CorrectedSettings",
  "fit_corrected",
  "fold_nesting",
  "open_unit",
  "pit_spread",
  "spread_summary",
  "tabular_controls",
  "vine_label",
]

#: The chain rule along the stored orders, given ``Z``.
CHAIN = "chain"
#: The chain rule without ``Z``; the margins and the correction keep it.
NOZ_CHAIN = "chain-noz"
#: The vine, read through :data:`OUTPUTS` beside its averaged density.
VINE_ARM = "vine"
#: The constant vine mixture on the shared structures.
CONSTANT_VINE = "constant-vine"
#: The constant Gaussian copula.
CONSTANT_GAUSSIAN = "constant-gaussian"
#: The independence copula, whose draws are the uniforms themselves.
INDEPENDENCE = "independence"
#: Every copula arm :func:`fit_corrected` can fit, in fit order.
ARMS: tuple[str, ...] = (
  CHAIN,
  NOZ_CHAIN,
  VINE_ARM,
  CONSTANT_VINE,
  CONSTANT_GAUSSIAN,
)
#: The vine's outputs, each read off its evaluation, as the runner reads them.
OUTPUTS: tuple[str, ...] = ("onedir", "orders")
#: How far the correction may put a draw from the copula's after its inverse,
#: on the draws whose every coordinate is inside ``[eps, 1 - eps]``.
ROUND_TRIP_TOLERANCE = 1e-6
#: How close to ``eps``, relative to it, an inverse correction counts as
#: clamped there.
EDGE_TOLERANCE = 1e-6
#: The copula features of a tabular learner's every regression, S1's: the
#: forecasting studies' configurations name ``probit`` for their time
#: series learners, which this step does not read.
FEATURE_TRANSFORM = "identity"


def tabular_controls(
  path: Path, backend: str, device: torch.device
) -> FitControlsRosenblattVinecop:
  """S1's copula controls on ``backend``, the copula features untransformed.

  Parameters
  ----------
  path : pathlib.Path
      S1's study configuration.
  backend : str
      The tabular copula learner, such as ``tabpfn-quantiles``.
  device : torch.device
      The device.

  Returns
  -------
  FitControlsRosenblattVinecop
      What an S1 cell's chain on ``backend`` is fitted with, its feature
      transform :data:`FEATURE_TRANSFORM` whatever ``path`` names; the fold
      count is :class:`CorrectedSettings`'.
  """
  config = load_study(path)
  controls = copula_controls(config, config.cells()[0], backend, device)
  return replace(controls, feature_transform=FEATURE_TRANSFORM)


def vine_label(hfunc_folds: int) -> str:
  """The vine arm's label, the runner's training of ``hfunc_folds`` folds.

  Parameters
  ----------
  hfunc_folds : int
      The folds its h-functions are read over.

  Returns
  -------
  str
      ``vine-folds<k>``, a training the runner registers.

  Raises
  ------
  ValueError
      If the runner registers no training of that many folds.
  """
  label = f"folds{hfunc_folds}"
  if TRAININGS.get(label) != {"pit_folds": hfunc_folds}:
    raise ValueError(
      f"hfunc_folds must be a fold count the runner registers as a "
      f"training, such as 10; got {hfunc_folds}"
    )
  return f"{VINE_ARM}-{label}"


@dataclass(frozen=True)
class CopulaData:
  """One series' copula inputs.

  Attributes
  ----------
  u : numpy.ndarray, shape (T, d)
      The margins' PITs at every row, ``nan`` where a margin has none.
  x : numpy.ndarray, shape (T, p)
      The covariates ``Z`` at every row.
  train : numpy.ndarray of bool, shape (T,)
      The rows a tabular learner is fitted on; rows without every PIT are
      left out. A chronological learner reads the whole series.
  test : numpy.ndarray of int, shape (n_test,)
      The test rows, after every training row.
  u_true : numpy.ndarray, shape (n_test, d), or None
      The true PITs of the test rows, where known (a simulation).
  """

  u: np.ndarray
  x: np.ndarray
  train: np.ndarray
  test: np.ndarray
  u_true: np.ndarray | None = None

  def __post_init__(self) -> None:
    """Refuse inputs of mismatched shapes or a training row after a test."""
    t, d = self.u.shape
    if self.x.shape[0] != t or self.train.shape != (t,):
      raise ValueError(
        f"x and train must hold one row per row of u, {t}; got "
        f"{self.x.shape[0]} and {self.train.shape}"
      )
    if self.train.dtype != np.bool_:
      raise ValueError(f"train must be a boolean mask; got {self.train.dtype}")
    if self.u_true is not None and self.u_true.shape != (len(self.test), d):
      raise ValueError(
        f"u_true must be (n_test, d) = ({len(self.test)}, {d}); got "
        f"{self.u_true.shape}"
      )
    if len(self.test) and self.train[int(self.test.min()) :].any():
      raise ValueError(
        "every training row must come before the first test row; got a "
        "training row at or after it"
      )

  @property
  def fitted_rows(self) -> np.ndarray:
    """The training rows that hold every PIT, the rows a fit reads.

    Returns
    -------
    numpy.ndarray of bool, shape (T,)
        :attr:`train`, without its rows with a missing PIT.
    """
    return self.train & np.isfinite(self.u).all(axis=1)


@dataclass(frozen=True)
class CorrectedSettings:
  """How :func:`fit_corrected` fits one series.

  Attributes
  ----------
  controls : FitControlsRosenblattBicop
      Every regression's controls but the fold count, which the two
      attributes below set.
  correct : bool, default=True
      Fit the correction and every copula on its ``V``; ``False`` fits the
      copulas on the margins' own PITs.
  correction_folds : int, default=5
      The folds the correction's training values are read over; the chain,
      which reads no training value, is given them too.
  hfunc_folds : int, default=10
      The folds the vine's h-functions are read over.
  orders : tuple of tuple of int, default=()
      The chain's orders, 1-based; their number is the chain's ``K``.
  structure_seed : int, default=0
      The seed the vine's random structures are drawn from.
  k_max : int, default=5
      The vine's members at most.
  arms : tuple of str, default=ARMS
      The copula arms to fit, among :data:`ARMS`.
  criterion : str, default=SELECTION_CRITERION
      The constant vine's family selection criterion.
  """

  controls: FitControlsRosenblattBicop
  correct: bool = True
  correction_folds: int = 5
  hfunc_folds: int = 10
  orders: tuple[tuple[int, ...], ...] = ()
  structure_seed: int = 0
  k_max: int = 5
  arms: tuple[str, ...] = ARMS
  criterion: str = SELECTION_CRITERION

  def __post_init__(self) -> None:
    """Refuse unknown arms, fold counts, and what a learner cannot fit."""
    unknown = [a for a in self.arms if a not in ARMS]
    if unknown:
      raise ValueError(f"arms must be among {list(ARMS)}; got {unknown}")
    for name in ("correction_folds", "hfunc_folds"):
      value = getattr(self, name)
      if type(value) is not int or value < 2:
        raise ValueError(
          f"{name} must be an integer of at least 2; got {value!r}"
        )
    vine_label(self.hfunc_folds)
    if self.chronological:
      if self.correct:
        raise ValueError(
          "correct must be False with the chronological learner "
          f"{self.controls.backend!r}: its values are read prequentially, "
          "never out of fold, and its PITs are the margins' own"
        )
      if NOZ_CHAIN in self.arms:
        raise ValueError(
          f"arms must leave out {NOZ_CHAIN} with the chronological learner "
          f"{self.controls.backend!r}: a forecaster's window columns ride "
          "with the covariates and cannot be dropped alone"
        )

  @property
  def chronological(self) -> bool:
    """Whether the learner reads its rows as a time series.

    Returns
    -------
    bool
        The backend's declared ``requires_chronological_history``.
    """
    return backend_spec(self.controls.backend).requires_chronological_history

  def at_folds(self, folds: int) -> FitControlsRosenblattBicop:
    """The controls with ``folds`` folds.

    Parameters
    ----------
    folds : int
        The fold count.

    Returns
    -------
    FitControlsRosenblattBicop
        :attr:`controls`, its ``pit_folds`` replaced; unchanged for a
        chronological learner, which reads every value prequentially and
        keeps its default fold count.
    """
    if self.chronological:
      return self.controls
    return replace(self.controls, pit_folds=folds)


@dataclass
class ArmFit:
  """One copula arm's members, fitted, with their test log densities.

  Attributes
  ----------
  label : str
      The arm's name, such as ``chain`` or ``vine-folds10-onedir``.
  fitted : numpy.ndarray, shape (k, n_test)
      Each member's copula log density at the test rows' corrected PITs;
      the correction's density is not in it.
  true : numpy.ndarray, shape (k, n_test), or None
      Each member's copula log density at the true PITs themselves.
  described : list of str or None
      Each member's order or structure, as JSON; ``None`` for the Gaussian.
  factors_fitted : numpy.ndarray, shape (k, d - 1, n_test), or None
      A chain's factor log densities at the corrected PITs, by member.
  factors_true : numpy.ndarray, shape (k, d - 1, n_test), or None
      The same at the true PITs.
  """

  label: str
  fitted: np.ndarray
  true: np.ndarray | None
  described: list[str | None]
  factors_fitted: np.ndarray | None = None
  factors_true: np.ndarray | None = None


Member = RosenblattChaincop | RosenblattVinecop


@dataclass
class CorrectedFit:
  """A series' correction and copula arms, fitted.

  Attributes
  ----------
  data : CopulaData
      The inputs.
  settings : CorrectedSettings
      How they were fitted.
  device : torch.device
      Where every regression runs.
  correction : RecalibratedIndependence or None
      The correction; ``None`` when not corrected.
  v_train : numpy.ndarray, shape (n_train, d)
      The corrected PITs of the fitted rows, read out of fold, clamped into
      ``[eps, 1 - eps]``; the margins' PITs when not corrected.
  v_test : numpy.ndarray, shape (n_test, d)
      The corrected PITs of the test rows, clamped alike.
  correction_logs : numpy.ndarray, shape (d, n_test)
      The correction's log density of each variable at the test rows' PITs;
      zeros when not corrected.
  structures : list of pyvinecopulib.RVineStructure
      The vine's and the constant vine's structures, Dissmann's first.
  arms : dict of str to ArmFit
      Every arm read, by label: the chains, the vine's averaged density and
      each output, and the constant copulas.
  info : dict of str to object
      Row counts, clamped rows, the fold check, the PITs' spread and the
      seconds of the whole fit.
  timer : StepTimer
      Every timed step.
  members : dict of str to list
      The fitted chain and vine members, by arm label.
  constant : ConstantCopulas or None
      The fitted constant copulas.
  """

  data: CopulaData
  settings: CorrectedSettings
  device: torch.device
  correction: RecalibratedIndependence | None
  v_train: np.ndarray
  v_test: np.ndarray
  correction_logs: np.ndarray
  structures: list[pv.RVineStructure]
  arms: dict[str, ArmFit]
  info: dict[str, object]
  timer: StepTimer
  members: dict[str, list[Member]] = field(default_factory=dict)
  constant: ConstantCopulas | None = None

  def _on(self, a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float64, device=self.device)

  def _at(self, rows: np.ndarray) -> AbstractContextManager[object]:
    """Where a draw at ``rows`` reads a chronological learner's forecasts."""
    if self.settings.chronological:
      return forecast_at(torch.as_tensor(rows))
    return nullcontext()

  @torch.inference_mode()
  def sample(
    self,
    arm: str,
    members: np.ndarray,
    levels: np.ndarray,
    rows: np.ndarray,
    orders: np.ndarray | None = None,
  ) -> np.ndarray:
    """Draws of ``V`` from one arm by inverse Rosenblatt transforms.

    Parameters
    ----------
    arm : str
        :data:`INDEPENDENCE` (the levels themselves), a chain arm, the
        vine's ``-onedir`` or ``-orders`` output, or a constant copula.
    members : numpy.ndarray of int, shape (n,)
        Each draw's member, ``0`` to ``k - 1``; read by a mixture alone.
    levels : numpy.ndarray, shape (n, d)
        Independent uniforms in ``(0, 1)``.
    rows : numpy.ndarray of int, shape (n,)
        Each draw's row, whose covariates it is drawn at.
    orders : numpy.ndarray, shape (n,), or None
        Each draw's uniform choice in ``[0, 1)`` of a drawing order, for the
        vine's ``-orders`` output: a member draws along the order the choice
        picks among its own removal orders, as A1's vine mixture draws
        (:func:`~npcc.experiments.application.forecast.order_choices`).

    Returns
    -------
    numpy.ndarray, shape (n, d)
        The draws in the unit cube.

    Raises
    ------
    ValueError
        If ``arm`` has no sampler here, ``orders`` is missing for the
        all-orders vine, or a member index is out of range.
    """
    levels = np.asarray(levels, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)
    members = np.asarray(members, dtype=np.int64)
    if arm == INDEPENDENCE:
      return levels.copy()
    if arm in (CONSTANT_VINE, CONSTANT_GAUSSIAN):
      if self.constant is None:
        raise ValueError(f"arm {arm} must be fitted to be drawn from")
      which = VINE if arm == CONSTANT_VINE else GAUSSIAN
      return self.constant.sample(which, members, levels)
    fitted = arm.removesuffix("-onedir").removesuffix("-orders")
    if fitted not in self.members or (
      fitted.startswith(VINE_ARM) and fitted == arm
    ):
      raise ValueError(
        f"arm must be a fitted chain, or a vine's -onedir or -orders output, "
        f"to be drawn from; got {arm!r}, fitted {sorted(self.members)}"
      )
    along = arm.endswith("-orders")
    if along and orders is None:
      raise ValueError(f"arm {arm} must be given each draw's order")
    chosen = self.members[fitted]
    if len(members) and (members.min() < 0 or members.max() >= len(chosen)):
      raise ValueError(
        f"members must be indices in [0, {len(chosen)}); got "
        f"{members.min()} to {members.max()}"
      )
    x = None if fitted == NOZ_CHAIN else self.data.x
    out = np.empty_like(levels)
    for j, member in enumerate(chosen):
      pick = np.flatnonzero(members == j)
      if not len(pick):
        continue
      at = rows[pick]
      w = self._on(levels[pick])
      z = None if x is None else self._on(x[at])
      with self._at(at):
        if along:
          vine = cast("RosenblattVinecop", member)
          k = len(vine.removal_orders())
          picked = np.minimum((np.asarray(orders)[pick] * k).astype(int), k - 1)
          which = torch.as_tensor(picked, dtype=torch.long)
          v = vine.order_inverse_rosenblatt(w, orders=which, x=z)
        else:
          v = member.inverse_rosenblatt(w, x=z)
      out[pick] = to_numpy(v)
    return out

  @torch.inference_mode()
  def invert_correction(
    self, v: np.ndarray, rows: np.ndarray
  ) -> tuple[np.ndarray, dict[str, float]]:
    """The margins' PITs whose correction is ``v``, with the round trip.

    Parameters
    ----------
    v : numpy.ndarray, shape (n, d)
        Corrected PITs, such as an arm's draws.
    rows : numpy.ndarray of int, shape (n,)
        Each point's row, whose covariates the correction reads.

    Returns
    -------
    u : numpy.ndarray, shape (n, d)
        The correction's inverse at ``v``; ``v`` itself when not corrected.
    check : dict of str to float
        ``round_trip_max_abs_diff``, the largest gap between the
        correction of ``u`` and ``v`` on the points whose every coordinate,
        of ``v`` and of ``u``, is inside ``[eps, 1 - eps]``;
        ``round_trip_outside``, the points left out because ``v`` is not;
        and ``round_trip_clamped``, those left out because the inverse
        reached ``eps`` or ``1 - eps``, where the correction puts more than
        ``eps`` of mass beyond the clamp and its inverse stops there.

    Raises
    ------
    ValueError
        If the gap is above :data:`ROUND_TRIP_TOLERANCE`.
    """
    v = np.asarray(v, dtype=np.float64)
    if self.correction is None:
      return v.copy(), {
        "round_trip_max_abs_diff": 0.0,
        "round_trip_outside": 0.0,
        "round_trip_clamped": 0.0,
      }
    z = self._on(self.data.x[np.asarray(rows, dtype=np.int64)])
    u = self.correction.inverse_rosenblatt(self._on(v), x=z)
    back = to_numpy(self.correction.rosenblatt(u, x=z))
    eps = self.settings.controls.eps
    u_np = to_numpy(u)
    inside = ((v >= eps) & (v <= 1.0 - eps)).all(axis=1)
    edge = EDGE_TOLERANCE * eps
    clamped = ((u_np <= eps + edge) | (u_np >= 1.0 - eps - edge)).any(axis=1)
    kept = inside & ~clamped
    gap = float(np.abs(back - v)[kept].max(initial=0.0))
    if not gap <= ROUND_TRIP_TOLERANCE:
      raise ValueError(
        f"the correction must give back the copula's draws within "
        f"{ROUND_TRIP_TOLERANCE} after its inverse; got a gap of {gap}"
      )
    check = {
      "round_trip_max_abs_diff": gap,
      "round_trip_outside": float((~inside).sum()),
      "round_trip_clamped": float((inside & clamped).sum()),
    }
    return u_np, check


def open_unit(v: np.ndarray, eps: float) -> tuple[np.ndarray, int]:
  """``v`` clamped into ``[eps, 1 - eps]``, and how many rows moved.

  Parameters
  ----------
  v : numpy.ndarray, shape (n, d)
      Copula-scale values.
  eps : float
      The clamp.

  Returns
  -------
  clamped : numpy.ndarray, shape (n, d)
      The clamped values.
  moved : int
      The rows with a coordinate moved.
  """
  moved = np.any((v < eps) | (v > 1.0 - eps), axis=1)
  return np.clip(v, eps, 1.0 - eps), int(moved.sum())


def fold_nesting(
  outer_rows: np.ndarray, inner_rows: np.ndarray, outer: int, inner: int
) -> dict[str, object]:
  """Whether each of ``inner``'s folds lies in one of ``outer``'s.

  Parameters
  ----------
  outer_rows : numpy.ndarray, shape (n, p)
      One regression's rows, features and response side by side, as its
      folds are dealt from (the correction's).
  inner_rows : numpy.ndarray, shape (m, q)
      Another's (the vine's).
  outer, inner : int
      Their fold counts.

  Returns
  -------
  dict of str to object
      ``nested``, ``outer_duplicates`` and ``inner_duplicates``, the rows
      that repeat an earlier one in each.
  """

  def duplicates(rows: np.ndarray) -> int:
    return int(rows.shape[0] - np.unique(rows, axis=0).shape[0])

  a = fold_assignment(torch.as_tensor(outer_rows), outer).numpy()
  b = fold_assignment(torch.as_tensor(inner_rows), inner).numpy()
  nested = a.shape == b.shape and all(
    np.unique(a[b == f]).size == 1 for f in np.unique(b)
  )
  return {
    "nested": bool(nested),
    "outer_duplicates": duplicates(outer_rows),
    "inner_duplicates": duplicates(inner_rows),
  }


def pit_spread(v: np.ndarray) -> list[dict[str, float]]:
  """Each variable's rows, mean and standard deviation of some PITs.

  Parameters
  ----------
  v : numpy.ndarray, shape (n, d)
      PITs; rows with a missing value are left out.

  Returns
  -------
  list of dict
      One per variable: ``variable`` (0-based), ``rows``, ``mean`` and
      ``sd`` (``ddof=1``); a uniform's SD is ``1 / sqrt(12)``, about 0.289.
  """
  v = v[np.isfinite(v).all(axis=1)]
  return [
    {
      "variable": j,
      "rows": int(v.shape[0]),
      "mean": float(v[:, j].mean()) if len(v) else math.nan,
      "sd": float(v[:, j].std(ddof=1)) if len(v) > 1 else math.nan,
    }
    for j in range(v.shape[1])
  ]


def spread_summary(
  spread: pd.DataFrame, by: Sequence[str], count: str
) -> pd.DataFrame:
  """The PITs' SD before and after the correction, over the units.

  Parameters
  ----------
  spread : pandas.DataFrame
      The cells' ``corrected_pits`` rows: ``source`` (``corrected`` or the
      margins' own), ``split``, ``variable`` and ``sd``, beside ``by``.
  by : sequence of str
      The entries besides ``source``, ``split`` and ``variable``.
  count : str
      The name of the column counting the units a row of ``spread``
      belongs to (``stations`` or ``series``).

  Returns
  -------
  pandas.DataFrame
      One row per entry of ``by``, ``split``, ``variable`` and ``source``:
      the units counted (``count``) and the mean, least and largest SD
      over them (``sd_mean``, ``sd_min``, ``sd_max``). A uniform's SD is
      ``1 / sqrt(12)``, about 0.289.
  """
  keys = [*by, "split", "variable", "source"]
  return cast(
    "pd.DataFrame",
    spread.groupby(keys, as_index=False, sort=True).agg(
      **{count: ("sd", "size")},
      sd_mean=("sd", "mean"),
      sd_min=("sd", "min"),
      sd_max=("sd", "max"),
    ),
  )


@contextmanager
def _synchronized(device: torch.device) -> Iterator[None]:
  """Let the device finish before and after the block, for its timing."""
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  yield
  if device.type == "cuda":
    torch.cuda.synchronize(device)


def fit_corrected(
  data: CopulaData,
  settings: CorrectedSettings,
  *,
  device: torch.device,
  timer: StepTimer,
  before_fit: Callable[[], None] | None = None,
) -> CorrectedFit:
  """Fit the correction and every copula arm on one series.

  Parameters
  ----------
  data : CopulaData
      The PITs, covariates, training and test rows.
  settings : CorrectedSettings
      The learner's controls, the folds, the orders and the arms.
  device : torch.device
      Where every regression runs.
  timer : StepTimer
      Receives every fit and evaluation.
  before_fit : callable, optional
      Called before the correction and before each chain or vine arm's fit,
      such as to set the global random state each starts from.

  Returns
  -------
  CorrectedFit
      The fits and every arm's test log densities.

  Raises
  ------
  ValueError
      If a test row lacks a PIT, the folds do not nest on the series' rows,
      or the correction leaves a training value missing.
  """
  if {CHAIN, NOZ_CHAIN} & set(settings.arms) and not settings.orders:
    raise ValueError("settings.orders must hold the chain's orders; got none")
  start = time.perf_counter()
  controls = settings.controls
  eps = controls.eps
  d = data.u.shape[1]
  test = np.asarray(data.test, dtype=np.int64)
  u_test = data.u[test]
  if not np.isfinite(u_test).all():
    raise ValueError("every test row must hold every PIT; got a missing one")
  rows = data.fitted_rows
  x_train = data.x[rows]
  u_true = None
  moved_true = 0
  if data.u_true is not None:
    u_true, moved_true = open_unit(data.u_true, eps)
  info: dict[str, object] = {
    "train_rows": int(rows.sum()),
    "first_train_row": int(np.argmax(rows)),
    "test_rows": len(test),
    "clamped_true": moved_true,
  }

  def on(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, device=device)

  correction: RecalibratedIndependence | None = None
  correction_logs = np.zeros((d, len(test)))
  if settings.correct:
    if before_fit is not None:
      before_fit()
    model = RecalibratedIndependence(d, device=device)
    with (
      _synchronized(device),
      timer.step(
        "copula_fit",
        decomposition="correction",
        copula_backend=controls.backend,
        regressions=d,
      ),
    ):
      model.fit(
        on(data.u[rows]),
        settings.at_folds(settings.correction_folds),
        x=on(x_train),
      )
      oof = torch.stack([f.fitted_cdf() for f in model.factors_], dim=1)
      with torch.inference_mode():
        v_at = model.rosenblatt(on(u_test), x=on(data.x[test]))
        dens = model.factor_pdfs(on(u_test), x=on(data.x[test]))
    oof_np = oof.detach().cpu().numpy()
    if not np.isfinite(oof_np).all():
      missing = int((~np.isfinite(oof_np)).any(axis=1).sum())
      raise ValueError(
        "the correction must give an out-of-fold value at every training "
        f"row; got {missing} rows without one"
      )
    correction = model
    v_train, moved_train = open_unit(oof_np, eps)
    v_test, moved_test = open_unit(v_at.detach().cpu().numpy(), eps)
    correction_logs = torch.log(dens).detach().cpu().numpy()
    info["clamped_v"] = [moved_train, moved_test]
    nesting = fold_nesting(
      np.concatenate([x_train, data.u[rows]], axis=1),
      np.concatenate([x_train, v_train], axis=1),
      settings.correction_folds,
      settings.hfunc_folds,
    )
    info["folds"] = {
      "correction": settings.correction_folds,
      "hfunc": settings.hfunc_folds,
      **nesting,
    }
    if (
      settings.hfunc_folds % settings.correction_folds == 0
      and not (nesting["nested"])
    ):
      raise ValueError(
        f"the vine's {settings.hfunc_folds} folds must split each of the "
        f"correction's {settings.correction_folds} on the series' rows; "
        f"got {nesting}"
      )
  elif settings.chronological:
    v_train = data.u[rows]
    v_test = u_test
  else:
    v_train, moved_train = open_unit(data.u[rows], eps)
    v_test, moved_test = open_unit(u_test, eps)
    info["clamped_v"] = [moved_train, moved_test]
  info["spread"] = {
    "corrected_train": pit_spread(v_train),
    "corrected_test": pit_spread(v_test),
    "uncorrected_train": pit_spread(data.u[rows]),
    "uncorrected_test": pit_spread(u_test),
  }

  structures: list[pv.RVineStructure] = []
  if {VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN} & set(settings.arms):
    structures = _draw_structures(
      torch.as_tensor(v_train),
      settings.k_max,
      settings.structure_seed,
      timer,
      controls.backend,
      vine_label(settings.hfunc_folds),
    )
  info["structures"] = len(structures)
  fit = CorrectedFit(
    data=data,
    settings=settings,
    device=device,
    correction=correction,
    v_train=v_train,
    v_test=v_test,
    correction_logs=correction_logs,
    structures=structures,
    arms={},
    info=info,
    timer=timer,
  )
  for arm in settings.arms:
    if arm in (CHAIN, NOZ_CHAIN, VINE_ARM):
      if before_fit is not None:
        before_fit()
      _fit_members(fit, arm, u_true)
  if {CONSTANT_VINE, CONSTANT_GAUSSIAN} & set(settings.arms):
    _fit_constants(fit, u_true)
  info["seconds"] = time.perf_counter() - start
  return fit


def _members(fit: CorrectedFit, arm: str) -> tuple[str, list[Member], int]:
  """An arm's label, its unfitted members and its fold count."""
  settings, device = fit.settings, fit.device
  if arm == VINE_ARM:
    vines: list[Member] = [
      RosenblattVinecop(None, s, device=device) for s in fit.structures
    ]
    return vine_label(settings.hfunc_folds), vines, settings.hfunc_folds
  chains: list[Member] = [
    RosenblattChaincop(list(o), device=device) for o in settings.orders
  ]
  return arm, chains, settings.correction_folds


def _fit_members(
  fit: CorrectedFit, arm: str, u_true: np.ndarray | None
) -> None:
  """Fit one chain or vine arm's members and read their test densities."""
  settings, device, timer, data = fit.settings, fit.device, fit.timer, fit.data
  d = data.u.shape[1]
  label, members, folds = _members(fit, arm)
  controls = settings.at_folds(folds)
  backend = controls.backend
  covariates = arm != NOZ_CHAIN
  test = np.asarray(data.test, dtype=np.int64)

  def on(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, device=device)

  if settings.chronological:
    # The whole series, a row without every PIT a gap; every value it reads
    # at a training row is prequential.
    train_u = data.u.copy()
    train_u[~np.isfinite(train_u).all(axis=1)] = np.nan
    train_x = data.x
  else:
    train_u, train_x = fit.v_train, data.x[data.fitted_rows]
  regressions = d * (d - 1) if arm == VINE_ARM else d - 1
  for j, member in enumerate(members):
    with (
      _synchronized(device),
      timer.step(
        "copula_fit",
        decomposition=label,
        copula_backend=backend,
        member=j,
        regressions=regressions,
      ),
    ):
      member.fit(on(train_u), controls, x=on(train_x) if covariates else None)
  z = on(data.x[test]) if covariates else None

  def read(member: Member, u: np.ndarray) -> list[np.ndarray]:
    """The member's log density at ``u``, then its outputs or factors."""
    within: AbstractContextManager[object] = (
      forecast_at(torch.as_tensor(test))
      if settings.chronological
      else nullcontext()
    )
    with torch.inference_mode(), within:
      if isinstance(member, RosenblattVinecop):
        averaged, v_given_u, sampled = member.logpdf_by_direction(on(u), x=z)
        values = [
          averaged,
          sampled.sum(dim=0),
          member.mix_orders(v_given_u, sampled),
        ]
        return [to_numpy(v) for v in values]
      factors = torch.log(member.factor_pdfs(on(u), x=z))
      return [to_numpy(factors.sum(dim=0)), to_numpy(factors)]

  fitted: list[list[np.ndarray]] = []
  true: list[list[np.ndarray]] = []
  for j, member in enumerate(members):
    with timer.step(
      "copula_eval", decomposition=label, copula_backend=backend, member=j
    ):
      fitted.append(read(member, fit.v_test))
    if u_true is not None:
      with timer.step(
        "copula_eval_true",
        decomposition=label,
        copula_backend=backend,
        member=j,
      ):
        true.append(read(member, u_true))
  described: list[str | None] = [
    json.dumps(np.asarray(m.matrix).tolist())
    if isinstance(m, RosenblattVinecop)
    else json.dumps([int(v) for v in m.order])
    for m in members
  ]
  if arm == VINE_ARM:
    names = [label, *(f"{label}-{o}" for o in OUTPUTS)]
    for i, name in enumerate(names):
      fit.arms[name] = ArmFit(
        label=name,
        fitted=np.stack([m[i] for m in fitted]),
        true=np.stack([m[i] for m in true]) if true else None,
        described=list(described),
      )
  else:
    fit.arms[label] = ArmFit(
      label=label,
      fitted=np.stack([m[0] for m in fitted]),
      true=np.stack([m[0] for m in true]) if true else None,
      described=described,
      factors_fitted=np.stack([m[1] for m in fitted]),
      factors_true=np.stack([m[1] for m in true]) if true else None,
    )
  fit.members[label] = members


def _fit_constants(fit: CorrectedFit, u_true: np.ndarray | None) -> None:
  """Fit the constant copulas on the corrected PITs and read them."""
  settings, timer = fit.settings, fit.timer
  arms = set(settings.arms)
  criterion = settings.criterion if CONSTANT_VINE in arms else None
  with timer.step("copula_fit", decomposition="constant"):
    constant = fit_constant(
      fit.v_train,
      fit.structures,
      criterion=criterion,
      eps=settings.controls.eps,
    )
  fit.constant = constant
  with timer.step("copula_eval", decomposition="constant"):
    if CONSTANT_VINE in arms:
      fit.arms[CONSTANT_VINE] = ArmFit(
        label=CONSTANT_VINE,
        fitted=constant.member_logpdf(fit.v_test),
        true=None if u_true is None else constant.member_logpdf(u_true),
        described=[structure_json(m.structure) for m in constant.members],
      )
    if CONSTANT_GAUSSIAN in arms:
      gaussian = constant.gaussian
      fit.arms[CONSTANT_GAUSSIAN] = ArmFit(
        label=CONSTANT_GAUSSIAN,
        fitted=gaussian.logpdf(fit.v_test)[None],
        true=None if u_true is None else gaussian.logpdf(u_true)[None],
        described=[None],
      )
