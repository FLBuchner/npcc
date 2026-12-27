"""Kendall's tau against Z: how the dependence of two variables moves with Z.

The figure sets the truth, the chain, the one-direction vine and both
constant copulas side by side, in three panels. Each tau is the
unconditional Kendall's tau of two variables given Z, computed from joint
draws at that Z, not the parameter of a pair copula. Kendall's tau does not
depend on the margins, so every estimator's draws are taken on the copula
scale.

- **(a) S1** (:func:`panel_s1`): a cell of the vine process, along the
  covariate path ``x = (1/2, s, s, 1/2)``, where ``s`` moves the dependence
  alone (:data:`S_GRID`). Every point draws from the same uniforms, so the
  curves move with ``s`` and not with the draws.
- **(b) S3** (:func:`panel_s3`): a series' test days, the estimators on
  every ``stride``-th day from the first, as A1 draws, and the truth on
  every day. On corrected PITs (``s3-corrected``), the cell's copula step
  is refitted from its stored PITs and drawn only if it reproduces the
  stored log ratios (:func:`refit_gaps`); the draws are of the corrected
  PITs, whose tau given Z is the margins' PITs', the correction being
  increasing in each variable given Z. Beside the truth given the past, the
  truth given the covariates alone, which an estimator given Z can reach.
- **(c) A1** (:func:`panel_a1`): temperature and relative humidity by month,
  from the draws the application stored. A tau is computed within a station
  and day, then averaged over the days of the month and over the stations;
  draws of different days are never pooled, since the changes of the
  forecast from day to day would enter as dependence. There is no truth: in
  its place, the tau of the observed fitted PITs within a station and month,
  averaged over stations. On corrected PITs (``a1-corrected``,
  :func:`panel_a1_corrected`), the corrected run's draws, the constant
  copulas among them, and the tau of the observations' corrected PITs.

**The pair.** In panels (a) and (b), the pair shown is the one whose true
tau varies most over the points shown, by its standard deviation
(:func:`choose_pair`). It is chosen from the truth alone, so no estimator
can pick the pair on which it looks best.

**Draws.** A mixture draws as A1's draws do: each draw picks a member with
its own uniform choice and inverts its levels through that member's inverse
Rosenblatt transform (:func:`mixture_draws`). A vine member's inverse
Rosenblatt transform is the vine's sampler, so its draws are the
one-direction vine's by construction. A constant copula does not depend on
Z and has a single tau per fit, written once with no point.

**Fits.** The chain and the vine are rebuilt from a stored cell
(:func:`~npcc.experiments.study.runner.rebuild_arms`), under the refit
rule: each rebuilt mixture's mean test log density must be within
:data:`~npcc.experiments.study.runner.REBUILD_TOLERANCE` of the stored one,
and refitted margins within
:data:`~npcc.experiments.study.runner.MARGIN_MATCH_TOLERANCE`. The command
line (:func:`main`) draws nothing from a rebuild that fails.

**Constant copulas** come through :class:`ConstantCopula`, an object with
``n_uniforms`` and ``simulate(n, uniforms)``. In S1 and S3 a
:data:`ConstantFactory` fits them from the cell's training
pseudo-observations and its vine's structures; in A1 an
:data:`A1ConstantSource` gives them per station. The command line uses
:func:`npcc.experiments.constant.constant_samplers` and
:func:`npcc.experiments.application.constant.constant_samplers_at`, the
latter on the A1 configuration ``--a1-config`` or ``NPCC_A1_CONFIG`` names.

**A1 at L = 730.** Its results are not read before the final A1 summary
covers both context lengths and the constant copulas: :func:`panel_a1`
refuses a context length outside :data:`A1_READ_BEFORE_RULES` until that
summary's ``table_a1a`` holds every length of :data:`A1_CONTEXT_LENGTHS`
with every constant arm (:func:`check_a1_summary`); on corrected PITs,
until the run's ``collect`` has written them all into ``log_scores``.

Every panel is a tidy table of :data:`TAU_COLUMNS`. Run as::

    python -m npcc.experiments.tau_figure s1 --config C --in RUN --cell KEY \\
      --out OUT
    python -m npcc.experiments.tau_figure s3 --config C --in RUN --cell KEY \\
      --out OUT --fmt csv
    python -m npcc.experiments.tau_figure s3-corrected --config C \\
      --stored STORED --corrected RUN --s1-config S1 --cell KEY --out OUT
    python -m npcc.experiments.tau_figure a1 --in RUN --context-length 365 \\
      --out OUT
    python -m npcc.experiments.tau_figure a1-corrected --in RUN \\
      --context-length 730 --summary RUN/summary-SHA --out OUT
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.utils import wdm

from npcc import RosenblattVinecop, forecast_at
from npcc.experiments._study import code_provenance
from npcc.experiments.application.derived import (
  RELATIVE_HUMIDITY,
  TEMPERATURE,
)
from npcc.experiments.application.forecast import member_index
from npcc.experiments.application.seal import check_dates
from npcc.experiments.application.series import MODELED
from npcc.experiments.constant import log_mean_exp

if TYPE_CHECKING:
  from pyvinecopulib import RVineStructure

  from npcc.experiments.study.corrected import CorrectedCell
  from npcc.experiments.study.runner import RebuiltCell

__all__ = [
  "A1_ARMS",
  "A1_CONTEXT_LENGTHS",
  "A1_READ_BEFORE_RULES",
  "A1_SUMMARY_TABLES",
  "CONSTANT_ARMS",
  "S_GRID",
  "TAU_COLUMNS",
  "TRUTH_COVARIATES",
  "A1ConstantSource",
  "ConstantCopula",
  "ConstantFactory",
  "InverseRosenblatt",
  "OneStepSampler",
  "OrderedInverseRosenblatt",
  "TauPanel",
  "TruthSampler",
  "a1_day_taus",
  "a1_pit_taus",
  "check_a1_summary",
  "choose_pair",
  "kendall_tau",
  "main",
  "mixture_draws",
  "pair_taus",
  "pairs",
  "panel_a1",
  "panel_s1",
  "panel_s3",
  "refit_gaps",
  "s1_path",
]

logger = logging.getLogger(__name__)

#: The columns of every panel's table: the panel, the estimator, the pair's
#: label, the point -- ``z`` (S1's ``s``), ``day`` (S3's test day, from 0)
#: or ``month`` (A1's, 1 to 12), empty where unused and for a constant
#: copula -- its tau, the draws per point, and ``units``, the stations a
#: tau of A1 averages over (1 elsewhere).
TAU_COLUMNS: tuple[str, ...] = (
  "panel",
  "estimator",
  "pair",
  "z",
  "day",
  "month",
  "tau",
  "n_draws",
  "units",
)

#: S1's points: ``s = 0.05, 0.10, ..., 0.95``.
S_GRID: np.ndarray = np.round(np.arange(1, 20) * 0.05, 2)

#: The constant copulas' estimator names, as the figure labels them.
CONSTANT_ARMS: tuple[str, ...] = ("constant-vine", "constant-gaussian")

#: The estimator name of panel (b)'s truth given the covariates alone.
TRUTH_COVARIATES = "truth-covariates"

#: A1's stored arms the figure reads, by the estimator they show: both
#: mixtures draw from their members' samplers, so the vine's draws are the
#: one-direction vine's.
A1_ARMS: dict[str, str] = {"chain-mixture": "chain", "vine-mixture": "vine"}

#: Every context length of A1.
A1_CONTEXT_LENGTHS: tuple[int, ...] = (365, 730)

#: The tables of ``npcc-summary a1`` that name an arm per context length:
#: the main table, and the constant copulas' station means.
A1_SUMMARY_TABLES: tuple[str, ...] = (
  "table_a1a",
  "a1_added_after_l365_constant_station_scores",
)

#: The table of the corrected run's ``collect`` that names an arm per
#: context length: every station's, day's and arm's log score.
A1_CORRECTED_SUMMARY_TABLES: tuple[str, ...] = ("log_scores",)

#: The corrected A1 run's arms drawn by day in panel (c), by their stored
#: names; the constant copulas are drawn too, and read as one tau.
A1_CORRECTED_ARMS: tuple[str, ...] = ("chain", "vine-orders")

#: The context lengths whose results had been read before the rules of the
#: figure were fixed; any other is read only after the final A1 summary.
A1_READ_BEFORE_RULES: tuple[int, ...] = (365,)

#: Levels are kept this far inside the unit interval, as A1 keeps them.
_LEVEL_EPS = 1e-10

#: Draws per call of a member's inverse Rosenblatt transform, at most: the
#: block A1 draws in.
_BLOCK = 4096


class InverseRosenblatt(Protocol):
  """A fitted member of a mixture: its inverse Rosenblatt transform."""

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Map independent uniforms ``(m, d)`` to copula-scale draws ``(m, d)``."""
    ...


class OrderedInverseRosenblatt(InverseRosenblatt, Protocol):
  """A fitted vine member that also draws along any of its removal orders."""

  def removal_orders(self) -> list[list[int]]:
    """Every order in which the variables can be removed."""
    ...

  def order_inverse_rosenblatt(
    self,
    w: torch.Tensor,
    /,
    *,
    orders: torch.Tensor,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Map uniforms ``(m, d)`` to draws, point ``i`` along ``orders[i]``."""
    ...


class ConstantCopula(Protocol):
  """A fitted copula that does not depend on Z.

  ``simulate(n, uniforms)`` maps ``n`` rows of ``n_uniforms`` independent
  uniforms to ``n`` draws on the copula scale, ``(n, d)``. A mixture reads
  the member it draws from off its extra uniform columns, as
  :class:`~npcc.experiments.constant.ConstantSampler` does.
  """

  @property
  def n_uniforms(self) -> int:
    """The uniforms one draw reads."""
    ...

  def simulate(self, n: int, uniforms: np.ndarray) -> np.ndarray:
    """Map uniforms ``(n, n_uniforms)`` to copula-scale draws ``(n, d)``."""
    ...


class TruthSampler(Protocol):
  """An i.i.d. truth as a map from uniforms to draws given covariates."""

  d: int
  p: int
  n_uniforms: int

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Map uniforms ``(n, n_uniforms)`` to draws of ``Y | X = x``, ``(n, d)``."""
    ...


class OneStepSampler(Protocol):
  """A series' exact one-step laws, as S3's truth gives them."""

  def sample(
    self, generator: torch.Generator, t: int | None = None, n: int = 1
  ) -> torch.Tensor:
    """Draw ``n`` times from day ``t``'s one-step law, ``(n, d)``."""
    ...


#: Fits the constant copulas of an S1 or S3 cell: from its training
#: pseudo-observations ``(n, d)`` and its vine mixture's structures, to the
#: fitted copulas by estimator name (:data:`CONSTANT_ARMS`).
ConstantFactory = Callable[
  [np.ndarray, "Sequence[RVineStructure]"], Mapping[str, ConstantCopula]
]

#: The constant copulas of an A1 cell, from its folder, by estimator name.
A1ConstantSource = Callable[[Path], Mapping[str, ConstantCopula]]


@dataclass
class TauPanel:
  """One panel of the figure.

  Attributes
  ----------
  frame : pandas.DataFrame
      The panel's taus, one row per estimator and point, in
      :data:`TAU_COLUMNS`.
  pair : tuple of int
      The two variables shown, zero-based.
  pair_sd : pandas.DataFrame
      How the pair was chosen: per pair, ``pair`` and the standard
      deviation ``truth_sd`` of the true tau over the points shown; empty
      where the pair is fixed, as in A1.
  """

  frame: pd.DataFrame
  pair: tuple[int, int]
  pair_sd: pd.DataFrame


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
  """Kendall's tau of two samples, by vinecopulib's ``wdm``.

  Parameters
  ----------
  a, b : numpy.ndarray, shape (m,)
      Paired draws.

  Returns
  -------
  float
      Kendall's tau, with ties handled as ``wdm`` handles them.
  """
  x = np.ascontiguousarray(a, dtype=np.float64)
  y = np.ascontiguousarray(b, dtype=np.float64)
  return float(wdm(x, y, "tau"))


def pairs(d: int) -> list[tuple[int, int]]:
  """Every pair of ``d`` variables, zero-based, in lexicographic order.

  Parameters
  ----------
  d : int
      The number of variables.

  Returns
  -------
  list of tuple of int
      ``(i, j)`` with ``i < j``.
  """
  return list(itertools.combinations(range(d), 2))


def pair_taus(draws: np.ndarray) -> np.ndarray:
  """Kendall's tau of every pair of columns of joint draws.

  Parameters
  ----------
  draws : numpy.ndarray, shape (m, d)
      Joint draws at one point.

  Returns
  -------
  numpy.ndarray, shape (d (d - 1) / 2,)
      One tau per pair, in the order of :func:`pairs`.
  """
  return np.array(
    [kendall_tau(draws[:, i], draws[:, j]) for i, j in pairs(draws.shape[1])]
  )


def choose_pair(truth_taus: np.ndarray) -> int:
  """The pair whose true tau varies most over the points shown.

  Parameters
  ----------
  truth_taus : numpy.ndarray, shape (n_points, n_pairs)
      The truth's tau of every pair at every point.

  Returns
  -------
  int
      The index of the pair with the largest standard deviation over the
      points; the first of several equal ones.

  Raises
  ------
  ValueError
      If there are fewer than two points, over which nothing varies.
  """
  if truth_taus.ndim != 2 or truth_taus.shape[0] < 2:
    raise ValueError(
      "choose_pair must be given the truth's taus at two points or more, "
      f"(n_points, n_pairs); got shape {truth_taus.shape}"
    )
  return int(np.argmax(truth_taus.std(axis=0)))


def mixture_draws(
  members: Sequence[InverseRosenblatt],
  levels: torch.Tensor,
  choices: np.ndarray,
  x: torch.Tensor | None = None,
  rows: torch.Tensor | None = None,
  orders: np.ndarray | None = None,
) -> torch.Tensor:
  """Draws from an equal-weight mixture, from given random numbers.

  Draw ``i`` is the inverse Rosenblatt transform of ``levels[i]`` through
  the member ``choices[i]`` picks (:func:`~npcc.experiments.application.
  forecast.member_index`), at covariates ``x[i]``, and, for a member of
  one-step forecasters, as the forecast of fitted row ``rows[i]``. With
  ``orders``, each member is a vine drawn along the removal order
  ``orders[i]`` picks among its own, ``floor(k v)`` of ``k``, as A1's vine
  mixture draws: the draws then have the density averaged over the orders.

  Parameters
  ----------
  members : sequence of InverseRosenblatt
      The mixture's fitted members.
  levels : torch.Tensor, shape (m, d)
      Independent uniforms.
  choices : numpy.ndarray, shape (m,)
      Each draw's uniform choice of a member, in ``[0, 1)``.
  x : torch.Tensor, shape (m, p), or None, optional
      Each draw's covariates; ``None`` unconditionally.
  rows : torch.Tensor, shape (m,), or None, optional
      Each draw's fitted row, read under :func:`~npcc.forecast_at`.
  orders : numpy.ndarray, shape (m,), or None, optional
      Each draw's uniform choice of a removal order, in ``[0, 1)``; the
      members must then be :class:`OrderedInverseRosenblatt`.

  Returns
  -------
  torch.Tensor, shape (m, d)
      Copula-scale draws, on the CPU.

  Raises
  ------
  ValueError
      If there is no member, or the inputs do not hold one row per draw.
  """
  m = int(levels.shape[0])
  if not members:
    raise ValueError("mixture_draws must be given at least one member; got 0")
  sizes = {"choices": len(choices)}
  if orders is not None:
    sizes["orders"] = len(orders)
  if x is not None:
    sizes["x"] = int(x.shape[0])
  if rows is not None:
    sizes["rows"] = int(rows.shape[0])
  wrong = {name: size for name, size in sizes.items() if size != m}
  if wrong:
    raise ValueError(
      f"mixture_draws must be given one row per draw, {m}; got {wrong}"
    )
  out = torch.empty(levels.shape, dtype=torch.float64)
  picks = member_index(np.asarray(choices), len(members))
  for j, member in enumerate(members):
    chosen = torch.as_tensor(np.flatnonzero(picks == j))
    if chosen.numel() == 0:
      continue
    at = None if x is None else x[chosen]
    block = nullcontext() if rows is None else forecast_at(rows[chosen])
    with torch.no_grad(), block:
      if orders is None:
        u = member.inverse_rosenblatt(levels[chosen], x=at)
      else:
        vine = cast("OrderedInverseRosenblatt", member)
        k = len(vine.removal_orders())
        picked = np.minimum((orders[chosen.numpy()] * k).astype(int), k - 1)
        which = torch.as_tensor(picked, dtype=torch.long)
        u = vine.order_inverse_rosenblatt(levels[chosen], orders=which, x=at)
    out[chosen] = u.detach().to("cpu", torch.float64)
  return out


def _uniforms(seed: int, role: int, shape: tuple[int, ...]) -> np.ndarray:
  """Uniforms of one role, the same for every point they are used at."""
  rng = np.random.default_rng([seed, role])
  return np.clip(rng.random(shape), _LEVEL_EPS, 1.0 - _LEVEL_EPS)


def _point_draws(
  members: Sequence[InverseRosenblatt],
  levels: np.ndarray,
  choices: np.ndarray,
  x: torch.Tensor | None,
  rows: torch.Tensor | None,
  n_points: int,
  orders: np.ndarray | None = None,
) -> np.ndarray:
  """Draws at every point from the same levels and choices, ``(P, m, d)``.

  Point ``k`` reads ``x[k]`` and ``rows[k]``; points are drawn in blocks
  of at most :data:`_BLOCK` draws per call.
  """
  m, d = levels.shape
  out = np.empty((n_points, m, d))
  block = max(1, _BLOCK // m)
  for start in range(0, n_points, block):
    span = range(start, min(start + block, n_points))
    k = len(span)
    index = torch.as_tensor(list(span)).repeat_interleave(m)
    draws = mixture_draws(
      members,
      torch.as_tensor(np.tile(levels, (k, 1))),
      np.tile(choices, k),
      x=None if x is None else x[index],
      rows=None if rows is None else rows[index],
      orders=None if orders is None else np.tile(orders, k),
    )
    out[start : start + k] = draws.numpy().reshape(k, m, d)
  return out


def _pair_label(pair: tuple[int, int], names: Sequence[str] | None) -> str:
  if names is None:
    return f"Y{pair[0] + 1}-Y{pair[1] + 1}"
  return f"{names[pair[0]]}-{names[pair[1]]}"


def _rows(panel: str, records: list[dict[str, object]]) -> pd.DataFrame:
  frame = pd.DataFrame(records)
  frame.insert(0, "panel", panel)
  for column in TAU_COLUMNS:
    if column not in frame.columns:
      frame[column] = np.nan
  return cast("pd.DataFrame", frame[list(TAU_COLUMNS)])


def _constant_taus(
  constants: Mapping[str, ConstantCopula],
  pair: tuple[int, int],
  n: int,
  seed: int,
) -> dict[str, float]:
  """Each constant copula's tau of ``pair``, from ``n`` draws."""
  taus: dict[str, float] = {}
  for role, (name, copula) in enumerate(sorted(constants.items()), start=10):
    w = _uniforms(seed, role, (n, copula.n_uniforms))
    draws = np.asarray(copula.simulate(n, w))
    taus[name] = kendall_tau(draws[:, pair[0]], draws[:, pair[1]])
  return taus


def _constant_rows(
  constants: Mapping[str, ConstantCopula],
  pair: tuple[int, int],
  label: str,
  n: int,
  seed: int,
) -> list[dict[str, object]]:
  """One row per constant copula, with no point."""
  return [
    {"estimator": name, "pair": label, "tau": tau, "n_draws": n, "units": 1}
    for name, tau in _constant_taus(constants, pair, n, seed).items()
  ]


def _pair_sd(
  truth_taus: np.ndarray, d: int, names: Sequence[str] | None
) -> pd.DataFrame:
  return pd.DataFrame(
    {
      "pair": [_pair_label(p, names) for p in pairs(d)],
      "truth_sd": truth_taus.std(axis=0),
    }
  )


def s1_path(s: np.ndarray = S_GRID) -> torch.Tensor:
  """S1's covariate path, ``x = (1/2, s, s, 1/2)``.

  Parameters
  ----------
  s : numpy.ndarray, shape (P,), default=S_GRID
      The dependence index at each point.

  Returns
  -------
  torch.Tensor, shape (P, 4)
      One covariate row per point: ``x1`` and ``x4``, which do not move the
      dependence, at one half, and ``x2 = x3 = s``, so that
      ``s_x = (x2 + x3) / 2 = s``.
  """
  s_t = torch.as_tensor(np.asarray(s, dtype=np.float64))
  half = torch.full_like(s_t, 0.5)
  return torch.stack([half, s_t, s_t, half], dim=1)


def _drawn(
  mixtures: Mapping[str, Sequence[InverseRosenblatt]],
  ordered: Mapping[str, Sequence[OrderedInverseRosenblatt]] | None,
  orders: np.ndarray,
) -> list[tuple[str, Sequence[InverseRosenblatt], np.ndarray | None]]:
  """Every mixture to draw, with the order choices of those drawn along one."""
  drawn: list[tuple[str, Sequence[InverseRosenblatt], np.ndarray | None]]
  drawn = [(name, members, None) for name, members in mixtures.items()]
  drawn += [
    (name, members, orders) for name, members in (ordered or {}).items()
  ]
  return drawn


def panel_s1(
  truth: TruthSampler,
  mixtures: Mapping[str, Sequence[InverseRosenblatt]],
  constants: Mapping[str, ConstantCopula],
  *,
  s: np.ndarray = S_GRID,
  n_draws: int = 1000,
  n_truth: int = 20000,
  seed: int = 0,
  ordered: Mapping[str, Sequence[OrderedInverseRosenblatt]] | None = None,
) -> TauPanel:
  """Panel (a): every estimator's tau along S1's covariate path.

  The truth draws ``n_truth`` times at each point and every mixture
  ``n_draws`` times, each from one set of uniforms used at every point
  (and one set of member choices). The pair is the truth's most variable
  over the path; each constant copula draws ``n_truth`` times, once.

  Parameters
  ----------
  truth : TruthSampler
      The cell's truth, with four covariates: a ``ConditionalDGP``.
  mixtures : mapping of str to sequence of InverseRosenblatt
      The fitted members of each mixture, by estimator name: ``chain`` and
      ``vine``.
  constants : mapping of str to ConstantCopula
      The constant copulas, by estimator name; may be empty.
  s : numpy.ndarray, default=S_GRID
      The points of the path.
  n_draws : int, default=1000
      Draws per point of each mixture.
  n_truth : int, default=20000
      Draws per point of the truth, and of each constant copula.
  seed : int, default=0
      Seeds every uniform.
  ordered : mapping of str to sequence of OrderedInverseRosenblatt, optional
      Vine mixtures drawn along a removal order each draw picks uniformly
      (:func:`mixture_draws`), by estimator name, such as ``vine-orders``.

  Returns
  -------
  TauPanel
      Panel ``a``; ``z`` is ``s``.

  Raises
  ------
  ValueError
      If the truth does not take four covariates.
  """
  x = s1_path(s)
  if truth.p != x.shape[1]:
    raise ValueError(
      f"panel_s1 reads a truth with {x.shape[1]} covariates, as S1's; got "
      f"p = {truth.p}"
    )
  d = truth.d
  w_truth = torch.as_tensor(_uniforms(seed, 0, (n_truth, truth.n_uniforms)))
  truth_taus = np.stack(
    [
      pair_taus(truth.from_uniforms(w_truth, row.expand(n_truth, -1)).numpy())
      for row in x
    ]
  )
  index = choose_pair(truth_taus)
  pair = pairs(d)[index]
  label = _pair_label(pair, None)
  records: list[dict[str, object]] = [
    {
      "estimator": "truth",
      "pair": label,
      "z": float(z),
      "tau": float(t),
      "n_draws": n_truth,
      "units": 1,
    }
    for z, t in zip(s, truth_taus[:, index], strict=True)
  ]
  levels = _uniforms(seed, 1, (n_draws, d))
  choices = _uniforms(seed, 2, (n_draws,))
  orders = _uniforms(seed, 3, (n_draws,))
  for name, members, along in _drawn(mixtures, ordered, orders):
    draws = _point_draws(members, levels, choices, x, None, len(s), along)
    for z, at in zip(s, draws, strict=True):
      records.append(
        {
          "estimator": name,
          "pair": label,
          "z": float(z),
          "tau": kendall_tau(at[:, pair[0]], at[:, pair[1]]),
          "n_draws": n_draws,
          "units": 1,
        }
      )
  records.extend(_constant_rows(constants, pair, label, n_truth, seed))
  return TauPanel(_rows("a", records), pair, _pair_sd(truth_taus, d, None))


def panel_s3(
  law: OneStepSampler,
  mixtures: Mapping[str, Sequence[InverseRosenblatt]],
  constants: Mapping[str, ConstantCopula],
  *,
  x: torch.Tensor,
  test_rows: np.ndarray,
  stride: int = 7,
  n_draws: int = 500,
  n_truth: int = 20000,
  seed: int = 0,
  covariate_law: OneStepSampler | None = None,
  ordered: Mapping[str, Sequence[OrderedInverseRosenblatt]] | None = None,
) -> TauPanel:
  """Panel (b): every estimator's tau on a series' test days.

  The truth draws ``n_truth`` times on every test day, and the pair is its
  most variable over them. Every mixture draws ``n_draws`` times on the
  first test day and every ``stride``-th day after it, each draw read as
  the one-step forecast of its day (:func:`~npcc.forecast_at`). Every day
  draws from the same uniforms, the truth's and the mixtures' alike. A
  ``covariate_law`` adds the truth given the covariates alone,
  ``truth-covariates``, on every day from the truth's uniforms, on the pair
  the truth chose.

  Parameters
  ----------
  law : OneStepSampler
      The truth's one-step laws, row ``t`` the law of day ``t``.
  mixtures : mapping of str to sequence of InverseRosenblatt
      The fitted members of each mixture, by estimator name.
  constants : mapping of str to ConstantCopula
      The constant copulas, by estimator name; may be empty.
  x : torch.Tensor, shape (T, p)
      The covariates every regression conditions on, a row per day.
  test_rows : numpy.ndarray of int
      The test days' rows, consecutive.
  stride : int, default=7
      Draw the mixtures every ``stride``-th test day.
  n_draws : int, default=500
      Draws per day of each mixture.
  n_truth : int, default=20000
      Draws per day of the truth, and of each constant copula.
  seed : int, default=0
      Seeds every uniform.
  covariate_law : OneStepSampler, optional
      The laws whose copula is the truth's given the covariates alone
      (:meth:`~npcc.experiments.dgps.OneStepLaw.copula_given_covariates`);
      ``None`` leaves that line out.
  ordered : mapping of str to sequence of OrderedInverseRosenblatt, optional
      Vine mixtures drawn along a removal order each draw picks uniformly
      (:func:`mixture_draws`), by estimator name, such as ``vine-orders``.

  Returns
  -------
  TauPanel
      Panel ``b``; ``day`` counts test days from 0.

  Raises
  ------
  ValueError
      If ``stride`` is not positive.
  """
  if stride < 1:
    raise ValueError(f"stride must be >= 1; got {stride}")
  rows = np.asarray(test_rows, dtype=np.int64)
  first = int(rows[0])
  taus: list[np.ndarray] = []
  d = 0
  for t in rows:
    # A fresh generator per day: every day reads the same uniforms.
    generator = torch.Generator().manual_seed(seed)
    drawn_truth = law.sample(generator, t=int(t), n=n_truth).numpy()
    d = drawn_truth.shape[1]
    taus.append(pair_taus(drawn_truth))
  truth_taus = np.stack(taus)
  index = choose_pair(truth_taus)
  pair = pairs(d)[index]
  label = _pair_label(pair, None)
  records: list[dict[str, object]] = [
    {
      "estimator": "truth",
      "pair": label,
      "day": int(t) - first,
      "tau": float(tau),
      "n_draws": n_truth,
      "units": 1,
    }
    for t, tau in zip(rows, truth_taus[:, index], strict=True)
  ]
  if covariate_law is not None:
    for t in rows:
      generator = torch.Generator().manual_seed(seed)
      draws = covariate_law.sample(generator, t=int(t), n=n_truth).numpy()
      records.append(
        {
          "estimator": TRUTH_COVARIATES,
          "pair": label,
          "day": int(t) - first,
          "tau": kendall_tau(draws[:, pair[0]], draws[:, pair[1]]),
          "n_draws": n_truth,
          "units": 1,
        }
      )
  drawn = rows[(rows - first) % stride == 0]
  at = torch.as_tensor(drawn)
  levels = _uniforms(seed, 1, (n_draws, d))
  choices = _uniforms(seed, 2, (n_draws,))
  orders = _uniforms(seed, 3, (n_draws,))
  for name, members, along in _drawn(mixtures, ordered, orders):
    draws = _point_draws(members, levels, choices, x[at], at, len(drawn), along)
    for t, day in zip(drawn, draws, strict=True):
      records.append(
        {
          "estimator": name,
          "pair": label,
          "day": int(t) - first,
          "tau": kendall_tau(day[:, pair[0]], day[:, pair[1]]),
          "n_draws": n_draws,
          "units": 1,
        }
      )
  records.extend(_constant_rows(constants, pair, label, n_truth, seed))
  return TauPanel(_rows("b", records), pair, _pair_sd(truth_taus, d, None))


def _months(issue: np.ndarray) -> np.ndarray:
  """The calendar month of each issue, 1 to 12."""
  months = np.asarray(issue).astype("datetime64[M]").astype(np.int64)
  return months % 12 + 1


def a1_day_taus(
  draws: Mapping[str, np.ndarray],
  issue: np.ndarray,
  columns: tuple[int, int],
) -> pd.DataFrame:
  """One station's tau within each day, per arm.

  Parameters
  ----------
  draws : mapping of str to numpy.ndarray, shape (n_issues, m, v)
      Each arm's draws, ``m`` per issue, on any monotone scale.
  issue : numpy.ndarray of datetime64, shape (n_issues,)
      Each issue's time.
  columns : tuple of int
      The two variables' columns.

  Returns
  -------
  pandas.DataFrame
      ``arm``, ``issue``, ``month``, ``tau`` and ``n_draws``, one row per
      arm and issue; each tau reads that issue's draws alone.
  """
  months = _months(issue)
  records: list[dict[str, object]] = []
  for arm, values in draws.items():
    for i in range(values.shape[0]):
      records.append(
        {
          "arm": arm,
          "issue": issue[i],
          "month": int(months[i]),
          "tau": kendall_tau(
            values[i, :, columns[0]], values[i, :, columns[1]]
          ),
          "n_draws": int(values.shape[1]),
        }
      )
  return pd.DataFrame(records)


def a1_pit_taus(
  pits: np.ndarray,
  issue: np.ndarray,
  test: np.ndarray,
  columns: tuple[int, int],
) -> pd.DataFrame:
  """One station's tau of its observed fitted PITs within each test month.

  Parameters
  ----------
  pits : numpy.ndarray, shape (n_rows, 3)
      The margins' PITs of the observations, NaN where none.
  issue : numpy.ndarray of datetime64, shape (n_rows,)
      Each row's issue time.
  test : numpy.ndarray of bool, shape (n_rows,)
      The test rows.
  columns : tuple of int
      The two variables' columns.

  Returns
  -------
  pandas.DataFrame
      ``month``, ``tau`` and ``days``, the test days of the month with both
      PITs; a month with fewer than two such days has no row.
  """
  months = _months(issue)
  a, b = pits[:, columns[0]], pits[:, columns[1]]
  seen = np.asarray(test, dtype=bool) & np.isfinite(a) & np.isfinite(b)
  records: list[dict[str, object]] = []
  for month in np.unique(months[seen]):
    rows = seen & (months == month)
    if rows.sum() < 2:
      continue
    records.append(
      {
        "month": int(month),
        "tau": kendall_tau(a[rows], b[rows]),
        "days": int(rows.sum()),
      }
    )
  return pd.DataFrame(records, columns=["month", "tau", "days"])


def check_a1_summary(
  summary: Path | None,
  context_length: int,
  constant_arms: Sequence[str] = CONSTANT_ARMS,
  tables: Sequence[str] = A1_SUMMARY_TABLES,
) -> None:
  """Refuse to read A1 at a context length its final summary does not allow.

  A context length of :data:`A1_READ_BEFORE_RULES` may be read at any time.
  Any other is read only once the final A1 summary exists: the ``tables``
  it holds must, together, cover every length of
  :data:`A1_CONTEXT_LENGTHS` and, at each, every arm of ``constant_arms``.
  ``npcc-summary a1`` writes the constant copulas' station means into the
  second of :data:`A1_SUMMARY_TABLES`, beside ``table_a1a``; the corrected
  run's ``collect`` writes every arm into
  :data:`A1_CORRECTED_SUMMARY_TABLES`.

  Parameters
  ----------
  summary : pathlib.Path, or None
      The final A1 summary's folder, the output of ``npcc-summary a1``.
  context_length : int
      The context length to read.
  constant_arms : sequence of str, default=CONSTANT_ARMS
      The constant copulas' arm names in those tables.
  tables : sequence of str, default=A1_SUMMARY_TABLES
      The summary's tables that name an arm per context length.

  Raises
  ------
  ValueError
      If the summary is missing or does not cover both context lengths and
      the constant copulas.
  """
  if context_length in A1_READ_BEFORE_RULES:
    return
  if summary is None:
    raise ValueError(
      f"panel (c) at L = {context_length} must wait for the final A1 "
      "summary, which covers both context lengths and the constant copulas; "
      "got no summary. Pass its folder with --summary."
    )
  covered: set[tuple[int, str]] = set()
  read_any = False
  for name in tables:
    for suffix in (".csv", ".parquet"):
      path = summary / f"{name}{suffix}"
      if path.exists():
        table = _read_columns(path, ["context_length", "arm"])
        read_any = True
        covered |= {
          (int(length), str(arm))
          for length, arm in zip(
            table["context_length"], table["arm"], strict=True
          )
        }
        break
  if not read_any:
    raise ValueError(
      f"the A1 summary {summary} must hold one of {list(tables)} "
      "as csv or parquet; it holds none"
    )
  missing = [
    (length, arm)
    for length in A1_CONTEXT_LENGTHS
    for arm in constant_arms
    if (length, arm) not in covered
  ]
  if missing:
    raise ValueError(
      f"panel (c) at L = {context_length} must wait until the A1 summary "
      f"covers both context lengths and the constant copulas; {summary} "
      f"lacks (L, arm) = {missing}"
    )


def _read_columns(path: Path, columns: list[str]) -> pd.DataFrame:
  """Some columns of a CSV or parquet table."""
  if path.suffix == ".parquet":
    return pd.read_parquet(path, columns=columns)
  return pd.read_csv(path, usecols=columns)


def _a1_columns(names: Sequence[str]) -> tuple[int, int]:
  """The columns of temperature and relative humidity among ``names``."""
  listed = [str(n) for n in names]
  return listed.index(TEMPERATURE), listed.index(RELATIVE_HUMIDITY)


def panel_a1(
  cell_dirs: Sequence[Path],
  *,
  context_length: int,
  summary: Path | None = None,
  constants_for: A1ConstantSource | None = None,
  constant_arms: Sequence[str] = CONSTANT_ARMS,
  n_constant: int = 20000,
  seed: int = 0,
) -> TauPanel:
  """Panel (c): temperature and relative humidity by month, from A1's draws.

  Each stored arm's tau is computed within a station and day
  (:func:`a1_day_taus`), averaged over the days of each month within the
  station, then over the stations. In place of a truth, the observed fitted
  PITs' tau within each station and month (:func:`a1_pit_taus`), averaged
  over the stations, as ``pits``. Each constant copula's tau is the mean
  over the stations of its tau from ``n_constant`` draws.

  Nothing is read before :func:`check_a1_summary` allows the context
  length.

  Parameters
  ----------
  cell_dirs : sequence of pathlib.Path
      The application's finished cells at ``context_length``, one per
      station, each holding ``draws.npz`` and ``predictions.npz``.
  context_length : int
      Their ``L``.
  summary : pathlib.Path, or None, optional
      The final A1 summary's folder; see :func:`check_a1_summary`.
  constants_for : A1ConstantSource, or None, optional
      Each cell's constant copulas; ``None`` leaves them out.
  constant_arms : sequence of str, default=CONSTANT_ARMS
      The constant copulas' names in the summary.
  n_constant : int, default=20000
      Draws of each constant copula, per station.
  seed : int, default=0
      Seeds the constant copulas' uniforms.

  Returns
  -------
  TauPanel
      Panel ``c``; ``units`` counts the stations each tau averages over.

  Raises
  ------
  ValueError
      If the summary does not allow the context length, there is no cell,
      or a cell's folder name is not at ``context_length``.
  """
  check_a1_summary(summary, context_length, constant_arms)
  _a1_cells(cell_dirs, context_length)
  station_draws: list[pd.DataFrame] = []
  station_pits: list[pd.DataFrame] = []
  constant_taus: dict[str, list[float]] = {}
  pair = _a1_columns(MODELED)
  for cell_dir in cell_dirs:
    with np.load(cell_dir / "draws.npz", allow_pickle=False) as stored:
      check_dates(stored["issue"], "the tau figure")
      columns = _a1_columns(stored["variables"])
      arms = {A1_ARMS[a]: stored[a] for a in A1_ARMS if a in stored.files}
      days = a1_day_taus(arms, stored["issue"], columns)
    monthly = days.groupby(["arm", "month"], as_index=False).agg(
      tau=("tau", "mean"), n_draws=("n_draws", "first")
    )
    station_draws.append(monthly.assign(station=cell_dir.name))
    with np.load(cell_dir / "predictions.npz", allow_pickle=False) as stored:
      pits = a1_pit_taus(stored["pits"], stored["issue"], stored["test"], pair)
    station_pits.append(pits.assign(station=cell_dir.name))
    if constants_for is not None:
      taus = _constant_taus(constants_for(cell_dir), pair, n_constant, seed)
      for name, tau in taus.items():
        constant_taus.setdefault(name, []).append(tau)
  records = _a1_records(station_draws, station_pits, constant_taus, n_constant)
  return TauPanel(_rows("c", records), pair, pd.DataFrame())


def _a1_cells(cell_dirs: Sequence[Path], context_length: int) -> None:
  """Refuse an empty list of cells, or one not at ``context_length``."""
  if not cell_dirs:
    raise ValueError("panel (c) must be given at least one cell; got none")
  suffix = f"_L{context_length}"
  wrong = [p.name for p in cell_dirs if not p.name.endswith(suffix)]
  if wrong:
    raise ValueError(
      f"panel (c) at L = {context_length} must read cells named *{suffix}; "
      f"got {wrong}"
    )


def _a1_records(
  station_draws: list[pd.DataFrame],
  station_pits: list[pd.DataFrame],
  constant_taus: dict[str, list[float]],
  n_constant: int,
) -> list[dict[str, object]]:
  """Panel (c)'s rows: each station's monthly taus averaged over stations.

  ``station_draws`` holds each station's ``arm``, ``month``, ``tau`` and
  ``n_draws``, and ``station_pits`` its observed ``month`` and ``tau``, both
  with a ``station`` column; ``constant_taus`` each constant copula's tau
  per station, from ``n_constant`` draws each.
  """
  label = f"{TEMPERATURE}-{RELATIVE_HUMIDITY}"
  records: list[dict[str, object]] = []
  by_arm = pd.concat(station_draws, ignore_index=True)
  for key, group in by_arm.groupby(["arm", "month"]):
    arm, month = cast("tuple[str, int]", key)
    records.append(
      {
        "estimator": arm,
        "pair": label,
        "month": int(month),
        "tau": float(group["tau"].mean()),
        "n_draws": int(group["n_draws"].iloc[0]),
        "units": int(group["station"].nunique()),
      }
    )
  by_pits = pd.concat(station_pits, ignore_index=True)
  for month, group in by_pits.groupby("month"):
    records.append(
      {
        "estimator": "pits",
        "pair": label,
        "month": int(cast("int", month)),
        "tau": float(group["tau"].mean()),
        "units": int(group["station"].nunique()),
      }
    )
  for name, taus in constant_taus.items():
    records.append(
      {
        "estimator": name,
        "pair": label,
        "tau": float(np.mean(taus)),
        "n_draws": n_constant,
        "units": len(taus),
      }
    )
  return records


def _scored_issues(cell_dir: Path, n_days: int) -> np.ndarray:
  """The issues of a corrected A1 cell's stored draws, in their order.

  ``draws.npz`` holds each arm's draws on the scored days without their
  issues; ``draw_scores`` lists those days, in the draws' order, once per
  arm and margins.
  """
  for suffix in (".csv", ".parquet"):
    path = cell_dir / f"draw_scores{suffix}"
    if path.exists():
      frame = _read_columns(path, ["issue", "arm", "margins"])
      break
  else:
    raise ValueError(
      f"the A1 cell {cell_dir.name} must hold draw_scores as csv or "
      "parquet; it holds none"
    )
  first = frame["arm"].iloc[0]
  rows = frame[(frame["arm"] == first) & (frame["margins"] == "own")]
  issue = np.asarray(rows["issue"].to_numpy(), dtype="datetime64[D]")
  if len(issue) != n_days:
    raise ValueError(
      f"the draw scores of {cell_dir.name} must list one issue per day of "
      f"its stored draws, {n_days}; got {len(issue)}"
    )
  return issue


def panel_a1_corrected(
  cell_dirs: Sequence[Path],
  *,
  context_length: int,
  summary: Path | None = None,
  arms: Sequence[str] = A1_CORRECTED_ARMS,
  constant_arms: Sequence[str] = CONSTANT_ARMS,
) -> TauPanel:
  """Panel (c) on corrected PITs: the corrected A1 run's draws, by month.

  As :func:`panel_a1`, each arm's tau is computed within a station and day
  (:func:`a1_day_taus`), averaged over the days of each month within the
  station, then over the stations. The constant copulas are drawn by the
  run too: their tau, the same on every day, is averaged over every scored
  day within the station, then over the stations, and written once. In
  place of a truth, the tau of the observations' corrected PITs
  (``v_test``) within each station and test month, averaged over the
  stations, as ``pits``: the PITs the copula step is fitted to.

  Nothing is read before :func:`check_a1_summary` allows the context
  length, on the run's ``collect`` output
  (:data:`A1_CORRECTED_SUMMARY_TABLES`).

  Parameters
  ----------
  cell_dirs : sequence of pathlib.Path
      The corrected run's finished cells at ``context_length``, one per
      station, each holding ``draws.npz`` (with ``v_test``,
      ``test_issue`` and ``pit_variables``) and ``draw_scores``.
  context_length : int
      Their ``L``.
  summary : pathlib.Path, or None, optional
      The run's ``collect`` folder; see :func:`check_a1_summary`.
  arms : sequence of str, default=A1_CORRECTED_ARMS
      The arms drawn by day, by their stored names.
  constant_arms : sequence of str, default=CONSTANT_ARMS
      The constant copulas' stored names.

  Returns
  -------
  TauPanel
      Panel ``c``; ``units`` counts the stations each tau averages over.

  Raises
  ------
  ValueError
      If the summary does not allow the context length, there is no cell,
      a cell's folder name is not at ``context_length``, a cell lacks an
      arm, or its draw scores do not list its draws' days.
  """
  for cell_dir in cell_dirs:
    with np.load(cell_dir / "draws.npz", allow_pickle=False) as stored:
      check_dates(stored["test_issue"], "the tau figure")
  check_a1_summary(
    summary, context_length, constant_arms, A1_CORRECTED_SUMMARY_TABLES
  )
  _a1_cells(cell_dirs, context_length)
  station_draws: list[pd.DataFrame] = []
  station_pits: list[pd.DataFrame] = []
  constant_taus: dict[str, list[float]] = {}
  n_draws = 0
  pair = _a1_columns(MODELED)
  for cell_dir in cell_dirs:
    with np.load(cell_dir / "draws.npz", allow_pickle=False) as stored:
      missing = [a for a in (*arms, *constant_arms) if a not in stored.files]
      if missing:
        raise ValueError(
          f"the A1 cell {cell_dir.name} must store draws of {missing}; it "
          f"stores {stored.files}"
        )
      columns = _a1_columns(stored["pit_variables"])
      drawn = {a: stored[a] for a in (*arms, *constant_arms)}
      v_test, test_issue = stored["v_test"], stored["test_issue"]
    n_days, n_draws = drawn[arms[0]].shape[:2]
    issue = _scored_issues(cell_dir, n_days)
    days = a1_day_taus(drawn, issue, columns)
    by_day = days[days["arm"].isin(arms)]
    monthly = by_day.groupby(["arm", "month"], as_index=False).agg(
      tau=("tau", "mean"), n_draws=("n_draws", "first")
    )
    station_draws.append(monthly.assign(station=cell_dir.name))
    for name in constant_arms:
      tau = float(days.loc[days["arm"] == name, "tau"].mean())
      constant_taus.setdefault(name, []).append(tau)
    test = np.ones(len(test_issue), dtype=bool)
    pits = a1_pit_taus(v_test, test_issue, test, columns)
    station_pits.append(pits.assign(station=cell_dir.name))
  records = _a1_records(station_draws, station_pits, constant_taus, n_draws)
  return TauPanel(_rows("c", records), pair, pd.DataFrame())


def refit_gaps(
  result: CorrectedCell, stored: pd.DataFrame, tolerance: float = 1e-3
) -> pd.DataFrame:
  """How far a refitted corrected cell is from its stored log ratios, per arm.

  Each arm's members' joint log ratios at the fitted PITs and copula log
  ratios at the true ones are compared with the stored ``pointwise`` table
  of the cell. An arm reproduces the stored one when the largest gap at a
  point, the largest gap in a member's mean over the test days and the gap
  in the mixture's mean are each at most ``tolerance``.

  Parameters
  ----------
  result : CorrectedCell
      The refit (:func:`~npcc.experiments.study.corrected.refit_cell`).
  stored : pandas.DataFrame
      The cell's stored ``pointwise`` table.
  tolerance : float, default=1e-3
      The largest gap allowed.

  Returns
  -------
  pandas.DataFrame
      One row per arm: ``decomposition``, ``copula_backend``,
      ``members``, ``pointwise_gap``, ``member_mean_gap``,
      ``mixture_mean_gap`` and ``passed``.
  """
  records: list[dict[str, object]] = []
  for decomposition, backend, joint, copula in result.arms():
    mine = stored[
      (stored["decomposition"] == decomposition)
      & (stored["copula_backend"] == backend)
    ]
    gaps = {"pointwise_gap": np.inf, "member_mean_gap": np.inf}
    gaps["mixture_mean_gap"] = np.inf
    if not mine.empty:
      wide = mine.pivot(index="member", columns="test_index")
      ref = wide["log_ratio"].sort_index().to_numpy()
      if ref.shape == joint.shape:
        point = np.abs(joint - ref).max()
        if copula is not None:
          ref_copula = wide["copula_log_ratio"].sort_index().to_numpy()
          point = max(point, np.abs(copula - ref_copula).max())
        gaps = {
          "pointwise_gap": float(point),
          "member_mean_gap": float(
            np.abs(joint.mean(axis=1) - ref.mean(axis=1)).max()
          ),
          "mixture_mean_gap": float(
            abs(log_mean_exp(joint).mean() - log_mean_exp(ref).mean())
          ),
        }
    records.append(
      {
        "decomposition": decomposition,
        "copula_backend": backend,
        "members": int(joint.shape[0]),
        **gaps,
        "passed": all(g <= tolerance for g in gaps.values()),
      }
    )
  return pd.DataFrame(records)


# -- command line -------------------------------------------------------------


def _factory(args: argparse.Namespace) -> ConstantFactory:
  """The constant copulas' factory of an S1 or S3 cell, unless left out."""
  if args.no_constants:
    logger.warning("--no-constants: the constant copulas are left out")
    return lambda u, structures: {}
  from npcc.experiments.constant import constant_samplers

  return constant_samplers


def _a1_source(args: argparse.Namespace) -> A1ConstantSource | None:
  """The constant copulas of each A1 cell, unless left out."""
  if args.no_constants:
    logger.warning("--no-constants: the constant copulas are left out")
    return None
  from npcc.experiments.application.constant import constant_samplers_at

  config = args.a1_config
  return lambda cell_dir: constant_samplers_at(cell_dir, config)


def _fresh(out: Path) -> None:
  if out.exists() and any(out.iterdir()):
    raise ValueError(f"--out must be a new or empty folder; {out} holds files")
  out.mkdir(parents=True, exist_ok=True)


def _write(out: Path, panel: TauPanel, meta: dict[str, object]) -> None:
  name = str(panel.frame["panel"].iloc[0])
  panel.frame.to_csv(out / f"panel_{name}.csv", index=False)
  if not panel.pair_sd.empty:
    panel.pair_sd.to_csv(out / f"panel_{name}_pairs.csv", index=False)
  record = {**meta, "pair": list(panel.pair), **code_provenance()}
  (out / f"panel_{name}.json").write_text(json.dumps(record, indent=2))


#: The stored steps a rebuild repeats, and those of a margins' refit.
_REBUILD_STEPS = ("structure", "copula_fit", "copula_eval", "copula_eval_true")
_MARGIN_STEPS = ("data", "margin_fit", "copula_data", "margin_eval")


def _plan(
  args: argparse.Namespace, cell_dir: Path, labels: Sequence[str]
) -> list[str]:
  """What a run would do, and its cost from the stored cell's timing.

  The rebuild repeats the stored arms' fits and evaluations, and the
  margins' fits where none are stored. A draw costs about what a member's
  evaluation at one test point costs, so the draws are projected from the
  stored evaluation at the true transforms, which reads every test point
  as the figure's draws read theirs.
  """
  from npcc.experiments._study import read_table

  timing = read_table(cell_dir / "timing", args.fmt)
  n_test = len(read_table(cell_dir / "points", args.fmt))
  stored = (cell_dir / "copula_data.npz").exists()
  mine = timing["decomposition"].isin(labels)
  steps = timing["step"].isin(_REBUILD_STEPS)
  rebuild = float(timing.loc[mine & steps, "seconds"].sum())
  margins = 0.0
  if not stored:
    margins = float(
      timing.loc[timing["step"].isin(_MARGIN_STEPS), "seconds"].sum()
    )
  points = len(S_GRID) if args.study == "s1" else -(-365 // args.stride)
  draws = 0.0
  for label in labels:
    evals = timing[mine & (timing["decomposition"] == label)]
    evals = evals[evals["step"] == "copula_eval_true"]["seconds"]
    if len(evals):
      draws += float(evals.mean()) / n_test * points * args.n_draws
  devices = sorted(set(timing["device_name"].dropna().astype(str)))
  return [
    f"  margins: {'stored' if stored else 'fitted again (checked)'}",
    f"  stored on: {devices}",
    f"  rebuild: {(margins + rebuild) / 60:.1f} min as stored",
    f"  draws: about {draws / 60:.1f} min ({points} points x "
    f"{args.n_draws} draws per mixture)",
  ]


def _rebuild(args: argparse.Namespace) -> RebuiltCell | None:
  """Rebuild the chain and vine of ``--cell``, or plan it under --dry-run."""
  from npcc.experiments.study import load_study
  from npcc.experiments.study.runner import (
    ArmSpec,
    check_backends,
    check_rebuildable,
    rebuild_arms,
  )

  config = load_study(args.config)
  specs = [ArmSpec.from_label(args.chain), ArmSpec.from_label(args.vine)]
  cell = check_rebuildable(
    config,
    args.input,
    args.cell,
    specs,
    base_seed=args.base_seed,
    fmt=args.fmt,
  )
  # Before any fit: a missing forecaster package fails here, on the CPU.
  backends = check_backends(config, cell)
  if args.dry_run:
    labels = [spec.label for spec in specs]
    print(f"study {config.name}, cell {args.cell}: rebuild {labels}")
    print(f"  backends created on the CPU: {backends}")
    for line in _plan(args, args.input / "cells" / args.cell, labels):
      print(line)
    return None
  return rebuild_arms(
    config,
    args.input,
    args.cell,
    specs,
    base_seed=args.base_seed,
    device=args.device,
    fmt=args.fmt,
  )


def _structures(rebuilt: RebuiltCell, label: str) -> list[RVineStructure]:
  members = rebuilt.arms[label][0].members
  return [m.structure for m in members if isinstance(m, RosenblattVinecop)]


def _run_series(args: argparse.Namespace, out: Path) -> int:
  rebuilt = _rebuild(args)
  if rebuilt is None:
    return 0
  checks = rebuilt.checks()
  (out / "checks.json").write_text(json.dumps(checks, indent=2, default=str))
  if not rebuilt.passed:
    logger.error(
      "the rebuild fails the refit rule; see %s", out / "checks.json"
    )
    return 3
  gaps = {
    label: float(cast("float", arms[0].rebuild["rebuild_max_abs_diff"]))
    for label, arms in rebuilt.arms.items()
    if arms[0].rebuild is not None
  }
  if args.max_gap is not None and not all(
    gap <= args.max_gap for gap in gaps.values()
  ):
    logger.error(
      "the rebuild must reproduce every point within %g; got %s",
      args.max_gap,
      gaps,
    )
    return 3
  fitted = rebuilt.fitted
  vines = rebuilt.arms[args.vine][0].members
  mixtures: dict[str, Sequence[InverseRosenblatt]] = {
    "chain": rebuilt.arms[args.chain][0].members
  }
  ordered: dict[str, Sequence[OrderedInverseRosenblatt]] = {}
  if args.vine_output == "orders":
    ordered["vine-orders"] = [
      cast("OrderedInverseRosenblatt", m) for m in vines
    ]
  else:
    mixtures["vine"] = vines
  start = time.perf_counter()
  factory = _factory(args)
  meta: dict[str, object] = {
    "cell": fitted.cell.key,
    "chain": args.chain,
    "vine": args.vine,
    "margins": rebuilt.margins,
    "device": str(fitted.device),
    "seed": args.seed,
    "n_draws": args.n_draws,
    "n_truth": args.n_truth,
    "constants": not args.no_constants,
    "vine_output": args.vine_output,
    "rebuild_max_abs_diff": gaps,
  }
  if args.study == "s1":
    u_train = fitted.u.detach().cpu().numpy()
    constants = factory(u_train, _structures(rebuilt, args.vine))
    panel = panel_s1(
      cast("TruthSampler", fitted.truth),
      mixtures,
      constants,
      n_draws=args.n_draws,
      n_truth=args.n_truth,
      seed=args.seed,
      ordered=ordered,
    )
  else:
    from npcc.experiments.dgps import SeasonalRegimeSeries

    truth = cast("SeasonalRegimeSeries", fitted.truth)
    rows = fitted.test_rows
    if rows is None:
      raise ValueError(f"cell {fitted.cell.key} must be a forecasting cell")
    generator = torch.Generator().manual_seed(fitted.seeds["series"])
    y, known = truth.simulate(int(fitted.y.shape[0]), generator)
    if not torch.equal(y, fitted.y):
      raise ValueError(
        f"cell {fitted.cell.key} must simulate its series again; it differs"
      )
    first = int(rows[0])
    u = fitted.u[:first].detach().cpu().numpy()
    u_train = u[np.isfinite(u).all(axis=1)]
    constants = factory(u_train, _structures(rebuilt, args.vine))
    panel = panel_s3(
      truth.one_step_law(y, known),
      mixtures,
      constants,
      x=fitted.x,
      test_rows=rows.numpy(),
      stride=args.stride,
      n_draws=args.n_draws,
      n_truth=args.n_truth,
      seed=args.seed,
      ordered=ordered,
    )
    meta["stride"] = args.stride
  meta["draw_seconds"] = time.perf_counter() - start
  _write(out, panel, meta)
  return 0


def _run_corrected(args: argparse.Namespace, out: Path) -> int:
  """Panel (b) on corrected PITs: refit the cell, check it, then draw."""
  from npcc.experiments.constant import SAMPLER_NAMES, ConstantSampler
  from npcc.experiments.corrected import (
    CHAIN,
    CorrectedSettings,
    tabular_controls,
    vine_label,
  )
  from npcc.experiments.dgps import OneStepLaw
  from npcc.experiments.study import load_study
  from npcc.experiments.study.corrected import refit_cell
  from npcc.experiments.study.runner import resolve_cells

  config = load_study(args.config)
  matches = [
    c for c in resolve_cells(config, args.base_seed) if c.key == args.cell
  ]
  if not matches:
    raise ValueError(
      f"--cell must name a cell of {args.config}; got {args.cell}"
    )
  cell = matches[0]
  stored_dir = args.stored / "cells" / args.cell
  run_dir = args.corrected / "cells" / args.cell
  settings_path = args.corrected / "corrected.json"
  inputs = [
    stored_dir / "copula_data.npz",
    run_dir / "pointwise.csv",
    settings_path,
  ]
  missing = [str(p) for p in inputs if not p.exists()]
  if missing:
    raise ValueError(f"the refit's inputs must exist; got none at {missing}")
  run_settings = json.loads(settings_path.read_text())
  if args.dry_run:
    print(f"cell {args.cell}: refit with {run_settings}")
    timing = pd.read_csv(run_dir / "timing.csv")
    devices = sorted(set(timing["device_name"].dropna().astype(str)))
    minutes = timing["seconds"].sum() / 60
    print(f"  stored fit: {minutes:.1f} min on {devices}")
    return 0
  device = torch.device(
    args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  )
  settings = CorrectedSettings(
    controls=tabular_controls(
      args.s1_config, str(run_settings["copula_backend"]), device
    ),
    correction_folds=int(run_settings["correction_folds"]),
    hfunc_folds=int(run_settings["hfunc_folds"]),
    arms=tuple(run_settings["arms"]),
  )
  refit = refit_cell(
    config,
    cell,
    args.base_seed,
    stored_dir,
    settings=settings,
    device=device,
    points_dir=run_dir,
  )
  gaps = refit_gaps(
    refit.result, pd.read_csv(run_dir / "pointwise.csv"), args.tolerance
  )
  gaps.to_csv(out / "checks.csv", index=False)
  if not gaps["passed"].all():
    logger.error("the refit fails the refit rule; see %s", out / "checks.csv")
    return 3
  law = refit.truth.one_step_law(refit.y, refit.known)
  if not isinstance(law, OneStepLaw):
    raise TypeError(f"cell {args.cell} must have a OneStepLaw truth")
  fit = refit.fit
  constants: dict[str, ConstantCopula] = {}
  if not args.no_constants and fit.constant is not None:
    constants = {
      name: ConstantSampler(fit.constant, arm)
      for arm, name in SAMPLER_NAMES.items()
    }
  mixtures: dict[str, Sequence[InverseRosenblatt]] = {
    "chain": fit.members[CHAIN]
  }
  ordered: dict[str, Sequence[OrderedInverseRosenblatt]] = {}
  if args.vine != "none":
    vines = [
      cast("OrderedInverseRosenblatt", m)
      for m in fit.members[vine_label(settings.hfunc_folds)]
    ]
    if args.vine == "orders":
      ordered["vine-orders"] = vines
    else:
      mixtures["vine-onedir"] = vines
  start = time.perf_counter()
  panel = panel_s3(
    law,
    mixtures,
    constants,
    x=torch.as_tensor(fit.data.x, dtype=torch.float64),
    test_rows=refit.stored["test_rows"].astype(np.int64),
    stride=args.stride,
    n_draws=args.n_draws,
    n_truth=args.n_truth,
    seed=args.seed,
    covariate_law=law.copula_given_covariates(),
    ordered=ordered,
  )
  meta: dict[str, object] = {
    "cell": args.cell,
    "pipeline": "corrected",
    "vine": args.vine,
    "settings": run_settings,
    "device": str(device),
    "device_name": refit.timer.device_name,
    "seed": args.seed,
    "stride": args.stride,
    "n_draws": args.n_draws,
    "n_truth": args.n_truth,
    "constants": sorted(constants),
    "refit_seconds": time.perf_counter() - refit.start,
    "draw_seconds": time.perf_counter() - start,
  }
  _write(out, panel, meta)
  return 0


def _run_a1(args: argparse.Namespace, out: Path) -> int:
  suffix = f"_L{args.context_length}"
  # Nothing under a run is listed before the summary allows its L.
  check_a1_summary(args.summary, args.context_length)
  cells = sorted(
    cell
    for run in args.input
    for cell in (run / "cells").glob(f"s*{suffix}")
    if (cell / "DONE").exists()
  )
  source = _a1_source(args)
  if args.dry_run:
    print(f"A1 at L = {args.context_length}: {len(cells)} finished cells")
    return 0
  panel = panel_a1(
    cells,
    context_length=args.context_length,
    summary=args.summary,
    constants_for=source,
    n_constant=args.n_truth,
    seed=args.seed,
  )
  meta: dict[str, object] = {
    "context_length": args.context_length,
    "cells": [str(c) for c in cells],
    "summary": None if args.summary is None else str(args.summary),
    "constants": not args.no_constants,
    "a1_config": None if args.a1_config is None else str(args.a1_config),
  }
  _write(out, panel, meta)
  return 0


def _run_a1_corrected(args: argparse.Namespace, out: Path) -> int:
  if args.no_constants:
    raise ValueError(
      "a1-corrected must keep the constant copulas, which the run drew "
      "beside its other arms; got --no-constants"
    )
  suffix = f"_L{args.context_length}"
  # Nothing under the run is listed before the summary allows its L.
  check_a1_summary(
    args.summary,
    args.context_length,
    tables=A1_CORRECTED_SUMMARY_TABLES,
  )
  cells = sorted(
    cell
    for cell in (args.input / "cells").glob(f"s*{suffix}")
    if (cell / "DONE").exists()
  )
  if args.dry_run:
    print(f"corrected A1 at L = {args.context_length}: {len(cells)} cells")
    return 0
  panel = panel_a1_corrected(
    cells, context_length=args.context_length, summary=args.summary
  )
  meta: dict[str, object] = {
    "pipeline": "corrected",
    "context_length": args.context_length,
    "run": str(args.input),
    "cells": len(cells),
    "summary": None if args.summary is None else str(args.summary),
    "arms": list(A1_CORRECTED_ARMS),
    "constants": list(CONSTANT_ARMS),
  }
  _write(out, panel, meta)
  return 0


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.tau_figure",
    description="Write one panel of the figure of Kendall's tau against Z.",
  )
  sub = parser.add_subparsers(dest="study", required=True)
  for name, draws, help_text in (
    ("s1", 1000, "panel (a): an S1 cell along x = (1/2, s, s, 1/2)"),
    ("s3", 500, "panel (b): an S3 cell on its test days"),
  ):
    p = sub.add_parser(name, help=help_text)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--in", dest="input", type=Path, required=True)
    p.add_argument("--cell", required=True, help="the cell's key")
    p.add_argument("--chain", default="chain", help="the chain arm's label")
    p.add_argument(
      "--vine",
      default="vine-folds10" if name == "s1" else "vine",
      help="the vine arm's label",
    )
    p.add_argument("--n-draws", type=int, default=draws)
    p.add_argument("--stride", type=int, default=7)
    p.add_argument("--fmt", default="parquet", choices=("parquet", "csv"))
    p.add_argument(
      "--vine-output",
      default="onedir",
      choices=("onedir", "orders"),
      help="draw the vine along one direction or every removal order",
    )
    p.add_argument(
      "--max-gap",
      type=float,
      default=None,
      help="the largest change at any point a rebuilt arm may make",
    )
  c = sub.add_parser(
    "s3-corrected",
    help="panel (b) on corrected PITs: a stored S3 cell, its copula refitted",
  )
  c.add_argument("--config", type=Path, required=True)
  c.add_argument(
    "--stored", type=Path, required=True, help="the cells' copula data"
  )
  c.add_argument(
    "--corrected", type=Path, required=True, help="the corrected S3 run"
  )
  c.add_argument("--s1-config", type=Path, required=True)
  c.add_argument("--cell", required=True, help="the cell's key")
  c.add_argument("--n-draws", type=int, default=500)
  c.add_argument("--stride", type=int, default=7)
  c.add_argument("--tolerance", type=float, default=1e-3)
  c.add_argument(
    "--vine",
    default="none",
    choices=("none", "onedir", "orders"),
    help="draw the vine too, along one direction or every removal order",
  )
  a1 = sub.add_parser("a1", help="panel (c): A1's stored draws by month")
  a1.add_argument(
    "--in", dest="input", type=Path, action="append", required=True
  )
  a1.add_argument("--context-length", type=int, required=True)
  a1.add_argument("--summary", type=Path, default=None)
  a1.add_argument(
    "--a1-config",
    type=Path,
    default=None,
    help="the A1 configuration the run used; NPCC_A1_CONFIG by default",
  )
  ac = sub.add_parser(
    "a1-corrected",
    help="panel (c) on corrected PITs: the corrected A1 run's draws",
  )
  ac.add_argument("--in", dest="input", type=Path, required=True)
  ac.add_argument("--context-length", type=int, required=True)
  ac.add_argument(
    "--summary", type=Path, default=None, help="the run's collect folder"
  )
  for p in sub.choices.values():
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-truth", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base-seed", type=int, default=317)
    p.add_argument("--device", default=None)
    p.add_argument(
      "--no-constants",
      action="store_true",
      help="leave the constant copulas out",
    )
    p.add_argument(
      "--dry-run",
      action="store_true",
      help="check the inputs and print the plan; fit and draw nothing",
    )
  return parser


def main(argv: list[str] | None = None) -> int:
  """Write one panel from the command line.

  Parameters
  ----------
  argv : list of str, optional
      The arguments; ``None`` reads them from ``sys.argv``.

  Returns
  -------
  int
      The exit status: 3 when a rebuild fails the refit rule.
  """
  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
  )
  args = _parser().parse_args(argv)
  out: Path = args.out
  if not args.dry_run:
    _fresh(out)
  if args.study == "a1":
    return _run_a1(args, out)
  if args.study == "a1-corrected":
    return _run_a1_corrected(args, out)
  if args.study == "s3-corrected":
    return _run_corrected(args, out)
  return _run_series(args, out)


if __name__ == "__main__":
  raise SystemExit(main())
