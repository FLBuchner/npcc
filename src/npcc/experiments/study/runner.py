"""The study runner: one fit of the margins per cell, every copula on it.

A cell (:class:`~npcc.experiments.study.config.Cell`) is computed in two
passes. :func:`fit_cell` draws the truth, the training sample and the test
points, fits the margins once, computes their out-of-fold probability
integral transforms once
(:meth:`~npcc.core.RosenblattDist.fitted_copula_data`), and fits every
copula estimator -- an *arm* -- on that one tensor: the members of each
decomposition's mixture on each copula backend, the independence copula and,
in an unconditional cell of a study with the TLL reference, a vine of
pyvinecopulib's TLL pair copulas. :func:`score_cell` scores the arms on the
test points, through the margins already fitted, and turns the cell into
rows. Every arm shares the margins, so two arms' joint scores differ in
their copulas alone.

**Truths.** A cell's truth is drawn by ``draw_dgp`` of
:mod:`npcc.experiments.dgps`, a ``ConditionalDGP`` with an exact joint
density, exact marginal distributions and an exact copula density. The
DGP's kind is the configuration's string, passed through.

**Test design.** ``test_points`` pairs ``(x, y)`` are drawn jointly from the
truth by ``sobol_test_points`` of :mod:`npcc.experiments.dgps`, one response
per covariate row, from a seed per DGP, ``d`` and replicate. The joint
Kullback--Leibler divergence is the mean over the points of the true
log-density less the estimate's, and the copula's alone is the same
difference of copula log-densities at the true transforms. Both are also
reported on the nested first ``test_prefixes`` points of the same sequence.

**Mixtures over K.** The members of a mixture are drawn as
:class:`~npcc.core.RosenblattMixture` draws them -- for a chain, ``min(K,
d!)`` distinct orders (:func:`~npcc.core.draw_orders`); for a vine, the
structure Dissmann's algorithm selects followed by distinct weighted random
spanning trees, fewer than ``K`` when ``d`` has fewer vines -- and fitted one
by one, so each is timed. The simplified vine, ``"svine"``, draws the vine's
structures from the vine's seed and differs from it only in what its pairs
beyond the first tree condition on: the covariates alone
(:class:`~pyvinecopulib.core.SimplifiedContext`), not the conditioning
values as well. The recalibrated independence copula, ``"recal"``, is one
member of ``d`` factors, each a chain factor of one copula score on the
covariates alone
(:class:`~npcc.experiments.study._recal.RecalibratedIndependence`). The
chain without covariates, ``"chain-noz"`` (the training ``noz`` of
:data:`TRAININGS`), draws the chain's orders and fits its factors on the
copula scores alone. Every member's log ratio to the truth at every test
point is kept, and the mixture of the first ``k`` members is scored for
every ``k`` up to the number drawn: its log ratio is the log-mean-exp of
theirs, so the whole curve over ``k`` comes from one fit.

**Forecasting.** A forecasting cell's truth is a simulated series
(:class:`SeriesTruth`), its first ``n`` steps the training part and its last
``test_steps`` the test part. The margins and every arm are fitted once on
the whole series, each regression a one-step forecaster of context length
``L``, and every test step is scored prequentially, read off the forecast
issued from the steps before it (:meth:`~npcc.core.RosenblattDist.fitted_logpdf`),
with no refit per origin. Only the training part's rows choose the vine
structures. The truth is the series' exact one-step law, so the joint score
is the mean over test steps of ``log p(y_t | past) - log p_hat(y_t | Z_t)``;
the copula's alone evaluates each member's forecast of step ``t``
(:func:`~npcc.core.forecast_at`) at the true one-step transforms.

**Tables.** :data:`TABLES` are collected over cells; :data:`CELL_TABLES`,
one row per test point, stay in each cell's directory and are read back by
:func:`read_cell_tables`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import SimplifiedContext

from npcc.core import (
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  draw_orders,
  forecast_at,
  mixture_log_density,
  select_structure,
  weighted_random_structure,
)
from npcc.core._crossfit import fold_assignment
from npcc.core._placement import resolve_device
from npcc.experiments._study import (
  Rows,
  RunConfig,
  code_provenance,
  derive_seed,
  guard_manifest,
  read_table,
  release_gpu,
  replace_text,
  sorted_frame,
  summary_stats,
  sweep,
  write_table,
)
from npcc.experiments.dgps import (
  ConditionalDGP,
  SeasonalRegimeSeries,
  draw_dgp,
  draw_series_dgp,
  sobol_test_points,
)
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import (
  DECOMPOSITIONS,
  TLL,
  Cell,
  StudyConfig,
  native_table_config,
)

__all__ = [
  "CELL_TABLES",
  "COPULA_DATA",
  "DGPS",
  "INDEPENDENCE",
  "MARGIN_MATCH_TOLERANCE",
  "MARGIN_REFIT",
  "MARGIN_SOURCES",
  "NO_BACKEND",
  "OUTPUTS",
  "REBUILD_TOLERANCE",
  "RECAL",
  "REFIT_TOLERANCE",
  "SERIES_KINDS",
  "TABLES",
  "TRAININGS",
  "VINES",
  "WITHOUT_COVARIATES",
  "Arm",
  "ArmSpec",
  "DrawDgp",
  "DrawSeries",
  "FittedCell",
  "RebuiltCell",
  "SeriesLaw",
  "SeriesTruth",
  "TestDesign",
  "TestPoints",
  "Truths",
  "add_arms",
  "cell_seeds",
  "check_backends",
  "check_dgps",
  "check_rebuildable",
  "check_trainings",
  "compute_cell",
  "copula_controls",
  "draw_series",
  "draw_truth",
  "fit_cell",
  "margin_match",
  "member_seed",
  "mixture_arms",
  "paired_summary",
  "parse_arm",
  "pending_arms",
  "prefix_summary",
  "read_cell_tables",
  "read_copula_data",
  "rebuild_arms",
  "regression_kwargs",
  "resolve_cells",
  "run_study",
  "score_cell",
  "summarize_study",
  "truth_digest",
]

logger = logging.getLogger(__name__)

#: The tables collected over cells, in order:
#:
#: - ``cells``: one row per cell, its axes, seeds and DGP;
#: - ``pits``: one row per cell and variable, the spread of the training
#:   transforms every copula is fitted on;
#: - ``members``: one row per mixture member, its order or structure;
#: - ``scores``: one row per arm, mixture size, metric and test size, the
#:   mean over the test points and its standard error;
#: - ``timing``: one row per timed step;
#: - ``arms``: one row per arm, its status -- ``done``, or ``pending`` for an
#:   arm a run skipped (``skip`` of :func:`run_study`) -- the margins it was
#:   fitted on, and the code, device and time it was fitted with; see
#:   :func:`add_arms`.
TABLES: tuple[str, ...] = (
  "cells",
  "pits",
  "members",
  "scores",
  "timing",
  "arms",
)

#: The tables kept in each cell's directory, one row per test point:
#:
#: - ``points``: its covariates, the margins' joint log-density, and the
#:   truth's joint and copula log-densities; and per variable ``j``, from 0,
#:   the fitted and true marginal log-densities, ``margin_logpdf_<j>`` and
#:   ``true_margin_logpdf_<j>``, and the fitted margin's transform ``u_<j>``;
#: - ``pointwise``: one row per arm, member and point, the member's joint
#:   log ratio to the truth, ``log f_hat - log f``, and its copula's at the
#:   true transforms, ``log c_hat - log c``.
CELL_TABLES: tuple[str, ...] = ("points", "pointwise")

#: The decomposition and copula backend of the independence copula's arm.
INDEPENDENCE = "independence"
#: The recalibrated independence copula's decomposition.
RECAL = "recal"
NO_BACKEND = "none"

#: The file in each cell's directory holding what an arm is fitted and scored
#: on, so that one can be added to the cell later without refitting its
#: margins; see :func:`read_copula_data`.
COPULA_DATA = "copula_data.npz"

#: The file in a forecasting cell's directory holding the recalibrated PITs
#: of its ``recal`` arm, ``V = F(U | Z)``, at every row of the series; see
#: :func:`read_recal_pits`.
RECAL_PITS = "recal_pits.npz"

#: The table an arm added on refitted margins leaves in its cell's directory:
#: per test point, each margin's stored log density, ``margin_logpdf_<j>``,
#: beside the refit's, ``refit_margin_logpdf_<j>``; see :func:`add_arms`. A
#: cell whose ``points`` hold the margins' joint log density alone,
#: ``margin_logpdf``, has that beside the refit's, ``refit_margin_logpdf``.
MARGIN_REFIT = "margin_refit"

#: The largest change in the summed margin KL a refit of a cell's margins
#: may make for an arm to be added on it.
REFIT_TOLERANCE = 0.005

#: Where an arm's margins come from, in the ``arms`` table: fitted with the
#: cell, read back from :data:`COPULA_DATA`, or fitted again.
MARGIN_SOURCES: tuple[str, ...] = ("fitted", "stored", "refit")

#: The vine trainings an arm may be added with besides the study's own, by
#: name: each the settings of :func:`copula_controls` it overrides. An arm of
#: decomposition ``g`` fitted with training ``t`` is labeled ``g-t`` in every
#: table, beside the arm ``g`` fitted with the study's settings.
#:
#: ``folds10`` and ``folds20`` cross-fit the pair copulas' h-functions -- the
#: pseudo-observations of every tree after the first -- over more folds than
#: the study's ``pit_folds``. Each fold's backend then sees more of the rows
#: and its errors are closer to those of the fit on all of them, which is what
#: the next tree meets at the test points. The margins' transforms, and so the
#: chain, keep the study's folds.
#:
#: ``noz`` overrides no setting: it leaves the cell's covariates out of the
#: copula's regressions, fitted and evaluated without them
#: (:data:`WITHOUT_COVARIATES`). The margins still condition on them, so its
#: transforms are the cell's, and with the members :func:`member_seed` draws
#: for the decomposition, ``chain-noz`` is the cell's chain with the
#: covariates taken out of its factors alone.
TRAININGS: dict[str, dict[str, object]] = {
  "folds10": {"pit_folds": 10},
  "folds20": {"pit_folds": 20},
  "noz": {},
}

#: The trainings of :data:`TRAININGS` whose copula regressions condition on
#: no covariate. An unconditional cell's arms have none to leave out, so
#: there such an arm is the one of the study's own training.
WITHOUT_COVARIATES: tuple[str, ...] = ("noz",)

#: The outputs a vine arm may be read as besides its own density, by name.
#: An arm of decomposition ``g`` and training ``t`` read as output ``o`` is
#: labeled ``g-t-o`` (``g-o`` with the study's training), beside the arm
#: ``g-t`` whose fit it reads. None refits anything of its own:
#:
#: ``onedir`` is each member's one-direction log density
#: (:meth:`~npcc.core.RosenblattVinecop.logpdf_by_direction`): every pair's
#: density taken in the one direction the vine's sampler inverts, rather than
#: averaged over both. It is normalized, being the density of the member's
#: own draws, where the averaged vine is not; the mixture is the mean of the
#: members' densities, as for the arm it is read from. It is written from the
#: evaluation that scores that arm.
#:
#: ``orders`` is each member's equal-weight mixture over the orders its
#: variables can be drawn in
#: (:meth:`~npcc.core.RosenblattVinecop.mix_orders`): the mean of the
#: one-direction densities of all ``2 ** (d - 1)`` orders, read off the same
#: two directions of every pair as ``onedir``. It is normalized too, and
#: reads both regressions of each pair rather than one; it is written from
#: the same evaluation.
#:
#: ``refit`` is the averaged log density of a vine fitted again to add an
#: output to a cell that already holds the arm: fitted copulas are not
#: stored, so the members are rebuilt from :data:`COPULA_DATA`, and their
#: averaged values are written under this label rather than over the
#: stored arm's, so the averaged and one-direction densities always come
#: from one fit. :func:`add_arms` writes it, never a run on its own.
OUTPUTS: dict[str, str] = {
  "onedir": "the one-direction density of the vine's sampler",
  "orders": "the mean of the one-direction densities over every order",
  "refit": "the averaged density of a rebuilt vine",
}

#: The decompositions whose members are vines, which the :data:`OUTPUTS`
#: read.
VINES: tuple[str, ...] = ("vine", "svine")

#: The largest change a rebuilt vine may make in the mean over the test
#: points of its full mixture's log density, at the margins' transforms or
#: at the true ones, and still read as the stored arm's fit; see
#: :func:`add_arms`.
REBUILD_TOLERANCE = 1e-3

#: The largest change a refit of a cell's margins may make in the mean over
#: the test points of each margin's log density, and of their sum, for the
#: copulas rebuilt on it to read as the stored cell's; see
#: :func:`rebuild_arms`.
MARGIN_MATCH_TOLERANCE = 1e-3

#: Clamp of the true transforms the copulas are evaluated at, as
#: :meth:`~npcc.core.RosenblattDist.fitted_copula_data` clamps its own.
_TRIM: float = 1e-10

Member = RosenblattChaincop | RosenblattVinecop

#: ``draw_dgp(kind, d, *, seed, **params)``.
DrawDgp = Callable[..., ConditionalDGP]
#: ``test_points(dgp, *, m, seed) -> (x, y)``, the first points of any
#: size a prefix of the larger.
TestPoints = Callable[..., tuple[torch.Tensor, torch.Tensor]]


class SeriesLaw(Protocol):
  """The exact one-step-ahead laws of a series, one per step.

  Row ``t`` of every argument is evaluated under the law of step ``t`` given
  the steps before it, as :class:`~npcc.experiments.dgps.OneStepLaw` does.
  """

  def logpdf(self, y: torch.Tensor) -> torch.Tensor:
    """The joint log density of each step, ``(T,)``."""
    ...

  def margin_cdf(self, y: torch.Tensor) -> torch.Tensor:
    """The true one-step transforms of each step, ``(T, d)``."""
    ...

  def margin_logpdf(self, y: torch.Tensor) -> torch.Tensor:
    """The marginal log densities of each step, ``(T, d)``."""
    ...

  def copula_logpdf(self, u: torch.Tensor) -> torch.Tensor:
    """The copula log density of each step at ``u``, ``(T,)``."""
    ...


class SeriesTruth(Protocol):
  """A forecasting truth: a simulated series with exact one-step laws.

  :class:`~npcc.experiments.dgps.SeasonalRegimeSeries` is one.
  """

  @property
  def d(self) -> int:
    """The number of variables."""
    ...

  @property
  def p(self) -> int:
    """The number of known covariates per step."""
    ...

  def simulate(
    self, n_days: int, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The series ``y``, ``(T, d)``, and its known covariates, ``(T, p)``."""
    ...

  def one_step_law(self, y: torch.Tensor, x: torch.Tensor) -> SeriesLaw:
    """The law of every step of ``y`` given the steps before it."""
    ...

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of every parameter of the truth."""
    ...


#: ``draw_series(kind, d, *, seed, **params)``.
DrawSeries = Callable[..., SeriesTruth]

#: The series kinds :func:`draw_series` draws: the S3 truth,
#: :class:`~npcc.experiments.dgps.SeasonalRegimeSeries`.
SERIES_KINDS: tuple[str, ...] = ("seasonal",)


def draw_series(
  kind: str,
  d: int,
  *,
  seed: int,
  **params: Any,  # noqa: ANN401 - settings of several types, forwarded to a typed builder
) -> SeriesTruth:
  """Draw one series truth of ``kind`` in dimension ``d`` from ``seed``.

  Parameters
  ----------
  kind : str
      One of :data:`SERIES_KINDS`.
  d : int
      The number of variables.
  seed : int
      The truth's seed.
  **params : object
      Settings of :func:`~npcc.experiments.dgps.draw_series_dgp`.

  Returns
  -------
  SeriesTruth
      The drawn truth.

  Raises
  ------
  ValueError
      If ``kind`` is not a series kind.
  """
  if kind not in SERIES_KINDS:
    raise ValueError(
      f"kind must be one of the series kinds {list(SERIES_KINDS)} in the "
      f"forecasting setting; got {kind!r}"
    )
  return draw_series_dgp(d, seed=seed, **params)


@dataclass(frozen=True)
class Truths:
  """Where a study's truths and test points come from.

  Attributes
  ----------
  draw_dgp : callable
      ``draw_dgp(kind, d, *, seed, **params)``, a ``ConditionalDGP``.
  test_points : callable
      ``test_points(dgp, *, m, seed)``, the test design's ``(x, y)``.
  draw_series : callable, default=draw_series
      ``draw_series(kind, d, *, seed, **params)``, a :class:`SeriesTruth`,
      for the forecasting setting.
  """

  draw_dgp: DrawDgp
  test_points: TestPoints
  draw_series: DrawSeries = draw_series


#: The truths of :mod:`npcc.experiments.dgps`.
DGPS = Truths(draw_dgp=draw_dgp, test_points=sobol_test_points)


def _seed(base_seed: int, config: StudyConfig, *parts: object) -> int:
  return derive_seed(base_seed, config.seed_root, *parts)


def _check_truth(dgp: ConditionalDGP, setting: str, label: str, d: int) -> None:
  """Refuse a truth whose dimension or covariates the setting cannot use."""
  if dgp.d != d:
    raise ValueError(f"dgp {label!r} must have d={d}; it drew d={dgp.d}")
  if setting == "unconditional" and dgp.p != 0:
    raise ValueError(
      f"dgp {label!r} must draw no covariates in the unconditional setting; "
      f"it draws p={dgp.p}. Fix them through its unconditional_params."
    )
  if setting == "iid" and dgp.p == 0:
    raise ValueError(
      f"dgp {label!r} must draw covariates in the i.i.d. setting; it draws none"
    )


def _check_series(series: SeriesTruth, label: str, d: int) -> None:
  """Refuse a series truth of another dimension than its cell's."""
  if series.d != d:
    raise ValueError(f"dgp {label!r} must have d={d}; it drew d={series.d}")


def draw_truth(
  cell: Cell, seed: int, truths: Truths = DGPS
) -> ConditionalDGP | SeriesTruth:
  """Draw a cell's truth: a series in a forecasting cell, else a DGP.

  Parameters
  ----------
  cell : Cell
      The cell.
  seed : int
      Its truth seed, from :func:`cell_seeds`.
  truths : Truths, optional
      The DGP factory and test design.

  Returns
  -------
  ConditionalDGP or SeriesTruth
      The truth.
  """
  params = cell.dgp.params_for(cell.setting)
  if cell.setting == "forecasting":
    return truths.draw_series(cell.dgp.kind, cell.d, seed=seed, **params)
  return truths.draw_dgp(cell.dgp.kind, cell.d, seed=seed, **params)


def truth_digest(truth: ConditionalDGP | SeriesTruth) -> str:
  """A short hash of a drawn truth's record, its ``to_dict()``.

  Parameters
  ----------
  truth : ConditionalDGP or SeriesTruth
      The truth.

  Returns
  -------
  str
      Eight hex digits.
  """
  record = json.dumps(
    truth.to_dict(), sort_keys=True, separators=(",", ":"), default=str
  )
  return hashlib.sha256(record.encode()).hexdigest()[:8]


def resolve_cells(
  config: StudyConfig,
  base_seed: int,
  truths: Truths = DGPS,
  *,
  reps: Collection[int] | None = None,
) -> list[Cell]:
  """Every cell of a study, each named by the truth it draws.

  The configured parameters of a DGP say nothing of the defaults they
  leave out, so a cell keyed by them alone would be read back on a resume
  after a default changed, with results of the old truth. Each cell's truth
  is drawn here, once per DGP, ``d``, replicate and setting, and its
  :func:`truth_digest` enters :attr:`~npcc.experiments.study.config.Cell.key`.

  Parameters
  ----------
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  truths : Truths, optional
      The DGP factory and test design.
  reps : collection of int, or None, default=None
      The replicates to keep; ``None`` keeps them all.

  Returns
  -------
  list of Cell
      :meth:`~npcc.experiments.study.config.StudyConfig.cells`, in order,
      each with its ``truth`` set.
  """
  digests: dict[tuple[str, str, int, int], str] = {}
  cells: list[Cell] = []
  for cell in config.cells(reps):
    seed = cell_seeds(cell, config, base_seed)["truth"]
    which = (cell.setting, cell.dgp.key, cell.d, seed)
    if which not in digests:
      digests[which] = truth_digest(draw_truth(cell, seed, truths))
    cells.append(replace(cell, truth=digests[which]))
  return cells


def check_dgps(config: StudyConfig, truths: Truths = DGPS) -> None:
  """Draw every DGP and a few test points once, before any cell runs.

  A parameter ``draw_dgp`` refuses, or a truth with covariates in the
  unconditional setting, then fails the run at its start rather than in its
  first cell of that DGP.

  Parameters
  ----------
  config : StudyConfig
      The study.
  truths : Truths, optional
      The DGP factory and test design.

  Raises
  ------
  ValueError
      If an unconditional truth has covariates, an i.i.d. one has none, or a
      forecasting one is not a series kind.
  """
  for setting in config.settings:
    for spec in config.dgps:
      for d in config.dims:
        if setting == "forecasting":
          series = truths.draw_series(spec.kind, d, seed=0, **spec.params)
          _check_series(series, spec.label, d)
          y, x = series.simulate(3, torch.Generator().manual_seed(0))
          series.one_step_law(y, x).logpdf(y)
          continue
        dgp = truths.draw_dgp(spec.kind, d, seed=0, **spec.params_for(setting))
        _check_truth(dgp, setting, spec.label, d)
        truths.test_points(dgp, m=2, seed=0)


@dataclass(frozen=True)
class TestDesign:
  """The test points of a cell, with the truth at each.

  Attributes
  ----------
  x : torch.Tensor, shape (n_test, p)
      Each point's covariates; no column unconditionally.
  y : torch.Tensor, shape (n_test, d)
      The points.
  true_logpdf : torch.Tensor, shape (n_test,)
      The truth's joint log-density at each.
  u_true : torch.Tensor, shape (n_test, d)
      Their true transforms, clamped inside ``(0, 1)``.
  true_copula_logpdf : torch.Tensor, shape (n_test,)
      The truth's copula log-density at the true transforms.
  true_margin_logpdf : torch.Tensor, shape (n_test, d)
      The truth's marginal log-densities.
  """

  x: torch.Tensor
  y: torch.Tensor
  true_logpdf: torch.Tensor
  u_true: torch.Tensor
  true_copula_logpdf: torch.Tensor
  true_margin_logpdf: torch.Tensor


@dataclass
class Arm:
  """One copula estimator of a cell, fitted, with its test log-densities.

  Attributes
  ----------
  decomposition : str
      ``"chain"``, ``"vine"`` or ``"independence"``.
  copula_backend : str
      The registered backend of its regressions, ``"tll"`` for the TLL
      vine, or ``"none"`` for the independence copula.
  member_logs : torch.Tensor, shape (k, n_test)
      Each member's copula log-density at the margins' transforms of the
      test points, on the CPU.
  true_pit_logs : torch.Tensor, shape (k, n_test)
      The same at the true transforms.
  members : list of RosenblattChaincop or RosenblattVinecop
      The mixture's members, in draw order; empty for the other arms.
  vine : pyvinecopulib.Vinecop, or None
      The fitted TLL vine, for that arm alone.
  spec : ArmSpec, or None
      What a mixture arm was fitted as; ``None`` for the other arms.
  rebuild : dict of str to object, or None
      For an arm read off a vine rebuilt to add an output, how far the
      rebuild is from the stored arm (:func:`add_arms`); ``None`` otherwise.
  recal_pits : dict of str to numpy.ndarray, or None
      For the ``recal`` arm of a forecasting cell, its recalibrated PITs
      (:func:`recal_pits`); ``None`` otherwise.
  """

  decomposition: str
  copula_backend: str
  member_logs: torch.Tensor
  true_pit_logs: torch.Tensor
  members: list[Member] = field(default_factory=list)
  vine: pv.Vinecop | None = None
  spec: ArmSpec | None = None
  rebuild: dict[str, object] | None = None
  recal_pits: dict[str, np.ndarray] | None = None


@dataclass
class FittedCell:
  """A cell after :func:`fit_cell`: its data, margins and arms.

  Attributes
  ----------
  cell : Cell
      The cell.
  seeds : dict of str to int
      Every seed the cell derived, by role.
  timer : StepTimer
      The timed steps so far.
  device : torch.device
      Where it was computed.
  truth : ConditionalDGP or SeriesTruth
      The drawn truth.
  x, y : torch.Tensor
      The training sample, on the CPU; ``x`` has no column unconditionally.
      In a forecasting cell, the whole series, training and test parts, and
      ``x`` the covariates every regression conditions on.
  test : TestDesign
      The test points; in a forecasting cell, the test steps.
  margins : list
      The margins, fitted once: ``ConditionalMargin`` objects.
  u : torch.Tensor, shape (n, d)
      Their out-of-fold transforms of the training rows, the data every
      copula is fitted on.
  u_test : torch.Tensor, shape (n_test, d)
      Their transforms of the test points.
  margin_logs : torch.Tensor, shape (n_test, d)
      Each margin's log-density at the test points, on the CPU.
  arms : list of Arm
      The copula estimators, in fit order.
  test_rows : torch.Tensor, or None, default=None
      In a forecasting cell, the test steps' rows of the series; ``u`` holds
      every row, and only the rows before the first test step choose the
      vine structures.
  rng_state : dict of str to torch.Tensor, default={}
      The global random state the margins left: ``cpu`` and, on a GPU,
      ``cuda``. Every mixture arm starts from it; see :func:`add_arms`.
  margin_folds : torch.Tensor, shape (n, d), or None, default=None
      The fold each training row's transform was read out of, per variable;
      ``-1`` where it was read in sample or ahead.
  pending : list of ArmSpec, default=[]
      The arms this run skipped, to be added later by :func:`add_arms`.
  """

  cell: Cell
  seeds: dict[str, int]
  timer: StepTimer
  device: torch.device
  truth: ConditionalDGP | SeriesTruth
  x: torch.Tensor
  y: torch.Tensor
  test: TestDesign
  margins: list[Any]
  u: torch.Tensor
  u_test: torch.Tensor
  margin_logs: torch.Tensor
  arms: list[Arm] = field(default_factory=list)
  test_rows: torch.Tensor | None = None
  rng_state: dict[str, torch.Tensor] = field(default_factory=dict)
  margin_folds: torch.Tensor | None = None
  pending: list[ArmSpec] = field(default_factory=list)

  @property
  def u_train(self) -> torch.Tensor:
    """The copula-scale rows the vine structures are chosen on.

    Returns
    -------
    torch.Tensor
        :attr:`u`, or its rows before the first test step in a forecasting
        cell.
    """
    if self.test_rows is None:
      return self.u
    return self.u[: int(self.test_rows[0])]

  @property
  def conditional(self) -> bool:
    """Whether the estimators condition on covariates."""
    return self.truth.p > 0

  def on_device(self, x: torch.Tensor) -> torch.Tensor | None:
    """Covariates as the estimators take them: ``None`` unconditionally.

    Parameters
    ----------
    x : torch.Tensor, shape (m, p)
        Covariate rows.

    Returns
    -------
    torch.Tensor, or None
        ``x`` on the cell's device.
    """
    return x.to(self.device) if self.conditional else None


def cell_seeds(
  cell: Cell, config: StudyConfig, base_seed: int
) -> dict[str, int]:
  """Every seed of a cell, each hashed from the axes it depends on.

  The truth and both samples depend on the study, the DGP, ``d`` and the
  replicate alone, so every ``n``, backend and arm of a replicate faces the
  same truth and test points. Whether two training samples of different
  ``n`` share their first rows is the DGP's samplers' to say.

  Parameters
  ----------
  cell : Cell
      The cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.

  Returns
  -------
  dict of str to int
      ``truth``, ``train``, ``test`` and ``torch``; in a forecasting cell
      ``truth``, ``series`` and ``torch``, since its training and test parts
      are one simulated path, drawn from one seed.
  """
  axes = (cell.dgp.seed_key, cell.d, cell.rep)
  # The truth's digest names the cell, not its randomness: seeds come from
  # the axes alone.
  key = replace(cell, truth=None).key
  if cell.setting == "forecasting":
    return {
      "truth": _seed(base_seed, config, "truth", *axes),
      "series": _seed(base_seed, config, "series", *axes),
      "torch": _seed(base_seed, config, "torch", key),
    }
  return {
    "truth": _seed(base_seed, config, "truth", *axes),
    "train": _seed(base_seed, config, "train", *axes),
    "test": _seed(base_seed, config, "test", *axes),
    "torch": _seed(base_seed, config, "torch", key),
  }


def member_seed(
  cell: Cell, config: StudyConfig, base_seed: int, decomposition: str
) -> int:
  """The seed a cell's members of one decomposition are drawn from.

  It depends on the study, the DGP, ``d``, the replicate and the
  decomposition alone, so every ``n`` and backend of a replicate draws its
  chain's orders alike. The simplified vine takes the vine's seed, so the
  two draw the same structures and differ in their pairs' conditioning
  alone.

  Parameters
  ----------
  cell : Cell
      The cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  decomposition : str
      ``"chain"``, ``"vine"``, ``"svine"`` or ``"recal"``; the last draws
      nothing, so its seed is unused.

  Returns
  -------
  int
      The ``seed`` a :class:`~npcc.core.RosenblattMixture` drawing the same
      members would be given.
  """
  drawn = "vine" if decomposition == "svine" else decomposition
  axes = (cell.dgp.seed_key, cell.d, cell.rep, drawn)
  return _seed(base_seed, config, "members", *axes)


@dataclass(frozen=True)
class ArmSpec:
  """A mixture arm a run fits, skips, or adds to a finished cell.

  Attributes
  ----------
  decomposition : str
      ``"chain"``, ``"vine"``, ``"svine"`` or ``"recal"``; what its
      members are, and what :func:`member_seed` draws them from.
  training : str, or None, default=None
      A key of :data:`TRAININGS`, or ``None`` for the study's own settings.
  output : str, or None, default=None
      A key of :data:`OUTPUTS`, for an arm read off the vine arm of the
      same decomposition and training (:attr:`fitted`); ``None`` for that
      arm's own density.
  """

  decomposition: str
  training: str | None = None
  output: str | None = None

  def __post_init__(self) -> None:
    if self.decomposition not in DECOMPOSITIONS:
      raise ValueError(
        f"an arm's decomposition must be one of {list(DECOMPOSITIONS)}; got "
        f"{self.decomposition!r}"
      )
    if self.training is not None and self.training not in TRAININGS:
      raise ValueError(
        f"an arm's training must be one of {sorted(TRAININGS)}; got "
        f"{self.training!r}. Register it in "
        "npcc.experiments.study.runner.TRAININGS first."
      )
    if self.training is not None and not (
      self.training.isalnum() and self.training.islower()
    ):
      raise ValueError(
        "an arm's training must be a lowercase alphanumeric name, which "
        f"keeps its label readable as decomposition-training; got "
        f"{self.training!r}"
      )
    if self.training == TLL:
      raise ValueError(
        f"an arm's training must not be named {TLL!r}: the summaries name "
        "the TLL reference vine vine-tll"
      )
    if self.training in OUTPUTS:
      raise ValueError(
        f"an arm's training must not be named like an output, one of "
        f"{sorted(OUTPUTS)}; got {self.training!r}"
      )
    if self.decomposition == RECAL and self.training in WITHOUT_COVARIATES:
      raise ValueError(
        f"an arm of decomposition {RECAL!r} must condition on the covariates, "
        f"its factors' only features; got training {self.training!r}. Leave "
        "the covariates out of a chain or a vine instead."
      )
    if self.output is not None and self.output not in OUTPUTS:
      raise ValueError(
        f"an arm's output must be one of {sorted(OUTPUTS)}; got {self.output!r}"
      )
    if self.output is not None and self.decomposition not in VINES:
      raise ValueError(
        f"an arm's output reads a vine, so its decomposition must be one of "
        f"{list(VINES)}; got {self.decomposition!r}"
      )

  @classmethod
  def from_label(cls, label: str) -> ArmSpec:
    """The arm a table's ``decomposition`` label names.

    Parameters
    ----------
    label : str
        ``"vine"``, ``"vine-<training>"`` for a variant, and either followed
        by ``"-<output>"`` for an output of it.

    Returns
    -------
    ArmSpec
        The arm.

    Raises
    ------
    ValueError
        If the label has more parts than a decomposition, a training and an
        output.
    """
    decomposition, *rest = label.split("-")
    output = rest.pop() if rest and rest[-1] in OUTPUTS else None
    if len(rest) > 1:
      raise ValueError(
        "an arm's label must read <decomposition>[-<training>][-<output>]; "
        f"got {label!r}"
      )
    return cls(decomposition, rest[0] if rest else None, output)

  @property
  def label(self) -> str:
    """The arm's name in every table's ``decomposition`` column.

    Returns
    -------
    str
        :attr:`decomposition`, then ``-`` and :attr:`training` for a variant,
        then ``-`` and :attr:`output` for an output.
    """
    parts = (self.decomposition, self.training, self.output)
    return "-".join(part for part in parts if part is not None)

  @property
  def fitted(self) -> ArmSpec:
    """The arm whose members are fitted: this one without its output.

    Returns
    -------
    ArmSpec
        Itself for an arm read as its own density.
    """
    return ArmSpec(self.decomposition, self.training)

  @property
  def settings(self) -> dict[str, object]:
    """The controls this arm's training overrides.

    Returns
    -------
    dict of str to object
        Empty for the study's own training.
    """
    return {} if self.training is None else dict(TRAININGS[self.training])

  @property
  def covariates(self) -> bool:
    """Whether the copula's regressions condition on the cell's covariates.

    Returns
    -------
    bool
        ``False`` for a training of :data:`WITHOUT_COVARIATES`.
    """
    return self.training not in WITHOUT_COVARIATES

  @property
  def key(self) -> str:
    """A hash of what the arm is fitted as: its decomposition and settings.

    It is recorded with every arm in the ``arms`` table and is not part of
    the study's signature, so a variant added beside a study's arms changes
    nothing the study's cells are keyed by.

    Returns
    -------
    str
        Sixteen hex digits.
    """
    payload: dict[str, object] = {
      "decomposition": self.decomposition,
      "training": self.training,
      "settings": self.settings,
    }
    # Only when set, so every arm read as its own density keeps the key it
    # was recorded with.
    if self.output is not None:
      payload["output"] = self.output
    record = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(record.encode()).hexdigest()[:16]


def parse_arm(text: str) -> ArmSpec:
  """Read an arm from the command line, such as ``vine:folds20:onedir``.

  Parameters
  ----------
  text : str
      A decomposition, optionally followed by ``:`` and a training, and
      optionally by ``:`` and an output: ``vine``, ``vine:folds20``,
      ``vine:onedir`` or ``vine:folds20:onedir``.

  Returns
  -------
  ArmSpec
      The arm.

  Raises
  ------
  ValueError
      If it has more parts than that, or names the ``refit`` output, which
      :func:`add_arms` writes on its own.
  """
  decomposition, *rest = text.split(":")
  output = rest.pop() if rest and rest[-1] in OUTPUTS else None
  if len(rest) > 1:
    raise ValueError(
      "an arm must read <decomposition>[:<training>][:<output>], such as "
      f"vine:folds20:onedir; got {text!r}"
    )
  if output == "refit":
    raise ValueError(
      "an arm must not ask for the refit output, which add_arms writes "
      "beside onedir where it rebuilds a vine; ask for "
      f"{decomposition}:{':'.join([*rest, 'onedir'])}"
    )
  return ArmSpec(decomposition, (rest[0] if rest else None) or None, output)


def copula_controls(
  config: StudyConfig, cell: Cell, backend: str, device: torch.device
) -> FitControlsRosenblattVinecop:
  """The controls every member of an arm is fitted with.

  Parameters
  ----------
  config : StudyConfig
      The study.
  cell : Cell
      The cell, whose ``pit_folds`` they carry.
  backend : str
      The copula backend.
  device : torch.device
      The cell's device.

  Returns
  -------
  FitControlsRosenblattVinecop
      Valid for a chain's factors and a vine's pairs alike.
  """
  return FitControlsRosenblattVinecop(
    backend=backend,
    transform=config.copula_transform,
    feature_transform=config.feature_transform,
    eps=config.eps,
    device=device,
    batch_size=config.batch_size,
    backend_kwargs=regression_kwargs(config, cell, backend),
    pit_folds=cell.pit_folds,
    quantile_table_config=native_table_config(cell.native_levels),
  )


def regression_kwargs(
  config: StudyConfig, cell: Cell, backend: str
) -> dict[str, object]:
  """The settings a cell's regressions on ``backend`` are created with.

  The study's ``backend_kwargs`` of that backend and, in a forecasting cell,
  the window: the cell's context length, and as many past-only columns as
  the history adds to the known covariates.

  Parameters
  ----------
  config : StudyConfig
      The study.
  cell : Cell
      The cell.
  backend : str
      A margin or copula backend.

  Returns
  -------
  dict of str to object
      The keyword arguments of the backend's factory.
  """
  kwargs: dict[str, object] = dict(config.backend_kwargs.get(backend, {}))
  spec = config.forecasting
  if cell.setting == "forecasting" and spec is not None:
    kwargs["context_length"] = cell.context_length
    kwargs["history_columns"] = cell.d if spec.history == "pit+original" else 0
  return kwargs


def _test_design(
  truth: ConditionalDGP,
  config: StudyConfig,
  seed: int,
  timer: StepTimer,
  test_points: TestPoints,
) -> TestDesign:
  """Draw the test points and evaluate the truth at them, each timed."""
  with timer.step("test_points"):
    x, y = test_points(truth, m=config.test_points, seed=seed)
  with timer.step("truth_eval"):
    u_true = truth.margin_cdf(y, x).clamp(_TRIM, 1.0 - _TRIM)
    true_logpdf = truth.logpdf(y, x)
    true_copula_logpdf = truth.copula_logpdf(u_true, x)
    true_margin_logpdf = truth.margin_logpdf(y, x)
  return TestDesign(
    x=x,
    y=y,
    true_logpdf=true_logpdf,
    u_true=u_true,
    true_copula_logpdf=true_copula_logpdf,
    true_margin_logpdf=true_margin_logpdf,
  )


@dataclass
class _Margins:
  """A cell's fitted margins and what the arms read off them."""

  margins: list[Any]
  u: torch.Tensor
  u_test: torch.Tensor
  margin_logs: torch.Tensor


def _icl_margins(
  config: StudyConfig,
  cell: Cell,
  timer: StepTimer,
  device: torch.device,
  sample: tuple[torch.Tensor | None, torch.Tensor],
  test: TestDesign,
) -> _Margins:
  """Fit a cell's ICL margins once and transform both samples through them."""
  x_cpu, y_cpu = sample
  y = y_cpu.to(device)
  x = None if x_cpu is None else x_cpu.to(device)
  margins = [
    create_backend(
      cell.backend,
      transform=config.margin_transform,
      quantile_table_config=QuantileTableConfig(),
      eps=config.eps,
      device=device,
      batch_size=config.batch_size,
      backend_kwargs=dict(config.backend_kwargs.get(cell.backend, {})),
      pit_folds=cell.pit_folds,
      noise_feature_seed=(
        config.noise_feature_seed if cell.setting == "unconditional" else None
      ),
    )
    for _ in range(cell.d)
  ]
  for j, margin in enumerate(margins):
    with timer.step("margin_fit", variable=j, regressions=1):
      margin.fit(y[:, j], x=x)
  with timer.step("copula_data"):
    u = RosenblattDist.fitted_copula_data(margins, y, x=x)
  y_test = test.y.to(device)
  x_test = None if x is None else test.x.to(device)
  with timer.step("margin_eval"):
    logs = torch.stack(
      [m.logpdf(y_test[:, j], x=x_test) for j, m in enumerate(margins)],
      dim=1,
    )
    u_test = RosenblattDist.copula_data(margins, y_test, x=x_test)
  return _Margins(margins, u, u_test, logs.detach().cpu())


#: Random structures drawn per member wanted, as
#: :class:`~npcc.core.RosenblattMixture` draws them.
_DRAWS_PER_MEMBER = 20


def _structure_key(structure: RVineStructure) -> frozenset[tuple[object, ...]]:
  """The edges of a structure: each tree's conditioned pairs and sets.

  Two R-vine arrays can describe one vine, so structures are told apart by
  their edges, as :class:`~npcc.core.RosenblattMixture` tells them apart.
  """
  order = [int(v) for v in structure.order]
  edges: set[tuple[object, ...]] = set()
  for tree in range(int(structure.trunc_lvl)):
    for edge in range(len(order) - 1 - tree):
      partner = int(structure.struct_array(tree, edge))
      given = {int(structure.struct_array(t, edge)) for t in range(tree)}
      edges.add((tree, frozenset({order[edge], partner}), frozenset(given)))
  return frozenset(edges)


def _draw_structures(
  u: torch.Tensor,
  k: int,
  seed: int,
  timer: StepTimer,
  copula_backend: str,
  decomposition: str,
) -> list[RVineStructure]:
  """Up to ``k`` distinct structures, drawn as the mixture draws them.

  Dissmann's structure first, then weighted random spanning trees with the
  seeds ``seed + 1``, ``seed + 2``, ..., a structure already held being
  skipped, until ``k`` are held, every vine on ``d`` variables is, or
  ``20 (k - 1)`` draws are spent. A draw that repeats a structure is timed
  under the member it was drawn for. :class:`~npcc.core.RosenblattMixture`
  offers no public draw that leaves the members unfitted, and the runner
  fits and times each member itself; ``tests/experiments/
  test_study_runner.py`` checks that both draw the same structures.
  """
  d = int(u.shape[1])
  with timer.step(
    "structure",
    decomposition=decomposition,
    copula_backend=copula_backend,
    member=0,
  ):
    structures = [select_structure(u)]
  held = {_structure_key(structures[0])}
  n_vines = math.factorial(d) // 2 << ((d - 2) * (d - 3) // 2)
  wanted = min(k, n_vines)
  for draw in range(seed + 1, seed + 1 + _DRAWS_PER_MEMBER * (k - 1)):
    if len(structures) >= wanted:
      break
    with timer.step(
      "structure",
      decomposition=decomposition,
      copula_backend=copula_backend,
      member=len(structures),
    ):
      drawn = weighted_random_structure(u, draw)
    key = _structure_key(drawn)
    if key not in held:
      held.add(key)
      structures.append(drawn)
  return structures


def _fit_members(
  fitted: FittedCell,
  config: StudyConfig,
  spec: ArmSpec,
  backend: str,
  seed: int,
  outputs: Sequence[str] = (),
) -> list[Arm]:
  """Draw, fit and evaluate one arm's members on one backend.

  The arm comes first, then one arm per name of ``outputs``, read off the
  same evaluation (:data:`OUTPUTS`). Without outputs, the members are
  evaluated through ``logpdf``; with them, through
  :meth:`~npcc.core.RosenblattVinecop.logpdf_by_direction`, whose averaged
  values are ``logpdf``'s bit for bit.
  """
  if outputs and spec.decomposition not in VINES:
    raise ValueError(
      f"an arm's outputs read a vine; got {list(outputs)} for {spec.label}"
    )
  cell, timer, device = fitted.cell, fitted.timer, fitted.device
  if not spec.covariates and fitted.test_rows is not None:
    # A forecaster's window columns ride with the covariates: its settings
    # (regression_kwargs) count them, so they cannot be dropped alone.
    raise ValueError(
      f"an arm without covariates must be fitted in an iid or unconditional "
      f"cell; got {spec.label} in the forecasting cell {cell.key}"
    )
  d = cell.d
  decomposition = spec.label
  members: list[Member] = []
  if spec.decomposition == RECAL:
    members.append(RecalibratedIndependence(d, device=device))
    regressions = d
  elif spec.decomposition == "chain":
    with timer.step(
      "structure", decomposition=decomposition, copula_backend=backend
    ):
      orders = draw_orders(d, [seed + j for j in range(config.k_max)])
    members.extend(RosenblattChaincop(o, device=device) for o in orders)
    regressions = d - 1
  else:
    structures = _draw_structures(
      fitted.u_train, config.k_max, seed, timer, backend, decomposition
    )
    context = SimplifiedContext() if spec.decomposition == "svine" else None
    members.extend(
      RosenblattVinecop(None, structure, device=device, context=context)
      for structure in structures
    )
    # Two directions for each of the d (d - 1) / 2 pairs.
    regressions = d * (d - 1)
  controls = replace(
    copula_controls(config, cell, backend, device), **spec.settings
  )

  def covariates(rows: torch.Tensor) -> torch.Tensor | None:
    """What the members condition on: nothing for an arm without them."""
    return fitted.on_device(rows) if spec.covariates else None

  x = covariates(fitted.x)
  for j, member in enumerate(members):
    with timer.step(
      "copula_fit",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
      regressions=regressions,
    ):
      member.fit(fitted.u, controls, x=x)
  x_test = covariates(fitted.test.x)
  u_true = fitted.test.u_true.to(device)
  rows = fitted.test_rows

  def with_outputs(
    vine: RosenblattVinecop,
    averaged: torch.Tensor,
    v_given_u: torch.Tensor,
    sampled: torch.Tensor,
  ) -> list[torch.Tensor]:
    """The averaged log density, then each output's, from one evaluation."""
    named = {
      "onedir": lambda: sampled.sum(dim=0),
      "orders": lambda: vine.mix_orders(v_given_u, sampled),
      "refit": lambda: averaged,
    }
    return [averaged, *(named[name]() for name in outputs)]

  def evaluate(member: Member, u: torch.Tensor) -> list[torch.Tensor]:
    """The member's log density at ``u``, then each output's."""
    if not outputs:
      return [member.logpdf(u, x=x_test)]
    vine = cast("RosenblattVinecop", member)
    averaged, v_given_u, sampled = vine.logpdf_by_direction(u, x=x_test)
    return with_outputs(vine, averaged, v_given_u, sampled)

  def prequential(member: Member, at: torch.Tensor) -> list[torch.Tensor]:
    """The member's forecast log density at fitted rows ``at``, and outputs'.

    Read off the forecasts the fit made: every tree's inputs are the
    pseudo-observations the fit read, whichever direction an edge's
    density takes.
    """
    if not outputs:
      return [member.fitted_logpdf()[at]]
    vine = cast("RosenblattVinecop", member)
    averaged, v_given_u, sampled = vine.fitted_logpdf_by_direction()
    return with_outputs(vine, averaged[at], v_given_u[:, at], sampled[:, at])

  logs: list[list[torch.Tensor]] = []
  at_truth: list[list[torch.Tensor]] = []
  for j, member in enumerate(members):
    with timer.step(
      "copula_eval",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
    ):
      if rows is None:
        values = evaluate(member, fitted.u_test)
      else:
        # The prequential density, read off the forecasts the fit made.
        values = prequential(member, rows.to(device))
      logs.append([v.detach().cpu() for v in values])
    with timer.step(
      "copula_eval_true",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
    ):
      if rows is None:
        values = evaluate(member, u_true)
      else:
        # Each test step's own forecast, at the true transforms.
        with forecast_at(rows):
          values = evaluate(member, u_true)
      at_truth.append([v.detach().cpu() for v in values])
  pits: dict[str, np.ndarray] | None = None
  if spec.decomposition == RECAL and rows is not None:
    # After the arm's own evaluation, which these extra forecasts then
    # cannot reach through any state a backend keeps.
    with timer.step(
      "recal_pits", decomposition=decomposition, copula_backend=backend
    ):
      pits = recal_pits(fitted, cast("RecalibratedIndependence", members[0]))
  specs = [spec, *(replace(spec, output=name) for name in outputs)]
  return [
    Arm(
      read.label,
      backend,
      torch.stack([member[i] for member in logs]),
      torch.stack([member[i] for member in at_truth]),
      members=members,
      spec=read,
      recal_pits=pits if read == spec else None,
    )
    for i, read in enumerate(specs)
  ]


def recal_pits(
  fitted: FittedCell, recal: RecalibratedIndependence
) -> dict[str, np.ndarray]:
  """A forecasting cell's recalibrated PITs, ``V = F(U | Z)``, at every row.

  Read off the ``recal`` arm's ``d`` fitted factors, without fitting them
  again: at the margins' transforms, each factor's prequential
  :meth:`~npcc.core.ConditionalMargin.fitted_cdf`, the value its fit read
  off the forecast issued from the rows before; at the true transforms,
  the factor's CDF under :func:`~npcc.forecast_at`, every row read off its
  own one-step forecast. Both cover the training and the test rows.

  Parameters
  ----------
  fitted : FittedCell
      A forecasting cell, its series and truth drawn.
  recal : RecalibratedIndependence
      Its fitted ``recal`` member.

  Returns
  -------
  dict of str to numpy.ndarray
      ``v_fitted`` and ``v_true``, ``(T, d)``, the recalibrated PITs at the
      margins' and at the true transforms, ``nan`` at a row some factor
      forecasts nothing at (the margins' and the factors' warm-up, and any
      gap); ``u_true``, ``(T, d)``,
      the true transforms, clamped as the arms read them; ``rows``, the
      rows ``v_true`` is read at; and ``test_rows``, the test steps' rows.

  Raises
  ------
  ValueError
      If the cell is not a forecasting cell.
  """
  if fitted.test_rows is None:
    raise ValueError(
      f"recal_pits must be given a forecasting cell; got {fitted.cell.key}"
    )
  truth = cast("SeriesTruth", fitted.truth)
  known = fitted.x[:, : truth.p]
  law = truth.one_step_law(fitted.y, known)
  u_true = law.margin_cdf(fitted.y).clamp(_TRIM, 1.0 - _TRIM)
  device = fitted.device
  with torch.inference_mode():
    v_fitted = torch.stack([f.fitted_cdf() for f in recal.factors_], dim=1)
    rows = torch.nonzero(v_fitted.isfinite().all(dim=1).cpu()).flatten()
    v_true = torch.full_like(u_true, float("nan"))
    x = fitted.on_device(fitted.x[rows])
    with forecast_at(rows):
      v_true[rows] = recal.rosenblatt(u_true[rows].to(device), x=x).cpu()
  return {
    "v_fitted": v_fitted.detach().cpu().numpy(),
    "v_true": v_true.numpy(),
    "u_true": u_true.numpy(),
    "rows": rows.numpy(),
    "test_rows": fitted.test_rows.numpy(),
  }


def _fit_tll(fitted: FittedCell, eps: float) -> Arm:
  """Fit the TLL vine on the cell's copula-scale data, on the CPU.

  Its structure is Dissmann's and every pair copula pyvinecopulib's TLL,
  fitted on the out-of-fold transforms the ICL arms are fitted on, so the
  arm differs from them in the copula alone. Every argument it is fitted on
  or evaluated at is clamped into ``[eps, 1 - eps]``, where the ICL arms'
  pair copulas clamp theirs.
  """
  timer = fitted.timer
  controls = pv.FitControlsVinecop(
    family_set=[pv.BicopFamily.tll], num_threads=1
  )

  def clamped(u: torch.Tensor) -> np.ndarray:
    return u.detach().cpu().clamp(eps, 1.0 - eps).numpy()

  u, u_test = clamped(fitted.u_train), clamped(fitted.u_test)
  u_true = clamped(fitted.test.u_true)
  with timer.step("copula_fit", decomposition="vine", copula_backend=TLL):
    vine = pv.Vinecop.from_data(u, controls=controls)
  with timer.step("copula_eval", decomposition="vine", copula_backend=TLL):
    logs = np.log(np.asarray(vine.pdf(u_test)))
  with timer.step("copula_eval_true", decomposition="vine", copula_backend=TLL):
    at_truth = np.log(np.asarray(vine.pdf(u_true)))
  return Arm(
    "vine",
    TLL,
    torch.from_numpy(logs).reshape(1, -1),
    torch.from_numpy(at_truth).reshape(1, -1),
    vine=vine,
  )


def fit_cell(
  cell: Cell,
  config: StudyConfig,
  *,
  base_seed: int,
  device: str | torch.device | None,
  truths: Truths = DGPS,
  skip: Collection[str] = (),
) -> FittedCell:
  """Draw a cell's data, fit its margins once and every arm on them.

  Each mixture arm -- one decomposition on every copula backend -- starts
  from the global random state the margins left, kept in
  :attr:`FittedCell.rng_state`, and leaves it as it found it. No arm's
  numbers then depend on which others were fitted before it, so an arm
  skipped here and added by :func:`add_arms` is the arm a full run fits.

  Parameters
  ----------
  cell : Cell
      The cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  device : str, torch.device, or None
      The device; ``None`` picks CUDA where there is one.
  truths : Truths, optional
      The DGP factory and test design, :data:`DGPS` by default.
  skip : collection of str, default=()
      Decompositions not to fit; those the cell has are listed in
      :attr:`FittedCell.pending`.

  Returns
  -------
  FittedCell
      The fitted cell; its timer holds every step so far.
  """
  fitted = _fit_margins(cell, config, base_seed, resolve_device(device), truths)
  _fit_arms(fitted, config, base_seed, skip)
  return fitted


def _fit_margins(
  cell: Cell,
  config: StudyConfig,
  base_seed: int,
  dev: torch.device,
  truths: Truths,
) -> FittedCell:
  """Draw a cell's data and fit its margins, from the cell's seeds.

  The cell's random state is the one the margins leave, so an arm fitted
  from it is the arm a full run fits on these margins.
  """
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(dev, cell.axes())
  torch.manual_seed(seeds["torch"])
  if cell.setting == "forecasting":
    fitted = _fit_series(cell, config, seeds, timer, dev, truths)
  else:
    truth, x, y = _iid_sample(cell, seeds, timer, truths)
    test = _test_design(truth, config, seeds["test"], timer, truths.test_points)
    covariates = x if truth.p > 0 else None
    parts = _icl_margins(config, cell, timer, dev, (covariates, y), test)
    fitted = FittedCell(
      cell=cell,
      seeds=seeds,
      timer=timer,
      device=dev,
      truth=truth,
      x=x,
      y=y,
      test=test,
      margins=parts.margins,
      u=parts.u,
      u_test=parts.u_test,
      margin_logs=parts.margin_logs,
      margin_folds=_margin_folds(parts.margins, cell.n),
    )
  fitted.rng_state = _rng_state(dev)
  return fitted


def _iid_sample(
  cell: Cell, seeds: dict[str, int], timer: StepTimer, truths: Truths
) -> tuple[ConditionalDGP, torch.Tensor, torch.Tensor]:
  """Draw a cell's truth and training sample, from CPU generators."""
  with timer.step("data"):
    truth = cast("ConditionalDGP", draw_truth(cell, seeds["truth"], truths))
    _check_truth(truth, cell.setting, cell.dgp.label, cell.d)
    generator = torch.Generator().manual_seed(seeds["train"])
    x = truth.sample_x(cell.n, generator)
    y = truth.sample(x, generator)
  return truth, x, y


def _margin_folds(margins: Sequence[Any], n: int) -> torch.Tensor:
  """The fold each margin read each training row's transform out of.

  The partition is the one the margin's cross-fitting draws, from the rows
  it was fitted on -- its covariates, any auxiliary feature, and its
  response -- and the fold count it holds; ``-1`` where it reads in sample.
  """
  columns: list[torch.Tensor] = []
  for margin in margins:
    rows = getattr(margin, "_fit_rows", None)
    folds = int(getattr(margin, "pit_folds", 1))
    if rows is None or folds == 1:
      columns.append(torch.full((n,), -1, dtype=torch.long))
      continue
    x, y = rows[0], rows[1]
    columns.append(
      fold_assignment(torch.cat([x, y.unsqueeze(1)], dim=1), folds)
    )
  return torch.stack(columns, dim=1)


def _rng_state(device: torch.device) -> dict[str, torch.Tensor]:
  """The global random state now: the CPU's and, on a GPU, the device's."""
  state = {"cpu": torch.get_rng_state()}
  if device.type == "cuda":
    state["cuda"] = torch.cuda.get_rng_state(device)
  return state


@contextmanager
def _post_margin_rng(fitted: FittedCell) -> Iterator[None]:
  """Run a block from the cell's stored random state, then restore the last.

  The CUDA state is restored only on a GPU, and only when one was stored: a
  cell fitted on the CPU and extended on a GPU draws nothing from it that
  the CPU run did.
  """
  cuda = fitted.device.type == "cuda"
  with torch.random.fork_rng(devices=[fitted.device] if cuda else []):
    torch.set_rng_state(fitted.rng_state["cpu"])
    stored = fitted.rng_state.get("cuda")
    if cuda and stored is not None and stored.numel():
      torch.cuda.set_rng_state(stored, fitted.device)
    yield


def _fit_arm(
  fitted: FittedCell,
  config: StudyConfig,
  base_seed: int,
  spec: ArmSpec,
  outputs: Sequence[str] = (),
) -> list[Arm]:
  """Fit one arm on every copula backend, from the stored random state.

  On each backend the arm comes first, then one arm per name of ``outputs``
  read off its evaluation.
  """
  cell = fitted.cell
  seed = member_seed(cell, config, base_seed, spec.decomposition)
  arms: list[Arm] = []
  with _post_margin_rng(fitted):
    for backend in config.copula_backends_for(cell.backend):
      arms.extend(_fit_members(fitted, config, spec, backend, seed, outputs))
      release_gpu()
  return arms


def mixture_arms(config: StudyConfig, cell: Cell) -> list[ArmSpec]:
  """The mixture arms a full run writes in a cell, in the order it fits them.

  Parameters
  ----------
  config : StudyConfig
      The study; its :attr:`~StudyConfig.trainings` name each
      decomposition's training at the cell's ``d``, and its
      :attr:`~StudyConfig.outputs` what else each arm is read as.
  cell : Cell
      The cell, whose dimension and margin backend cap the decompositions.

  Returns
  -------
  list of ArmSpec
      One arm per decomposition fitted at the cell's ``d``, each followed by
      the outputs read off its evaluation (:attr:`ArmSpec.output`).
  """
  arms: list[ArmSpec] = []
  for g in config.decompositions_at(cell.d, cell.backend):
    arm = ArmSpec(g, config.training_at(g, cell.d))
    arms.append(arm)
    arms.extend(replace(arm, output=o) for o in config.outputs.get(g, ()))
  return arms


def check_trainings(config: StudyConfig) -> None:
  """Refuse a study whose trainings or outputs the runner does not register.

  Parameters
  ----------
  config : StudyConfig
      The study.

  Raises
  ------
  ValueError
      If a training is not a key of :data:`TRAININGS`, an output not a key
      of :data:`OUTPUTS`, or an output is asked of a decomposition that is
      not a vine, or is ``refit``, which :func:`add_arms` writes on its own.
  """
  for decomposition in config.trainings:
    for d in config.dims:
      ArmSpec(decomposition, config.training_at(decomposition, d))
  for decomposition, outputs in config.outputs.items():
    for output in outputs:
      if output == "refit":
        raise ValueError(
          f"study.outputs.{decomposition} must not name the refit output, "
          "which add_arms writes beside another output where it rebuilds a "
          "vine; got ['refit']"
        )
      ArmSpec(decomposition, output=output)


def _fit_arms(
  fitted: FittedCell,
  config: StudyConfig,
  base_seed: int,
  skip: Collection[str] = (),
) -> None:
  """Fit every arm of a cell on its copula-scale data, in place.

  The TLL vine and the independence copula draw nothing from the global
  random state and read nothing a mixture arm leaves, so they are fitted
  whichever mixture arms are skipped.
  """
  cell = fitted.cell
  specs = mixture_arms(config, cell)
  for spec in specs:
    if spec.output is not None:
      continue
    reads = [s for s in specs if s.output is not None and s.fitted == spec]
    if spec.decomposition in skip:
      fitted.pending.extend([spec, *reads])
      continue
    outputs = [s.output for s in reads if s.output is not None]
    fitted.arms.extend(_fit_arm(fitted, config, base_seed, spec, outputs))
  if cell.setting == "unconditional" and TLL in config.references:
    fitted.arms.append(_fit_tll(fitted, config.eps))
  if config.independence:
    zeros = torch.zeros(1, fitted.test.y.shape[0], dtype=torch.float64)
    fitted.arms.append(Arm(INDEPENDENCE, NO_BACKEND, zeros, zeros.clone()))


def _fit_series(
  cell: Cell,
  config: StudyConfig,
  seeds: dict[str, int],
  timer: StepTimer,
  device: torch.device,
  truths: Truths,
) -> FittedCell:
  """Simulate a forecasting cell's series and fit its margins once.

  Each margin is fitted on the whole series, and its prequential pass --
  every step's transform and log density, read off the forecast issued from
  the steps before it -- is timed with its fit, as it is what the fit costs.
  """
  truth, y, x, rows, test = _series_design(cell, config, seeds, timer, truths)
  y_dev, x_dev = y.to(device), x.to(device)
  margins = [
    create_backend(
      cell.backend,
      transform=config.margin_transform,
      quantile_table_config=native_table_config(cell.native_levels),
      eps=config.eps,
      device=device,
      batch_size=config.batch_size,
      backend_kwargs=regression_kwargs(config, cell, cell.backend),
    )
    for _ in range(cell.d)
  ]
  for j, margin in enumerate(margins):
    with timer.step("margin_fit", variable=j, regressions=1):
      margin.fit(y_dev[:, j], x=x_dev)
      margin.fitted_cdf()
  with timer.step("copula_data"):
    u = RosenblattDist.fitted_copula_data(margins, y_dev, x=x_dev)
  at = rows.to(device)
  with timer.step("margin_eval"):
    logs = torch.stack([m.fitted_logpdf()[at] for m in margins], dim=1)
  u_test = u[at]
  if not (u_test.isfinite().all() and logs.isfinite().all()):
    raise ValueError(
      f"cell {cell.key} must have a finite margin transform and log density "
      f"at every test step; the first test step, {cell.n}, is inside the "
      "margins' warm-up. Lengthen the training part, n."
    )
  return FittedCell(
    cell=cell,
    seeds=seeds,
    timer=timer,
    device=device,
    truth=truth,
    x=x,
    y=y,
    test=test,
    margins=margins,
    u=u,
    u_test=u_test,
    margin_logs=logs.detach().cpu(),
    test_rows=rows,
  )


def _series_design(
  cell: Cell,
  config: StudyConfig,
  seeds: dict[str, int],
  timer: StepTimer,
  truths: Truths,
) -> tuple[SeriesTruth, torch.Tensor, torch.Tensor, torch.Tensor, TestDesign]:
  """Simulate a forecasting cell's series and its truth at the test steps.

  Returns the truth, the series ``y``, the covariates every regression
  conditions on, the test steps' rows and the test design.
  """
  spec = config.forecasting
  if spec is None:
    raise ValueError("a forecasting cell needs the study's forecasting table")
  with timer.step("data"):
    truth = cast("SeriesTruth", draw_truth(cell, seeds["truth"], truths))
    _check_series(truth, cell.dgp.label, cell.d)
    generator = torch.Generator().manual_seed(seeds["series"])
    y, known = truth.simulate(cell.n + spec.test_steps, generator)
  rows = torch.arange(cell.n, cell.n + spec.test_steps)
  # Past-only columns follow the known ones, which is where a forecaster
  # expects them.
  x = known if spec.history == "pit" else torch.cat([known, y], dim=1)
  with timer.step("truth_eval"):
    law = truth.one_step_law(y, known)
    u_true = law.margin_cdf(y).clamp(_TRIM, 1.0 - _TRIM)
    test = TestDesign(
      x=x[rows],
      y=y[rows],
      true_logpdf=law.logpdf(y)[rows],
      u_true=u_true[rows],
      true_copula_logpdf=law.copula_logpdf(u_true)[rows],
      true_margin_logpdf=law.margin_logpdf(y)[rows],
    )
  return truth, y, x, rows, test


def _margin_icdf(
  fitted: FittedCell, u: torch.Tensor, x: torch.Tensor | None
) -> torch.Tensor:
  """Copula-scale draws mapped through the cell's margins, on the CPU."""
  u = u.to(fitted.device)
  cols_t = [m.icdf(u[:, j], x=x) for j, m in enumerate(fitted.margins)]
  return torch.stack(cols_t, dim=1).detach().cpu()


def _time_sampling(fitted: FittedCell, m: int, seed: int) -> None:
  """Time ``m`` draws from every fitted arm's full mixture; score nothing.

  The draws are made at the first ``m`` test covariate rows, cycled; in a
  forecasting cell, each from its test step's own forecast.
  """
  test_x = fitted.test.x
  which = torch.arange(m) % test_x.shape[0]
  rows = fitted.on_device(test_x[which])
  steps = None if fitted.test_rows is None else fitted.test_rows[which]
  for arm in fitted.arms:
    if arm.decomposition == INDEPENDENCE:
      continue
    with fitted.timer.step(
      "sample",
      decomposition=arm.decomposition,
      copula_backend=arm.copula_backend,
      k=int(arm.member_logs.shape[0]),
    ):
      if arm.members:
        dist = RosenblattDist(RosenblattMixture(arm.members), fitted.margins)
        if steps is None:
          dist.sample(m, x=rows, seeds=[seed])
        else:
          with forecast_at(steps):
            dist.sample(m, x=rows, seeds=[seed])
      elif arm.vine is not None:
        u = torch.from_numpy(np.asarray(arm.vine.sample(m, seeds=[seed])))
        _margin_icdf(fitted, u.clamp(_TRIM, 1.0 - _TRIM), rows)


def _ratios(fitted: FittedCell, arm: Arm) -> tuple[torch.Tensor, torch.Tensor]:
  """Each member's joint and copula log ratios to the truth, ``(k, n_test)``.

  The joint one is ``log f_hat - log f`` at the test points, the copula's
  ``log c_hat - log c`` at their true transforms.
  """
  margin_sum = fitted.margin_logs.sum(dim=1)
  joint = arm.member_logs + margin_sum - fitted.test.true_logpdf
  copula = arm.true_pit_logs - fitted.test.true_copula_logpdf
  return joint, copula


def _score_rows(fitted: FittedCell, config: StudyConfig) -> Rows:
  """The scores of every arm of a fitted cell, at every test size.

  A mixture's log ratio to the truth is the log-mean-exp of its members',
  and each divergence the negated mean of its log ratios.
  """
  sizes = config.test_sizes()
  if fitted.test_rows is not None:
    sizes = (int(fitted.test_rows.shape[0]),)
  rows: Rows = []
  for arm in fitted.arms:
    labels = {
      **fitted.cell.axes(),
      "decomposition": arm.decomposition,
      "copula_backend": arm.copula_backend,
    }
    joint, copula = _ratios(fitted, arm)
    for k in range(1, int(joint.shape[0]) + 1):
      metrics = {
        "kl": mixture_log_density(joint[:k]).numpy(),
        "copula_kl": mixture_log_density(copula[:k]).numpy(),
      }
      for name, ratio in metrics.items():
        for size in sizes:
          head = ratio[:size]
          rows.append(
            {
              **labels,
              "k": k,
              "metric": name,
              "n_test": int(head.shape[0]),
              "value": float(-head.mean()),
              "se": float(head.std(ddof=1) / math.sqrt(head.shape[0])),
            }
          )
  return rows


def _ks_uniform(u: np.ndarray) -> float:
  """The Kolmogorov--Smirnov distance of a sample from the uniform law."""
  s = np.sort(u)
  n = s.shape[0]
  i = np.arange(1, n + 1)
  return float(np.max(np.maximum(i / n - s, s - (i - 1) / n)))


def _member_rows(fitted: FittedCell) -> Rows:
  """The ``members`` rows: each mixture member's order or structure."""
  members: Rows = []
  for arm in fitted.arms:
    if arm.decomposition == INDEPENDENCE:
      continue
    labels = {
      "cell": fitted.cell.key,
      "decomposition": arm.decomposition,
      "copula_backend": arm.copula_backend,
    }
    described: list[tuple[str | None, str | None]]
    if arm.vine is not None:
      matrix = np.asarray(arm.vine.matrix).tolist()
      described = [(None, json.dumps(matrix))]
    else:
      described = [_described(m) for m in arm.members]
    members.extend(
      {**labels, "member": j, "order": order, "structure": structure}
      for j, (order, structure) in enumerate(described)
    )
  return members


def _described(member: Member) -> tuple[str | None, str | None]:
  """A member's order and structure, as JSON; ``None`` where it has none.

  Recalibrated independence is a chain with no order that means anything:
  its factors condition on no other variable.
  """
  if isinstance(member, RecalibratedIndependence):
    return None, None
  if isinstance(member, RosenblattChaincop):
    return json.dumps(member.order), None
  return None, json.dumps(np.asarray(member.matrix).tolist())


def _pointwise(fitted: FittedCell) -> pd.DataFrame:
  """The ``pointwise`` table: every member's log ratios at every point.

  A cell whose every arm is skipped gets the table without rows, its
  columns typed as an arm's rows type them, for an arm added later to join.
  """
  n_test = int(fitted.test.y.shape[0])

  def rows(
    decomposition: str,
    copula_backend: str,
    joint: torch.Tensor,
    copula: torch.Tensor,
  ) -> pd.DataFrame:
    k = int(joint.shape[0])
    return pd.DataFrame(
      {
        "cell": fitted.cell.key,
        "decomposition": decomposition,
        "copula_backend": copula_backend,
        "member": np.repeat(np.arange(k), n_test),
        "test_index": np.tile(np.arange(n_test), k),
        "log_ratio": joint.reshape(-1).numpy(),
        "copula_log_ratio": copula.reshape(-1).numpy(),
      }
    )

  if not fitted.arms:
    # No row carries the labels; strings give their columns an arm's type.
    none = torch.zeros(0, n_test, dtype=torch.float64)
    return rows("", "", none, none)
  frames = [
    rows(arm.decomposition, arm.copula_backend, *_ratios(fitted, arm))
    for arm in fitted.arms
  ]
  return pd.concat(frames, ignore_index=True)


def _points(fitted: FittedCell) -> pd.DataFrame:
  """The ``points`` table: each test point's covariates and truth."""
  test = fitted.test
  columns: dict[str, object] = {
    "cell": fitted.cell.key,
    "test_index": np.arange(test.y.shape[0]),
  }
  if fitted.test_rows is not None:
    columns["row"] = fitted.test_rows.numpy()
  x = test.x.numpy()
  for j in range(x.shape[1]):
    columns[f"x{j + 1}"] = x[:, j]
  columns["margin_logpdf"] = fitted.margin_logs.sum(dim=1).numpy()
  columns["true_logpdf"] = test.true_logpdf.numpy()
  columns["true_copula_logpdf"] = test.true_copula_logpdf.numpy()
  u_test = fitted.u_test.detach().cpu().numpy()
  true_margins = test.true_margin_logpdf.numpy()
  for j in range(u_test.shape[1]):
    columns[f"margin_logpdf_{j}"] = fitted.margin_logs[:, j].numpy()
    columns[f"true_margin_logpdf_{j}"] = true_margins[:, j]
    columns[f"u_{j}"] = u_test[:, j]
  return pd.DataFrame(columns)


def score_cell(
  fitted: FittedCell, config: StudyConfig, *, base_seed: int
) -> tuple[list[Rows], list[pd.DataFrame]]:
  """Score a fitted cell and turn it into rows.

  Parameters
  ----------
  fitted : FittedCell
      From :func:`fit_cell`.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed, which seeds the timed draws.

  Returns
  -------
  tables : list of Rows
      One list of rows per entry of :data:`TABLES`, in order.
  cell_tables : list of pandas.DataFrame
      One frame per entry of :data:`CELL_TABLES`, in order.
  """
  cell, test = fitted.cell, fitted.test
  with fitted.timer.step("score"):
    scores = _score_rows(fitted, config)
  if config.sample_draws:
    seed = _seed(
      base_seed, config, "draws", cell.dgp.seed_key, cell.d, cell.rep
    )
    _time_sampling(fitted, config.sample_draws, seed)
  cells = [
    {
      **cell.axes(),
      "kind": cell.dgp.kind,
      "dgp_params": json.dumps(
        cell.dgp.params_for(cell.setting), sort_keys=True, default=str
      ),
      "p": fitted.truth.p,
      "n_test": int(test.y.shape[0]),
      "truth": (
        json.dumps(fitted.truth.to_dict(), sort_keys=True, default=str)
        if isinstance(fitted.truth, SeasonalRegimeSeries)
        else None
      ),
      **{f"{role}_seed": seed for role, seed in fitted.seeds.items()},
    }
  ]
  u = fitted.u.detach().cpu().numpy()
  # A forecasting cell's warm-up rows have no transform.
  u = u[np.isfinite(u).all(axis=1)]
  pits = [
    {
      **cell.axes(),
      "variable": j,
      "rows": int(u.shape[0]),
      "mean": float(u[:, j].mean()),
      "sd": float(u[:, j].std(ddof=1)),
      "ks": _ks_uniform(u[:, j]),
    }
    for j in range(cell.d)
  ]
  arms = _arm_rows(fitted, config, margins="fitted")
  tables = [cells, pits, _member_rows(fitted), scores, fitted.timer.rows, arms]
  return tables, [_points(fitted), _pointwise(fitted)]


def _arm_rows(fitted: FittedCell, config: StudyConfig, *, margins: str) -> Rows:
  """The ``arms`` rows: every arm fitted, then every arm pending.

  ``margins`` is where the fitted arms' margins come from, among
  :data:`MARGIN_SOURCES`; an arm is ``added`` unless they were fitted with
  the cell.
  """
  provenance = code_provenance()
  finished = datetime.now().astimezone().isoformat(timespec="seconds")
  labels = {**fitted.cell.axes()}
  rows: Rows = [
    {
      **labels,
      "decomposition": arm.decomposition,
      "copula_backend": arm.copula_backend,
      "training": None if arm.spec is None else arm.spec.training,
      "settings": None if arm.spec is None else json.dumps(arm.spec.settings),
      "arm_key": None if arm.spec is None else arm.spec.key,
      "status": "done",
      "added": margins != "fitted",
      "margins": margins,
      "commit": provenance["npcc_commit"],
      "uncommitted": json.dumps(provenance["uncommitted"]),
      "device": str(fitted.device),
      "device_name": fitted.timer.device_name,
      "finished": finished,
      **(arm.rebuild or {}),
    }
    for arm in fitted.arms
  ]
  rows.extend(
    {
      **labels,
      "decomposition": spec.label,
      "copula_backend": backend,
      "training": spec.training,
      "settings": json.dumps(spec.settings),
      "arm_key": spec.key,
      "status": "pending",
      "added": False,
      "margins": None,
      "commit": None,
      "uncommitted": None,
      "device": None,
      "device_name": None,
      "finished": None,
    }
    for spec in fitted.pending
    for backend in config.copula_backends_for(fitted.cell.backend)
  )
  return rows


def _copula_data(fitted: FittedCell) -> dict[str, np.ndarray]:
  """What :func:`add_arms` reads back of a cell; see :func:`read_copula_data`."""
  n, d = int(fitted.u.shape[0]), fitted.cell.d
  folds = fitted.margin_folds
  if folds is None:
    folds = torch.full((n, d), -1, dtype=torch.long)
  provenance = code_provenance()
  rows = fitted.test_rows
  return {
    "u": fitted.u.detach().cpu().numpy(),
    "x": fitted.x.detach().cpu().numpy(),
    "u_test": fitted.u_test.detach().cpu().numpy(),
    "margin_logs": fitted.margin_logs.numpy(),
    "margin_folds": folds.cpu().numpy(),
    "test_rows": np.zeros(0, np.int64) if rows is None else rows.numpy(),
    "rng_cpu": fitted.rng_state["cpu"].numpy(),
    "rng_cuda": fitted.rng_state.get(
      "cuda", torch.zeros(0, dtype=torch.uint8)
    ).numpy(),
    "commit": np.array(provenance["npcc_commit"] or ""),
    "device": np.array(str(fitted.device)),
  }


def read_copula_data(cell_dir: Path) -> dict[str, np.ndarray] | None:
  """Read what a cell's arms were fitted and scored on, as it was written.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's directory, ``out/cells/<key>``.

  Returns
  -------
  dict of str to numpy.ndarray, or None
      ``None`` for a cell written before the file existed. Otherwise
      ``u``, ``(n, d)``, the margins' out-of-fold transforms of the
      training rows exactly as every arm received them -- in a forecasting
      cell, of the whole series, warm-up rows missing; ``x``, the
      covariates the arms condition on, a column-less array
      unconditionally; ``u_test`` and ``margin_logs``, ``(n_test, d)``,
      the margins' transforms and log densities at the test points;
      ``margin_folds``, ``(n, d)``, each training row's fold per margin,
      ``-1`` where read in sample or ahead; ``test_rows``, the test steps'
      rows of a series, empty otherwise; ``rng_cpu`` and ``rng_cuda``, the
      global random state every mixture arm starts from, the latter empty
      off a GPU; and ``commit`` and ``device``, what the margins were
      fitted with.
  """
  path = cell_dir / COPULA_DATA
  if not path.exists():
    return None
  with np.load(path, allow_pickle=False) as stored:
    return {name: stored[name] for name in stored.files}


def _write_copula_data(cell_dir: Path, fitted: FittedCell) -> None:
  """Write :data:`COPULA_DATA`, whole or not at all."""
  partial = cell_dir / f".{COPULA_DATA}.partial"
  with partial.open("wb") as f:
    np.savez(f, allow_pickle=False, **_copula_data(fitted))
  os.replace(partial, cell_dir / COPULA_DATA)


def read_recal_pits(cell_dir: Path) -> dict[str, np.ndarray] | None:
  """Read a forecasting cell's recalibrated PITs, as they were written.

  Parameters
  ----------
  cell_dir : pathlib.Path
      The cell's directory, ``out/cells/<key>``.

  Returns
  -------
  dict of str to numpy.ndarray, or None
      ``None`` where the cell holds no ``recal`` arm fitted since the file
      existed. Otherwise :func:`recal_pits`'s arrays, and
      ``copula_backend``, the backend of the factors they were read off.
  """
  path = cell_dir / RECAL_PITS
  if not path.exists():
    return None
  with np.load(path, allow_pickle=False) as stored:
    return {name: stored[name] for name in stored.files}


def _write_recal_pits(cell_dir: Path, arms: Sequence[Arm]) -> None:
  """Write :data:`RECAL_PITS`, whole or not at all, if an arm holds them."""
  held = [arm for arm in arms if arm.recal_pits is not None]
  if not held:
    return
  if len(held) > 1:
    raise ValueError(
      f"a cell must hold one recal arm with recalibrated PITs to store "
      f"them; got {len(held)}, on {[a.copula_backend for a in held]}"
    )
  (arm,) = held
  arrays = {**cast("dict[str, np.ndarray]", arm.recal_pits)}
  arrays["copula_backend"] = np.array(arm.copula_backend)
  cell_dir.mkdir(parents=True, exist_ok=True)
  partial = cell_dir / f".{RECAL_PITS}.partial"
  with partial.open("wb") as f:
    np.savez(f, allow_pickle=False, **arrays)
  os.replace(partial, cell_dir / RECAL_PITS)


def compute_cell(
  cell: Cell,
  config: StudyConfig,
  *,
  base_seed: int,
  device: str | torch.device | None,
  cell_dir: Path | None = None,
  fmt: str = "parquet",
  truths: Truths = DGPS,
  skip: Collection[str] = (),
) -> list[Rows]:
  """Fit and score one cell: what the sweep runs for each.

  Parameters
  ----------
  cell : Cell
      The cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  device : str, torch.device, or None
      The device; ``None`` picks CUDA where there is one.
  cell_dir : pathlib.Path, or None, optional
      Where to write the :data:`CELL_TABLES`; ``None`` drops them. The sweep
      marks the cell done only after this returns, so a cell interrupted
      after writing them is recomputed.
  fmt : str, default="parquet"
      ``"parquet"`` or ``"csv"``.
  truths : Truths, optional
      The DGP factory and test design.
  skip : collection of str, default=()
      Decompositions not to fit, left pending in the ``arms`` table.

  Returns
  -------
  list of Rows
      One list of rows per entry of :data:`TABLES`, in order.
  """
  fitted = fit_cell(
    cell, config, base_seed=base_seed, device=device, truths=truths, skip=skip
  )
  tables, cell_tables = score_cell(fitted, config, base_seed=base_seed)
  if cell_dir is not None:
    cell_dir.mkdir(parents=True, exist_ok=True)
    _write_copula_data(cell_dir, fitted)
    _write_recal_pits(cell_dir, fitted.arms)
    for name, frame in zip(CELL_TABLES, cell_tables, strict=True):
      write_table(frame, cell_dir / name, fmt)
  del fitted
  release_gpu()
  return tables


def read_cell_tables(
  out: Path, key: str, fmt: str = "parquet"
) -> dict[str, pd.DataFrame]:
  """Read back one cell's :data:`CELL_TABLES`.

  Parameters
  ----------
  out : pathlib.Path
      The run's output directory.
  key : str
      The cell's key, its ``cell`` column.
  fmt : str, default="parquet"
      The run's table format.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``points`` and ``pointwise``.
  """
  root = out / "cells" / key
  return {name: read_table(root / name, fmt) for name in CELL_TABLES}


def _arm_order(config: StudyConfig, cell: Cell) -> list[tuple[str, str]]:
  """A cell's arms, (decomposition, copula backend), in a full run's order."""
  backends = config.copula_backends_for(cell.backend)
  order: list[tuple[str, str]] = [
    (spec.label, b) for spec in mixture_arms(config, cell) for b in backends
  ]
  if cell.setting == "unconditional" and TLL in config.references:
    order.append(("vine", TLL))
  if config.independence:
    order.append((INDEPENDENCE, NO_BACKEND))
  return order


def _in_arm_order(
  frame: pd.DataFrame, order: list[tuple[str, str]]
) -> pd.DataFrame:
  """A cell's rows, arm by arm in ``order``; any other arm after, as found.

  The sort is stable, so the rows within an arm keep their order, and a cell
  whose arm was added later holds its rows where a run without skips puts
  them.
  """
  if frame.empty:
    return frame
  position = {arm: i for i, arm in enumerate(order)}
  arms = zip(frame["decomposition"], frame["copula_backend"], strict=True)
  rank = [position.get((str(g), str(b)), len(order)) for g, b in arms]
  ordered = frame.assign(_rank=rank).sort_values("_rank", kind="stable")
  return ordered.drop(columns="_rank").reset_index(drop=True)


def _write_whole(frame: pd.DataFrame, base: Path, fmt: str) -> None:
  """Write a table through a temporary file, so it is never half written."""
  suffix = ".parquet" if fmt == "parquet" else ".csv"
  partial = base.with_name(f".{base.name}.partial")
  write_table(frame, partial, fmt)
  os.replace(partial.with_suffix(suffix), base.with_suffix(suffix))


#: The columns of a ``scores`` row that describe the score, not the arm.
SCORE_COLUMNS: tuple[str, ...] = ("k", "metric", "n_test", "value", "se")


def _arm_records(cell_dir: Path, fmt: str) -> pd.DataFrame:
  """A finished cell's ``arms`` table, as the current code writes it.

  A cell written before that table existed gets one built from its
  ``scores``: one row per arm, with the cell's axes, every arm done and
  fitted with the cell. A table written before the ``margins`` column
  existed reads each arm's margins from ``added``: an arm added later was
  fitted on the stored margins, any other with the cell's own.
  """
  arms = read_table(cell_dir / "arms", fmt)
  if arms.empty:
    scores = read_table(cell_dir / "scores", fmt)
    if scores.empty:
      return pd.DataFrame(columns=["decomposition", "copula_backend", "status"])
    labels = [c for c in scores.columns if c not in SCORE_COLUMNS]
    arms = scores[labels].drop_duplicates().reset_index(drop=True)
    arms = arms.assign(status="done", added=False, arm_key=None)
  if "margins" not in arms.columns:
    done = arms["status"] == "done"
    added = arms["added"].eq(True) if "added" in arms else False
    source = np.where(added, "stored", "fitted")
    arms = arms.assign(margins=pd.Series(source, index=arms.index).where(done))
  return cast("pd.DataFrame", arms)


def pending_arms(out: Path, key: str, fmt: str = "parquet") -> list[str]:
  """The arms a finished cell holds as pending, by label.

  Parameters
  ----------
  out : pathlib.Path
      The run's output directory.
  key : str
      The cell's key.
  fmt : str, default="parquet"
      The run's table format.

  Returns
  -------
  list of str
      Each pending arm's label once, in table order; empty for a cell every
      arm of which is fitted, or one not finished.
  """
  cell_dir = out / "cells" / key
  if not (cell_dir / "DONE").exists():
    return []
  arms = _arm_records(cell_dir, fmt)
  pending = arms.loc[arms["status"] == "pending", "decomposition"]
  return list(dict.fromkeys(str(g) for g in pending))


def _refit_inputs(
  cell: Cell,
  config: StudyConfig,
  base_seed: int,
  device: torch.device,
  truths: Truths,
  data: dict[str, np.ndarray],
) -> FittedCell:
  """A finished cell as its arms saw it, its margins read back, not refitted.

  The truth, the training covariates and the test design are drawn again
  from the cell's seeds, on CPU generators; the transforms, the margins'
  log densities and the random state are those stored.
  """
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(device, cell.axes())
  rows: torch.Tensor | None = None
  truth: ConditionalDGP | SeriesTruth
  if cell.setting == "forecasting":
    truth, y, x, rows, test = _series_design(cell, config, seeds, timer, truths)
  else:
    truth, x, y = _iid_sample(cell, seeds, timer, truths)
    test = _test_design(truth, config, seeds["test"], timer, truths.test_points)
  if not torch.equal(x, torch.from_numpy(data["x"])):
    raise ValueError(
      f"cell {cell.key} must draw again the covariates its arms were fitted "
      "on to add an arm; the stored ones differ. The truth or its sampler "
      "changed since the cell was computed: compute the cell afresh."
    )
  state = {"cpu": torch.from_numpy(data["rng_cpu"])}
  if data["rng_cuda"].size:
    state["cuda"] = torch.from_numpy(data["rng_cuda"])
  return FittedCell(
    cell=cell,
    seeds=seeds,
    timer=StepTimer(device, cell.axes()),
    device=device,
    truth=truth,
    x=x,
    y=y,
    test=test,
    margins=[],
    u=torch.from_numpy(data["u"]).to(device),
    u_test=torch.from_numpy(data["u_test"]).to(device),
    margin_logs=torch.from_numpy(data["margin_logs"]),
    test_rows=rows,
    rng_state=state,
  )


def _refit_margins(
  cell: Cell,
  config: StudyConfig,
  base_seed: int,
  device: torch.device,
  truths: Truths,
) -> FittedCell:
  """A finished cell's margins fitted again, for a cell that stored none."""
  fitted = _fit_margins(cell, config, base_seed, device, truths)
  # An arm reads the transforms and log densities alone; the margins' models
  # are released, as a cell read back from storage holds none.
  fitted.margins = []
  return fitted


def _stored_and_refit_margins(
  fitted: FittedCell, cell_dir: Path, fmt: str
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
  """A cell's stored margin log densities beside a refit's, by test point.

  Returns the ``points`` table in test order, the stored columns read --
  one per margin, or their sum where the table holds no other -- and the
  stored and refitted values, each ``(n_test, len(names))``.
  """
  d = fitted.cell.d
  points = read_table(cell_dir / "points", fmt).sort_values("test_index")
  names = [f"margin_logpdf_{j}" for j in range(d)]
  refit = fitted.margin_logs.numpy()
  if not set(names) <= set(points.columns):
    names = ["margin_logpdf"]
    refit = refit.sum(axis=1, keepdims=True)
  if not set(names) <= set(points.columns):
    raise ValueError(
      f"cell {fitted.cell.key} must store its margins' log densities in "
      f"its points table; got columns {list(points.columns)}. Compute the "
      "cell afresh."
    )
  stored = points[names].to_numpy(dtype=np.float64)
  if stored.shape != refit.shape:
    raise ValueError(
      f"cell {fitted.cell.key} must refit one margin log density per stored "
      f"one; got {refit.shape} against {stored.shape}. Compute the cell "
      "afresh."
    )
  return points, names, stored, refit


def _check_refit(
  fitted: FittedCell,
  cell_dir: Path,
  fmt: str,
  tolerance: float = REFIT_TOLERANCE,
  out_dir: Path | None = None,
) -> None:
  """Write the stored and refitted margin log densities; refuse a far refit.

  Each margin's KL is the mean of its true less its fitted log density over
  the test points, so the refit moves the summed margin KL by the mean of
  the stored less the refitted sum. That needs the sum alone, which is what
  a cell's ``points`` hold where they hold no log density per margin. The
  stored values are read from ``cell_dir`` and the table written to
  ``out_dir``, ``cell_dir`` itself by default.
  """
  points, names, stored, refit = _stored_and_refit_margins(
    fitted, cell_dir, fmt
  )
  frame = pd.DataFrame({"test_index": points["test_index"].to_numpy()})
  for j, name in enumerate(names):
    frame[name] = stored[:, j]
    frame[f"refit_{name}"] = refit[:, j]
  target = cell_dir if out_dir is None else out_dir
  target.mkdir(parents=True, exist_ok=True)
  _write_whole(frame, target / MARGIN_REFIT, fmt)
  moved = float(np.mean(stored.sum(axis=1) - refit.sum(axis=1)))
  largest = float(np.abs(stored - refit).max())
  logger.info(
    "cell %s: refitted margins move the summed margin KL by %+.5f, and one "
    "test point's margin log density by at most %.5f",
    fitted.cell.key,
    moved,
    largest,
  )
  if not abs(moved) <= tolerance:
    raise ValueError(
      f"cell {fitted.cell.key} must refit margins whose summed KL is within "
      f"{tolerance} of the stored; got {moved:+.5f}. Its arms would be "
      f"compared on other margins: see {MARGIN_REFIT} in the cell's folder."
    )


def _stored_mixture(
  cell_dir: Path, fmt: str, label: str, backend: str, k: int, n_test: int
) -> tuple[np.ndarray, np.ndarray] | None:
  """A stored arm's full-mixture joint and copula log ratios, by point.

  ``None`` where the cell's ``pointwise`` table holds no ``k`` members of
  the arm on ``backend`` at ``n_test`` points.
  """
  pointwise = read_table(cell_dir / "pointwise", fmt)
  if pointwise.empty:
    return None
  mine = pointwise[
    (pointwise["decomposition"] == label)
    & (pointwise["copula_backend"] == backend)
  ].sort_values(["member", "test_index"])
  if len(mine) != k * n_test:
    return None
  out: list[np.ndarray] = []
  for column in ("log_ratio", "copula_log_ratio"):
    ratios = torch.as_tensor(mine[column].to_numpy(dtype=np.float64, copy=True))
    out.append(mixture_log_density(ratios.reshape(k, n_test)).numpy())
  return out[0], out[1]


def _rebuild_record(
  fitted: FittedCell, arm: Arm, label: str, cell_dir: Path, fmt: str
) -> dict[str, object]:
  """How far a rebuilt vine's averaged density is from the stored arm's.

  The full mixture's log ratios to the truth are compared point by point,
  at the margins' transforms (``joint``) and at the true transforms
  (``copula``): the margins and the truth are those the stored arm was
  scored with, so the difference is the copula's alone.
  """
  joint, copula = _ratios(fitted, arm)
  k, n_test = int(joint.shape[0]), int(joint.shape[1])
  stored = _stored_mixture(cell_dir, fmt, label, arm.copula_backend, k, n_test)
  if stored is None:
    raise ValueError(
      f"cell {fitted.cell.key} must hold {k} members of {label} on "
      f"{arm.copula_backend} at {n_test} points in its pointwise table to "
      "rebuild them; it does not. Add the arm with its outputs instead."
    )
  joint_diff = mixture_log_density(joint).numpy() - stored[0]
  copula_diff = mixture_log_density(copula).numpy() - stored[1]
  means = (float(joint_diff.mean()), float(copula_diff.mean()))
  passed = all(abs(m) <= REBUILD_TOLERANCE for m in means)
  return {
    "rebuild_of": label,
    "rebuild_joint_mean_diff": means[0],
    "rebuild_copula_mean_diff": means[1],
    "rebuild_max_abs_diff": float(
      max(np.abs(joint_diff).max(), np.abs(copula_diff).max())
    ),
    "rebuild_tolerance": REBUILD_TOLERANCE,
    "rebuild_check": "pass" if passed else "fail",
  }


def _add_arm(
  fitted: FittedCell,
  config: StudyConfig,
  base_seed: int,
  spec: ArmSpec,
  cell_dir: Path,
  fmt: str,
  margins: str,
  outputs: Sequence[str] = (),
  *,
  rebuild: bool = False,
  source_dir: Path | None = None,
) -> list[str]:
  """Fit one arm on a finished cell and write its rows into the cell's tables.

  ``outputs`` are written beside it, read off the same evaluation. With
  ``rebuild``, the cell already holds the arm: its rows are left as they
  are, and the fit's are written as its ``refit`` output instead, beside
  ``outputs``, each recording how far the rebuild is from the stored arm.
  The fit's timing is then the ``refit`` arm's.

  With ``source_dir``, the finished cell is there and its rows are written
  to ``cell_dir``, another root's folder of the same key; the stored arm a
  rebuild is checked against is read from ``source_dir``. An arm the
  source holds and that is fitted again without outputs, such as
  ``recal``, keeps its label there and records the same check.

  An earlier attempt's rows of the arms written are replaced, and the
  ``arms`` table is written last, so an interruption leaves them pending
  and the next attempt starts them again.

  Returns the labels written.
  """
  if rebuild:
    outputs = ["refit", *(o for o in outputs if o != "refit")]
  fitted.timer = StepTimer(fitted.device, fitted.cell.axes())
  arms = _fit_arm(fitted, config, base_seed, spec, outputs)
  stored_dir = cell_dir if source_dir is None else source_dir
  if rebuild:
    refit_label = replace(spec, output="refit").label
    arms = [a for a in arms if a.spec != spec]
    records = {
      a.copula_backend: _rebuild_record(fitted, a, spec.label, stored_dir, fmt)
      for a in arms
      if a.decomposition == refit_label
    }
    for arm in arms:
      arm.rebuild = records[arm.copula_backend]
    for row in fitted.timer.rows:
      if row["decomposition"] == spec.label:
        row["decomposition"] = refit_label
  elif source_dir is not None and _holds(
    _arm_records(source_dir, fmt),
    spec,
    fitted.cell.key,
    config.copula_backends_for(fitted.cell.backend),
  ):
    for arm in arms:
      if arm.spec == spec:
        arm.rebuild = _rebuild_record(fitted, arm, spec.label, source_dir, fmt)
  fitted.arms = arms
  fitted.pending = []
  labels = list(dict.fromkeys(arm.decomposition for arm in arms))
  with fitted.timer.step("score", decomposition=labels[0]):
    scores = _score_rows(fitted, config)
  new = {
    "members": pd.DataFrame(_member_rows(fitted)),
    "scores": pd.DataFrame(scores),
    "timing": pd.DataFrame(fitted.timer.rows),
    "pointwise": _pointwise(fitted),
    "arms": pd.DataFrame(_arm_rows(fitted, config, margins=margins)),
  }
  # Before the tables, whose `arms` is written last: an interrupted attempt
  # leaves the arm pending, and the next writes the file again.
  _write_recal_pits(cell_dir, arms)
  backends = set(config.copula_backends_for(fitted.cell.backend))
  order = _arm_order(config, fitted.cell)
  for name, rows in new.items():
    base = cell_dir / name
    old = (
      read_table(base, fmt) if name != "arms" else _arm_records(cell_dir, fmt)
    )
    if not old.empty:
      # A step of the arm on no one backend, its scoring, has none.
      on = old["copula_backend"].isin(backends) | old["copula_backend"].isna()
      old = old[~(old["decomposition"].isin(labels) & on)]
    frame = pd.concat([old, rows], ignore_index=True)
    if name != "timing":
      frame = _in_arm_order(frame, order)
    _write_whole(frame, base, fmt)
  for arm in arms:
    record = arm.rebuild
    if record is not None and record["rebuild_check"] != "pass":
      logger.warning(
        "REBUILD CHECK FAILED in cell %s: %s on %s moves the mean log "
        "density of %s by %+.5f (joint) and %+.5f (copula), beyond %g; "
        "its rows are written and marked failed in the arms table",
        fitted.cell.key,
        arm.decomposition,
        arm.copula_backend,
        record["rebuild_of"],
        record["rebuild_joint_mean_diff"],
        record["rebuild_copula_mean_diff"],
        REBUILD_TOLERANCE,
      )
  return labels


def add_arms(
  config: StudyConfig,
  run: RunConfig,
  arms: Sequence[ArmSpec] = (),
  *,
  skip: Collection[str] = (),
  truths: Truths = DGPS,
  reps: Collection[int] | None = None,
  refit_margins: bool = False,
  into: Path | None = None,
  refit_tolerance: float = REFIT_TOLERANCE,
) -> int:
  """Fit arms on finished cells, on their stored margins, and add their rows.

  A cell is finished once its ``DONE`` marker is written. Each of
  ``arms`` is added to every finished cell that lacks it, and every arm a
  cell holds as pending is added unless ``skip`` names its decomposition.
  An arm already fitted with the same settings -- the same
  :attr:`ArmSpec.key` -- is left alone, so a finished arm is never fitted
  twice and an interrupted call is resumed by calling it again.

  An arm is fitted as :func:`fit_cell` fits it: on the transforms, the
  covariates and the random state stored with the cell
  (:func:`read_copula_data`), with the members :func:`member_seed` draws
  for its decomposition, so an arm skipped and added later is the arm a run
  without skips fits, and two trainings of one arm differ in their
  training alone. The truth and the test design are drawn again from the
  cell's seeds. Its rows go into the cell's ``members``, ``scores``,
  ``timing``, ``pointwise`` and ``arms`` tables; the last records the
  code, device and time it was fitted with. Nothing is timed for the
  sampling of :attr:`StudyConfig.sample_draws`, which needs the margins.

  **Outputs.** An arm read as an output (:data:`OUTPUTS`), such as
  ``vine-folds20-onedir``, is written from the evaluation of the arm it
  reads, ``vine-folds20``, which is fitted once for both when both are
  added. Fitted copulas are not stored, so an output added to a cell that
  already holds its arm rebuilds that arm's members, as above. The stored
  arm's rows are left as they are: the rebuild's own averaged density is
  written as the ``refit`` output, ``vine-folds20-refit``, beside the one
  asked for, so the two always come from one fit, and the rebuild's
  timing is the ``refit`` arm's. Each of their ``arms`` rows records how
  far the rebuild is from the stored arm: ``rebuild_joint_mean_diff`` and
  ``rebuild_copula_mean_diff``, the change in the mean over the test points
  of the full mixture's log density at the margins' and at the true
  transforms; ``rebuild_max_abs_diff``, the largest change at one point;
  and ``rebuild_check``, ``pass`` when both means move by at most
  :data:`REBUILD_TOLERANCE`, else ``fail``, which is written all the same
  and logged as a warning.

  **A cell without stored margins.** A cell computed before arms could be
  added holds no :data:`COPULA_DATA`. Unless ``refit_margins`` is set, a
  call that would add an arm to one refuses before fitting anything. With
  it, such a cell's margins are fitted again from its seeds, as
  :func:`fit_cell` fits them, and the arm is fitted on the refit, from the
  random state it leaves. On a GPU a refit does not reproduce the margins,
  so it is checked first: each test point's stored margin log densities and
  the refit's are written side by side to :data:`MARGIN_REFIT`, and the
  cell is refused when the summed margin KL moves by more than
  ``refit_tolerance``. The ``arms`` table records the arm's margins as
  ``refit``, and its joint scores are on the refit margins.

  **Into another root.** With ``into``, nothing under ``run.out`` is
  written: each cell's rows go to ``into/cells/<key>``, a folder of the
  same key, which holds the added arms alone, beside the cell's
  :data:`COPULA_DATA` (copied, or written from the refit margins),
  :data:`MARGIN_REFIT` and :data:`RECAL_PITS` where they apply, and a
  ``DONE`` marker once every arm is written. An arm is then fitted unless
  that folder holds it, whether the source cell does or not: a vine output
  the source cell's vine lacks rebuilds it as above, and any other arm the
  source holds is fitted again under its own label, its ``arms`` row
  recording the rebuild check against the source's. A cell whose refit
  margins fail the tolerance is not refused: its folder keeps
  :data:`MARGIN_REFIT` and a ``REFUSED`` file with the reason, no
  ``DONE``, and the next cell goes on. ``into/manifest.json`` records the
  signature and the source root.

  Parameters
  ----------
  config : StudyConfig
      The study the cells were computed under; its signature must match the
      output directory's.
  run : RunConfig
      The output directory, format, device, base seed and shard; the cells
      a shard owns are those :func:`run_study` gives it.
  arms : sequence of ArmSpec, default=()
      The arms to add wherever a finished cell lacks them, outputs
      included.
  skip : collection of str, default=()
      Decompositions whose pending arms are left pending.
  truths : Truths, optional
      The DGP factory and test design.
  reps : collection of int, or None, default=None
      Only these replicates' cells; ``None`` for all.
  refit_margins : bool, default=False
      Fit the margins again for a cell without stored ones, rather than
      refuse.
  into : pathlib.Path, or None, default=None
      Another root to write every cell's rows into; ``None`` writes them
      into the cells themselves.
  refit_tolerance : float, default=REFIT_TOLERANCE
      The largest change in the summed margin KL refit margins may make.

  Returns
  -------
  int
      The number of arms added, over cells, outputs and ``refit`` arms
      included.

  Raises
  ------
  ValueError
      If a cell holds an arm of the same label fitted with other settings,
      no longer draws the covariates its arms were fitted on, holds no
      stored margins without ``refit_margins``, or refits margins whose
      summed KL moves by more than :data:`REFIT_TOLERANCE`.
  """
  if run.device is None and config.device is not None:
    run = replace(run, device=config.device)
  signature = config.signature(run.base_seed)
  guard_manifest(run.out, signature, study=config.name, resume=True)
  if into is not None:
    _guard_into(into, signature, run.out, config.name)
  device = resolve_device(run.device)
  cells = resolve_cells(config, run.base_seed, truths, reps=reps)
  if run.shard is not None:
    index, count = run.shard
    cells = [c for position, c in enumerate(cells) if position % count == index]
  jobs: list[tuple[Cell, Path, list[ArmSpec]]] = []
  for cell in cells:
    cell_dir = run.out / "cells" / cell.key
    if not (cell_dir / "DONE").exists():
      continue
    target = cell_dir if into is None else into / "cells" / cell.key
    if into is not None and any(
      (target / marker).exists() for marker in ("DONE", "REFUSED")
    ):
      continue
    records = _arm_records(target, run.fmt)
    wanted = list(arms)
    pending = records.loc[records["status"] == "pending", "decomposition"]
    for label in dict.fromkeys(str(g) for g in pending):
      spec = ArmSpec.from_label(label)
      if spec.decomposition not in skip and spec not in wanted:
        wanted.append(spec)
    if into is not None:
      # The source's pending arms are the run's to add, not this root's.
      wanted = list(arms)
    backends = config.copula_backends_for(cell.backend)
    todo = [s for s in wanted if not _holds(records, s, cell.key, backends)]
    if todo:
      jobs.append((cell, cell_dir, todo))
  unstored = [c.key for c, d, _ in jobs if not (d / COPULA_DATA).exists()]
  if unstored and not refit_margins:
    raise ValueError(
      f"add_arms must find {COPULA_DATA} in every cell it adds an arm to; "
      f"got {len(unstored)} cells without it, computed before arms could be "
      f"added, such as {unstored[0]}. Pass refit_margins=True "
      "(--refit-margins) to fit their margins again, or --reps or --shard to "
      "leave them out."
    )
  added = 0
  for cell, cell_dir, todo in jobs:
    target = cell_dir if into is None else into / "cells" / cell.key
    data = read_copula_data(cell_dir)
    if data is None:
      fitted = _refit_margins(cell, config, run.base_seed, device, truths)
      try:
        _check_refit(fitted, cell_dir, run.fmt, refit_tolerance, out_dir=target)
      except ValueError as refused:
        if into is None:
          raise
        replace_text(target / "REFUSED", f"{refused}\n")
        logger.warning("cell %s left out: %s", cell.key, refused)
        del fitted
        release_gpu()
        continue
      margins = "refit"
      if into is not None:
        _write_copula_data(target, fitted)
    else:
      fitted = _refit_inputs(cell, config, run.base_seed, device, truths, data)
      margins = "stored"
      if into is not None:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cell_dir / COPULA_DATA, target / COPULA_DATA)
    records = _arm_records(cell_dir, run.fmt)
    backends = config.copula_backends_for(cell.backend)
    # One fit per arm, its outputs read off it.
    groups: dict[ArmSpec, list[str]] = {}
    for spec in todo:
      outputs = groups.setdefault(spec.fitted, [])
      if spec.output is not None:
        outputs.append(spec.output)
    for spec, outputs in groups.items():
      rebuild = bool(outputs) and _holds(records, spec, cell.key, backends)
      labels = _add_arm(
        fitted,
        config,
        run.base_seed,
        spec,
        target,
        run.fmt,
        margins,
        outputs,
        rebuild=rebuild,
        source_dir=None if into is None else cell_dir,
      )
      added += len(labels)
      logger.info(
        "arms %s added to cell %s on %s margins%s",
        ", ".join(labels),
        cell.key,
        margins,
        f", rebuilding {spec.label}" if rebuild else "",
      )
    if into is not None:
      replace_text(target / "DONE", "")
    del fitted
    release_gpu()
  return added


def _guard_into(into: Path, signature: str, source: Path, study: str) -> None:
  """Write, or check, the manifest of a root that arms are added into."""
  path = into / "manifest.json"
  if path.exists():
    held = json.loads(path.read_text())
    if held.get("signature") != signature:
      raise ValueError(
        f"the {study} study's signature must match the root arms are added "
        f"into, {into}; got another. Use a fresh --into."
      )
    return
  into.mkdir(parents=True, exist_ok=True)
  record = {"signature": signature, "source": str(source)}
  replace_text(path, json.dumps(record, indent=2))


def _holds(
  records: pd.DataFrame, spec: ArmSpec, key: str, backends: Collection[str]
) -> bool:
  """Whether a cell's ``arms`` table holds ``spec`` fitted on ``backends``.

  The TLL vine shares the ``vine`` label and is told apart by its backend.

  Raises
  ------
  ValueError
      If it holds an arm of that label fitted with other settings.
  """
  mine = records[
    (records["decomposition"] == spec.label)
    & records["copula_backend"].isin(backends)
    & (records["status"] == "done")
  ]
  if mine.empty:
    return False
  keys = {k for k in mine["arm_key"] if isinstance(k, str)}
  if keys and keys != {spec.key}:
    raise ValueError(
      f"arm {spec.label!r} of cell {key} must be fitted with the settings it "
      f"is named for; it was fitted with others (key {sorted(keys)}, now "
      f"{spec.key}). Name the new training differently."
    )
  return True


@dataclass
class RebuiltCell:
  """A finished cell's arms fitted again from what the cell stored.

  Attributes
  ----------
  fitted : FittedCell
      The cell's data, truth and test design, drawn again from its seeds,
      with the rebuilt arms; its margins' models are released.
  arms : dict of str to list of Arm
      The rebuilt arms by label, one per copula backend; each arm's
      :attr:`Arm.rebuild` says how far it is from the stored arm.
  margins : str
      ``"stored"``, read back from :data:`COPULA_DATA`, or ``"refit"``,
      fitted again for a cell that stored none.
  margin_check : dict of str to object, or None
      For refitted margins, how far their test log densities are from the
      stored ones (:func:`rebuild_arms`); ``None`` for stored margins.
  """

  fitted: FittedCell
  arms: dict[str, list[Arm]]
  margins: str
  margin_check: dict[str, object] | None = None

  @property
  def passed(self) -> bool:
    """Whether the margins and every rebuilt arm pass their checks."""
    margins = self.margin_check is None or self.margin_check["check"] == "pass"
    return margins and all(
      arm.rebuild is not None and arm.rebuild["rebuild_check"] == "pass"
      for arms in self.arms.values()
      for arm in arms
    )

  def checks(self) -> list[dict[str, object]]:
    """Every check as a flat record: the margins first, then each arm.

    Returns
    -------
    list of dict
        One record per check, with ``cell``, ``what`` (``margins`` or the
        arm's label) and ``copula_backend``.
    """
    key = self.fitted.cell.key
    out: list[dict[str, object]] = []
    if self.margin_check is not None:
      out.append({"cell": key, "what": "margins", **self.margin_check})
    for label, arms in self.arms.items():
      for arm in arms:
        out.append(
          {
            "cell": key,
            "what": label,
            "copula_backend": arm.copula_backend,
            **(arm.rebuild or {}),
          }
        )
    return out


def margin_match(
  fitted: FittedCell,
  cell_dir: Path,
  fmt: str = "parquet",
  tolerance: float = MARGIN_MATCH_TOLERANCE,
) -> dict[str, object]:
  """How far a refit's margin log densities are from the stored ones.

  Writes nothing. The change is the refit less the stored value at each
  test point, per margin and summed over margins.

  Parameters
  ----------
  fitted : FittedCell
      The cell, its margins fitted again.
  cell_dir : pathlib.Path
      The stored cell's directory.
  fmt : str, default="parquet"
      Its tables' format.
  tolerance : float, default=MARGIN_MATCH_TOLERANCE
      The largest change of a mean, per margin or summed, that passes.

  Returns
  -------
  dict of str to object
      ``mean_diff_<name>`` per stored column, ``mean_diff_sum``,
      ``max_abs_diff``, the largest change at one point and margin,
      ``max_abs_diff_sum``, the same of the sum, ``tolerance``, and
      ``check``, ``pass`` when every mean moves by at most ``tolerance``.
  """
  _, names, stored, refit = _stored_and_refit_margins(fitted, cell_dir, fmt)
  diff = refit - stored
  total = diff.sum(axis=1)
  means = {
    f"mean_diff_{n}": float(diff[:, j].mean()) for j, n in enumerate(names)
  }
  means["mean_diff_sum"] = float(total.mean())
  passed = all(abs(m) <= tolerance for m in means.values())
  return {
    **means,
    "max_abs_diff": float(np.abs(diff).max()),
    "max_abs_diff_sum": float(np.abs(total).max()),
    "tolerance": tolerance,
    "check": "pass" if passed else "fail",
  }


def check_backends(config: StudyConfig, cell: Cell) -> list[str]:
  """Create every backend a cell fits, on the CPU, and fit nothing.

  A backend's third-party package is imported when the backend is created,
  so a process without it fails there, which is minutes into a GPU job
  that fits the margins first. Creating each with the cell's own settings
  fails at once instead, and a model path among them that does not exist
  fails too.

  Parameters
  ----------
  config : StudyConfig
      The study.
  cell : Cell
      The cell.

  Returns
  -------
  list of str
      The backends created: the margins', then the copulas'.

  Raises
  ------
  MissingBackendDependencyError
      If a backend's optional package is not installed.
  FileNotFoundError
      If a backend's ``model_path`` does not exist.
  """
  names = list(
    dict.fromkeys([cell.backend, *config.copula_backends_for(cell.backend)])
  )
  for name in names:
    kwargs = regression_kwargs(config, cell, name)
    path = kwargs.get("model_path")
    if isinstance(path, str) and not Path(path).expanduser().exists():
      raise FileNotFoundError(
        f"backend {name!r} of cell {cell.key} must find its model_path; "
        f"got {path}, which does not exist"
      )
    create_backend(
      name,
      transform=config.margin_transform,
      quantile_table_config=native_table_config(cell.native_levels),
      eps=config.eps,
      device="cpu",
      batch_size=config.batch_size,
      backend_kwargs=kwargs,
    )
  return names


def check_rebuildable(
  config: StudyConfig,
  out: Path,
  key: str,
  specs: Sequence[ArmSpec],
  *,
  base_seed: int = 317,
  fmt: str = "parquet",
  truths: Truths = DGPS,
) -> Cell:
  """Check, fitting nothing, that :func:`rebuild_arms` can rebuild a cell.

  Parameters
  ----------
  config : StudyConfig
      The study the cell was computed under.
  out : pathlib.Path
      The run's output directory, only read.
  key : str
      The cell's key.
  specs : sequence of ArmSpec
      The arms to rebuild.
  base_seed : int, default=317
      The run's base seed.
  fmt : str, default="parquet"
      The cell's tables' format.
  truths : Truths, optional
      The DGP factory and test design.

  Returns
  -------
  Cell
      The cell, its truth's digest set.

  Raises
  ------
  ValueError
      If the output directory was written under another signature, the
      cell is not one of the study's or is unfinished, or it does not hold
      an arm of ``specs``.
  """
  manifest = out / "manifest.json"
  signature = config.signature(base_seed)
  found = (
    json.loads(manifest.read_text()).get("signature")
    if manifest.exists()
    else None
  )
  if found != signature:
    raise ValueError(
      f"the {config.name} study's signature must match {manifest} to "
      f"rebuild its cells; got {found!r}, expected {signature!r}"
    )
  matches = [
    c for c in resolve_cells(config, base_seed, truths) if c.key == key
  ]
  if not matches:
    raise ValueError(
      f"cell {key} must be one of the {config.name} study's cells; it is "
      "not. Check the config and the base seed."
    )
  cell = matches[0]
  cell_dir = out / "cells" / key
  if not (cell_dir / "DONE").exists():
    raise ValueError(f"cell {key} must be finished to rebuild; no DONE")
  records = _arm_records(cell_dir, fmt)
  backends = config.copula_backends_for(cell.backend)
  for spec in specs:
    if not _holds(records, spec, key, backends):
      raise ValueError(
        f"cell {key} must hold arm {spec.label!r} to rebuild it; it does not"
      )
  return cell


def rebuild_arms(
  config: StudyConfig,
  out: Path,
  key: str,
  specs: Sequence[ArmSpec],
  *,
  base_seed: int = 317,
  device: str | torch.device | None = None,
  fmt: str = "parquet",
  truths: Truths = DGPS,
  margin_tolerance: float = MARGIN_MATCH_TOLERANCE,
) -> RebuiltCell:
  """Fit a finished cell's arms again, to use them; write nothing.

  Fitted copulas are not stored, so a use of one beyond its scores -- draws
  at covariates of one's own -- rebuilds it, as :func:`add_arms` rebuilds an
  arm to add an output: from the cell's stored transforms, covariates and
  random state (:func:`read_copula_data`), with the members
  :func:`member_seed` draws. Each rebuilt arm is compared with the stored
  one point by point, and :attr:`Arm.rebuild` records how far it moved
  the mean log density of the full mixture, which passes within
  :data:`REBUILD_TOLERANCE`.

  A cell that stored no transforms has its margins fitted again from its
  seeds. They are then compared with the stored margins first
  (:func:`margin_match`): each margin's mean test log density, and their
  sum, must move by at most ``margin_tolerance``. The arms are rebuilt on
  them either way, and :attr:`RebuiltCell.passed` says whether all checks
  passed.

  Parameters
  ----------
  config : StudyConfig
      The study the cell was computed under; its signature must match the
      output directory's.
  out : pathlib.Path
      The run's output directory, only read.
  key : str
      The cell's key, its folder under ``out/cells``.
  specs : sequence of ArmSpec
      The arms to rebuild, each one the cell holds.
  base_seed : int, default=317
      The run's base seed.
  device : str, torch.device, or None, optional
      The device; ``None`` picks CUDA where there is one.
  fmt : str, default="parquet"
      The cell's tables' format.
  truths : Truths, optional
      The DGP factory and test design.
  margin_tolerance : float, default=MARGIN_MATCH_TOLERANCE
      The margins' check, for a cell whose margins are fitted again.

  Returns
  -------
  RebuiltCell
      The cell and its rebuilt arms, with every check.

  Raises
  ------
  ValueError
      If the output directory was written under another signature, the
      cell is not one of the study's or is unfinished, it does not hold an
      arm of ``specs``, or it no longer draws its covariates.
  """
  cell = check_rebuildable(
    config, out, key, specs, base_seed=base_seed, fmt=fmt, truths=truths
  )
  cell_dir = out / "cells" / key
  dev = resolve_device(device)
  data = read_copula_data(cell_dir)
  margin_check: dict[str, object] | None = None
  if data is None:
    fitted = _refit_margins(cell, config, base_seed, dev, truths)
    margin_check = margin_match(fitted, cell_dir, fmt, margin_tolerance)
    margins = "refit"
  else:
    fitted = _refit_inputs(cell, config, base_seed, dev, truths, data)
    margins = "stored"
  arms: dict[str, list[Arm]] = {}
  for spec in specs:
    fitted.timer = StepTimer(dev, cell.axes())
    rebuilt = _fit_arm(fitted, config, base_seed, spec)
    for arm in rebuilt:
      arm.rebuild = _rebuild_record(fitted, arm, spec.label, cell_dir, fmt)
    arms[spec.label] = rebuilt
  fitted.arms = [arm for group in arms.values() for arm in group]
  return RebuiltCell(fitted, arms, margins, margin_check)


def run_study(
  config: StudyConfig,
  run: RunConfig,
  *,
  resume: bool = False,
  truths: Truths = DGPS,
  reps: Collection[int] | None = None,
  skip: Collection[str] = (),
) -> tuple[dict[str, pd.DataFrame], float]:
  """Sweep every cell of a study, checkpointing each as it finishes.

  Parameters
  ----------
  config : StudyConfig
      The study.
  run : RunConfig
      Output directory, format, workers, shard and base seed. Its device,
      when set, overrides the study's.
  resume : bool, default=False
      Reuse the cells already finished in ``run.out``.
  truths : Truths, optional
      The DGP factory and test design.
  reps : collection of int, or None, default=None
      Compute only these replicates' cells; ``None`` computes them all. A
      shard, ``run.shard``, is then taken of these cells alone.
  skip : collection of str, default=()
      Decompositions not to fit in the cells computed now, recorded as
      pending in each cell's ``arms`` table. Not part of the signature.
      On a resume, the arms a finished cell holds as pending are added
      first (:func:`add_arms`), except those ``skip`` names; a finished
      cell is otherwise read back, never computed again.

  Returns
  -------
  tables : dict of str to pandas.DataFrame
      Every cell's rows, one table per entry of :data:`TABLES`.
  wall : float
      Seconds spent computing the pending cells.
  """
  check_dgps(config, truths)
  check_trainings(config)
  if run.device is None and config.device is not None:
    run = replace(run, device=config.device)
  if resume and (run.out / "manifest.json").exists():
    add_arms(config, run, skip=skip, truths=truths, reps=reps)
  cells_root = run.out / "cells"
  frames, wall = sweep(
    resolve_cells(config, run.base_seed, truths, reps=reps),
    lambda cell: compute_cell(
      cell,
      config,
      base_seed=run.base_seed,
      device=run.device,
      cell_dir=cells_root / cell.key,
      fmt=run.fmt,
      truths=truths,
      skip=skip,
    ),
    tables=TABLES,
    run=run,
    signature=config.signature(run.base_seed),
    study=config.name,
    resume=resume,
  )
  order = {
    "cells": ["cell"],
    "pits": ["cell", "variable"],
    "members": ["cell", "decomposition", "copula_backend", "member"],
    "scores": [
      "cell",
      "decomposition",
      "copula_backend",
      "metric",
      "k",
      "n_test",
    ],
  }
  tables = {
    name: sorted_frame(frame, order[name]) if name in order else frame
    for name, frame in zip(TABLES, frames, strict=True)
  }
  return tables, wall


#: The columns that pair two arms: one replicate of one comparison.
_PAIR: tuple[str, ...] = (
  "setting",
  "dgp",
  "d",
  "n",
  "rep",
  "metric",
  "n_test",
)
#: The columns that name an arm; a study outside forecasting has no
#: ``context_length`` or ``native_levels``.
_ARM: tuple[str, ...] = (
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
  "decomposition",
  "copula_backend",
  "k",
)
_TIMING_GROUP: tuple[str, ...] = (
  "setting",
  "dgp",
  "d",
  "n",
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
  "decomposition",
  "copula_backend",
  "step",
)


def _present(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
  """The entries of ``columns`` that ``frame`` has, in order."""
  return [c for c in columns if c in frame.columns]


#: The columns of one replicate of one comparison, across cells.
_REPLICATE: tuple[str, ...] = ("setting", "dgp", "d", "n", "rep")


def pending_summary(arms: pd.DataFrame) -> pd.DataFrame:
  """The arms pending in some cells: how many replicates wait for each.

  Parameters
  ----------
  arms : pandas.DataFrame
      The ``arms`` table.

  Returns
  -------
  pandas.DataFrame
      One row per comparison (setting, DGP, ``d``, ``n``) and arm pending in
      at least one cell: ``pending``, its replicates waiting, and ``cells``,
      their keys; empty when no arm is pending.
  """
  if arms.empty or "status" not in arms.columns:
    return pd.DataFrame()
  pending = arms[arms["status"] == "pending"]
  if pending.empty:
    return pd.DataFrame()
  keys = [c for c in _PAIR if c in pending.columns and c != "rep"]
  keys += _present(pending, _ARM[:-1])
  return cast(
    "pd.DataFrame",
    pending.groupby(keys, as_index=False, dropna=False).agg(
      pending=("cell", "size"), cells=("cell", lambda c: " ".join(sorted(c)))
    ),
  )


def paired_summary(
  scores: pd.DataFrame,
  config: StudyConfig,
  *,
  arms: pd.DataFrame | None = None,
) -> pd.DataFrame:
  """Each arm's mean score and its paired difference from the reference.

  A replicate whose reference arm is pending (``arms``) has no difference:
  it is counted in ``ref_pending`` and enters neither ``diff_mean`` nor its
  error, rather than being read as missing or as a zero difference.

  Parameters
  ----------
  scores : pandas.DataFrame
      The ``scores`` table.
  config : StudyConfig
      The study, whose reference arm is compared with.
  arms : pandas.DataFrame, or None, optional
      The ``arms`` table; ``None`` for none pending.

  Returns
  -------
  pandas.DataFrame
      One row per comparison (setting, DGP, ``d``, ``n``, metric, test size)
      and arm: ``reps``, ``mean`` and ``se`` over replicates, and
      ``diff_mean`` and ``diff_se``, the mean and standard error of the
      arm's score less the reference's in the same replicate; ``nan``
      without a reference. With ``arms``, ``ref_pending``: the replicates
      whose reference arm is pending.
  """
  if scores.empty:
    return pd.DataFrame()
  summary = _paired(scores, config)
  reference = config.resolved_reference()
  pending = pd.DataFrame() if arms is None else arms
  if "status" in pending.columns:
    pending = pending[pending["status"] == "pending"]
  if reference is None or pending.empty:
    if arms is not None:
      summary["ref_pending"] = 0
    return summary
  waiting = pending[
    (pending["backend"] == reference.backend)
    & (pending["pit_folds"] == reference.pit_folds)
    & (pending["decomposition"] == reference.decomposition)
    & (pending["copula_backend"] == reference.copula_backend)
  ]
  if reference.context_length is not None and "context_length" in waiting:
    waiting = waiting[
      (waiting["context_length"] == reference.context_length)
      & (waiting["native_levels"] == reference.native_levels)
    ]
  group = [c for c in _REPLICATE if c != "rep"]
  counts = (
    waiting.groupby(group, dropna=False)["rep"].nunique().rename("ref_pending")
  )
  summary = summary.merge(counts.reset_index(), on=group, how="left")
  summary["ref_pending"] = summary["ref_pending"].fillna(0).astype(int)
  return summary


def _paired(scores: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
  """:func:`paired_summary` without the pending count."""
  group = [c for c in _PAIR if c != "rep"]
  keys = [*group, *_present(scores, _ARM)]
  arms = cast(
    "pd.DataFrame",
    scores.groupby(keys, as_index=False, dropna=False).agg(
      reps=("value", "size"),
      mean=("value", "mean"),
      sd=("value", "std"),
    ),
  )
  arms["se"] = arms["sd"] / np.sqrt(arms["reps"])
  arms = arms.drop(columns="sd")
  reference = config.resolved_reference()
  if reference is None:
    arms["diff_mean"] = math.nan
    arms["diff_se"] = math.nan
    return arms
  is_ref = (
    (scores["backend"] == reference.backend)
    & (scores["pit_folds"] == reference.pit_folds)
    & (scores["decomposition"] == reference.decomposition)
    & (scores["copula_backend"] == reference.copula_backend)
    & (scores["k"] <= cast("int", reference.k))
  )
  if reference.context_length is not None:
    is_ref &= (scores["context_length"] == reference.context_length) & (
      scores["native_levels"] == reference.native_levels
    )
  # A mixture holds fewer members than asked where d has fewer distinct
  # orders or structures; its largest is then the reference.
  candidates = scores.loc[is_ref, [*_PAIR, "k", "value"]]
  largest = candidates.groupby(list(_PAIR))["k"].transform("max")
  ref = candidates.loc[candidates["k"] == largest, [*_PAIR, "value"]].rename(
    columns={"value": "reference"}
  )
  paired = scores.merge(ref, on=list(_PAIR), how="inner")
  paired["diff"] = paired["value"] - paired["reference"]
  diffs = cast(
    "pd.DataFrame",
    paired.groupby(keys, as_index=False, dropna=False).agg(
      diff_mean=("diff", "mean"),
      diff_sd=("diff", "std"),
      pairs=("diff", "size"),
    ),
  )
  diffs["diff_se"] = diffs["diff_sd"] / np.sqrt(diffs["pairs"])
  diffs = diffs.drop(columns=["diff_sd", "pairs"])
  return arms.merge(diffs, on=keys, how="left")


def _replicate_ratios(
  group: pd.DataFrame, out: Path, fmt: str, columns: list[str]
) -> dict[tuple[object, ...], dict[str, np.ndarray]]:
  """Every arm's full-mixture log ratios over one replicate's cells.

  Each arm is keyed by its values of ``columns``, the arm columns present.
  """
  arms: dict[tuple[object, ...], dict[str, np.ndarray]] = {}
  for cell in group.to_dict("records"):
    pointwise = read_cell_tables(out, str(cell["cell"]), fmt)["pointwise"]
    by_arm = pointwise.sort_values(["member", "test_index"]).groupby(
      ["decomposition", "copula_backend"], sort=False
    )
    for names, frame in by_arm:
      decomposition, copula_backend = cast("tuple[str, str]", names)
      k = int(frame["member"].max()) + 1
      ratios = {
        metric: mixture_log_density(
          torch.from_numpy(frame[column].to_numpy(copy=True).reshape(k, -1))
        ).numpy()
        for metric, column in (
          ("kl", "log_ratio"),
          ("copula_kl", "copula_log_ratio"),
        )
      }
      names = {**cell, "decomposition": decomposition}
      names["copula_backend"], names["k"] = copula_backend, k
      arms[tuple(names[c] for c in columns)] = ratios
  return arms


def prefix_summary(
  cells: pd.DataFrame, config: StudyConfig, out: Path, fmt: str
) -> pd.DataFrame:
  """Paired differences between every two arms on the nested test sizes.

  Two arms of one replicate share their test points, across cells too, so
  their pointwise log ratios pair point by point. For each test size of
  :meth:`~npcc.experiments.study.config.StudyConfig.test_sizes`, the
  difference of the two divergences is the mean of the paired differences
  over the first points of the sequence, and its standard error is the
  points' -- the stability check that picks the size of the test design.

  Parameters
  ----------
  cells : pandas.DataFrame
      The ``cells`` table.
  config : StudyConfig
      The study.
  out : pathlib.Path
      The run's output directory, holding each cell's ``pointwise`` table.
  fmt : str
      The run's table format.

  Returns
  -------
  pandas.DataFrame
      One row per replicate (setting, DGP, ``d``, ``n``, ``rep``), metric,
      test size ``n_test`` and pair of arms, ``a`` and ``b``, each named by
      ``backend``, ``pit_folds``, ``decomposition``, ``copula_backend`` and
      ``k`` -- its full mixture -- with suffixes ``_a`` and ``_b``:
      ``diff_mean``, the divergence of ``a`` less that of ``b``, and
      ``diff_se``.
  """
  if cells.empty:
    return pd.DataFrame()
  sizes = config.test_sizes()
  rows: Rows = []
  for keys, group in cells.groupby(list(_REPLICATE), sort=True):
    columns = _present(cells, _ARM[:-3]) + list(_ARM[-3:])
    arms = _replicate_ratios(group, out, fmt, columns)
    replicate = dict(zip(_REPLICATE, cast("tuple[object, ...]", keys)))
    labels = sorted(arms, key=str)
    for i, a in enumerate(labels):
      for b in labels[i + 1 :]:
        names = {
          **{f"{c}_a": v for c, v in zip(columns, a, strict=True)},
          **{f"{c}_b": v for c, v in zip(columns, b, strict=True)},
        }
        for metric in ("kl", "copula_kl"):
          diff = arms[b][metric] - arms[a][metric]
          for size in sizes:
            head = diff[:size]
            rows.append(
              {
                **replicate,
                "metric": metric,
                "n_test": int(head.shape[0]),
                **names,
                "diff_mean": float(head.mean()),
                "diff_se": float(head.std(ddof=1) / math.sqrt(head.shape[0])),
              }
            )
  return pd.DataFrame(rows)


def summarize_study(
  tables: dict[str, pd.DataFrame],
  config: StudyConfig,
  *,
  out: Path | None = None,
  fmt: str = "parquet",
) -> dict[str, pd.DataFrame]:
  """Summaries over replicates of the scores and the step times.

  Parameters
  ----------
  tables : dict of str to pandas.DataFrame
      From :func:`run_study`.
  config : StudyConfig
      The study.
  out : pathlib.Path, or None, optional
      The run's output directory; with :attr:`StudyConfig.test_prefixes`
      set, its cells' pointwise tables give ``prefix_summary``.
  fmt : str, default="parquet"
      The run's table format.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``scores_summary``, from :func:`paired_summary`; ``pending_arms``,
      from :func:`pending_summary`, where any cell holds an arm pending;
      ``timing_summary``, each step's seconds per cell -- summed over its
      members and variables -- summarized over replicates per arm; and,
      with test prefixes and ``out``, ``prefix_summary``, from
      :func:`prefix_summary`.
  """
  arms = tables.get("arms", pd.DataFrame())
  summaries = {
    "scores_summary": paired_summary(tables["scores"], config, arms=arms)
  }
  pending = pending_summary(arms)
  if not pending.empty:
    summaries["pending_arms"] = pending
  if out is not None and config.test_prefixes:
    summaries["prefix_summary"] = prefix_summary(
      tables["cells"], config, out, fmt
    )
  timing = tables["timing"]
  if timing.empty:
    summaries["timing_summary"] = pd.DataFrame()
    return summaries
  per_cell = timing.groupby(
    ["cell", "rep", *_present(timing, _TIMING_GROUP)],
    as_index=False,
    dropna=False,
  ).agg(seconds=("seconds", "sum"))
  summaries["timing_summary"] = summary_stats(
    per_cell, _present(timing, _TIMING_GROUP), "seconds"
  )
  return summaries
