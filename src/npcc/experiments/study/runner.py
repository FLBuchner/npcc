"""The study runner: one fit of the margins per cell, every copula on it.

A cell (:class:`~npcc.experiments.study.config.Cell`) is computed in two
passes. :func:`fit_cell` draws the truth, the training sample and the test
points, fits the margins once, computes their out-of-fold probability
integral transforms once
(:meth:`~npcc.core.RosenblattDist.fitted_copula_data`), and fits every
copula estimator -- an *arm* -- on that one tensor: the members of each
decomposition's mixture on each copula backend, and the independence copula.
:func:`score_cell` scores the arms on the test points, through the margins
already fitted, and turns the cell into rows. A TLL reference cell does the
same with kernel-density margins and a TLL vine from pyvinecopulib.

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
by one, so each is timed. Every member's log ratio to the truth at every test
point is kept, and the mixture of the first ``k`` members is scored for
every ``k`` up to the number drawn: its log ratio is the log-mean-exp of
theirs, so the whole curve over ``k`` comes from one fit.

**Tables.** :data:`TABLES` are collected over cells; :data:`CELL_TABLES`,
one row per test point, stay in each cell's directory and are read back by
:func:`read_cell_tables`.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import Kde1d

from npcc.core import (
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  draw_orders,
  mixture_log_density,
  select_structure,
  weighted_random_structure,
)
from npcc.core._placement import resolve_device
from npcc.experiments._study import (
  Rows,
  derive_seed,
  read_table,
  release_gpu,
  sorted_frame,
  summary_stats,
  sweep,
  write_table,
)
from npcc.experiments.config import RunConfig
from npcc.experiments.dgps import ConditionalDGP, draw_dgp
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import (
  TLL,
  Cell,
  StudyConfig,
  refuse_forecasting,
)

__all__ = [
  "CELL_TABLES",
  "DGPS",
  "INDEPENDENCE",
  "NO_BACKEND",
  "TABLES",
  "Arm",
  "DrawDgp",
  "FittedCell",
  "TestDesign",
  "TestPoints",
  "Truths",
  "cell_seeds",
  "check_dgps",
  "compute_cell",
  "copula_controls",
  "fit_cell",
  "member_seed",
  "paired_summary",
  "prefix_summary",
  "read_cell_tables",
  "run_study",
  "score_cell",
  "sobol_test_points",
  "summarize_study",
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
#: - ``timing``: one row per timed step.
TABLES: tuple[str, ...] = ("cells", "pits", "members", "scores", "timing")

#: The tables kept in each cell's directory, one row per test point:
#:
#: - ``points``: its covariates, the margins' joint log-density, and the
#:   truth's joint and copula log-densities;
#: - ``pointwise``: one row per arm, member and point, the member's joint
#:   log ratio to the truth, ``log f_hat - log f``, and its copula's at the
#:   true transforms, ``log c_hat - log c``.
CELL_TABLES: tuple[str, ...] = ("points", "pointwise")

#: The decomposition and copula backend of the independence copula's arm.
INDEPENDENCE = "independence"
NO_BACKEND = "none"

#: Clamp of the true transforms the copulas are evaluated at, as
#: :meth:`~npcc.core.RosenblattDist.fitted_copula_data` clamps its own.
_TRIM: float = 1e-10

Member = RosenblattChaincop | RosenblattVinecop

#: ``draw_dgp(kind, d, *, seed, **params)``.
DrawDgp = Callable[..., ConditionalDGP]
#: ``test_points(dgp, *, m, seed) -> (x, y)``, the first points of any
#: size a prefix of the larger.
TestPoints = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def sobol_test_points(
  dgp: ConditionalDGP, *, m: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """``npcc.experiments.dgps.sobol_test_points``, looked up when called.

  Parameters
  ----------
  dgp : ConditionalDGP
      The truth.
  m : int
      The number of points.
  seed : int
      The scrambling seed.

  Returns
  -------
  x : torch.Tensor, shape (m, p)
      The covariate rows.
  y : torch.Tensor, shape (m, d)
      One response per row, drawn from the truth.

  Raises
  ------
  NotImplementedError
      If :mod:`npcc.experiments.dgps` does not provide it.
  """
  found = vars(import_module("npcc.experiments.dgps")).get("sobol_test_points")
  if found is None:
    raise NotImplementedError(
      "npcc.experiments.dgps must provide sobol_test_points(dgp, *, m, seed), "
      "the joint Sobol test design of the plan; it does not yet"
    )
  return cast("TestPoints", found)(dgp, m=m, seed=seed)


@dataclass(frozen=True)
class Truths:
  """Where a study's truths and test points come from.

  Attributes
  ----------
  draw_dgp : callable
      ``draw_dgp(kind, d, *, seed, **params)``, a ``ConditionalDGP``.
  test_points : callable
      ``test_points(dgp, *, m, seed)``, the test design's ``(x, y)``.
  """

  draw_dgp: DrawDgp
  test_points: TestPoints


#: The truths of :mod:`npcc.experiments.dgps`.
DGPS = Truths(draw_dgp=draw_dgp, test_points=sobol_test_points)


def _seed(base_seed: int, config: StudyConfig, *parts: object) -> int:
  return derive_seed(base_seed, config.name, *parts)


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


def check_dgps(config: StudyConfig, truths: Truths = DGPS) -> None:
  """Draw every DGP and a few test points once, before any cell runs.

  A parameter ``draw_dgp`` refuses, a truth with covariates in the
  unconditional setting, or a missing test design then fails the run at its
  start rather than in its first cell of that DGP.

  Parameters
  ----------
  config : StudyConfig
      The study.
  truths : Truths, optional
      The DGP factory and test design.

  Raises
  ------
  ValueError
      If an unconditional truth has covariates, or an i.i.d. one has none.
  """
  for setting in config.settings:
    for spec in config.dgps:
      for d in config.dims:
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
  """

  x: torch.Tensor
  y: torch.Tensor
  true_logpdf: torch.Tensor
  u_true: torch.Tensor
  true_copula_logpdf: torch.Tensor


@dataclass
class Arm:
  """One copula estimator of a cell, fitted, with its test log-densities.

  Attributes
  ----------
  decomposition : str
      ``"chain"``, ``"vine"`` or ``"independence"``.
  copula_backend : str
      The registered backend of its regressions, ``"tll"``, or ``"none"``.
  member_logs : torch.Tensor, shape (k, n_test)
      Each member's copula log-density at the margins' transforms of the
      test points, on the CPU.
  true_pit_logs : torch.Tensor, shape (k, n_test)
      The same at the true transforms.
  members : list of RosenblattChaincop or RosenblattVinecop
      The mixture's members, in draw order; empty for the other arms.
  vine : pyvinecopulib.Vinecop, or None
      The fitted TLL vine, for that arm alone.
  """

  decomposition: str
  copula_backend: str
  member_logs: torch.Tensor
  true_pit_logs: torch.Tensor
  members: list[Member] = field(default_factory=list)
  vine: pv.Vinecop | None = None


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
  truth : ConditionalDGP
      The drawn truth.
  x, y : torch.Tensor
      The training sample, on the CPU; ``x`` has no column unconditionally.
  test : TestDesign
      The test points.
  margins : list
      The margins, fitted once: ``ConditionalMargin`` objects, or
      ``pyvinecopulib.Kde1d`` ones in a TLL cell.
  u : torch.Tensor, shape (n, d)
      Their out-of-fold transforms of the training rows, the data every
      copula is fitted on.
  u_test : torch.Tensor, shape (n_test, d)
      Their transforms of the test points.
  margin_logs : torch.Tensor, shape (n_test, d)
      Each margin's log-density at the test points, on the CPU.
  arms : list of Arm
      The copula estimators, in fit order.
  """

  cell: Cell
  seeds: dict[str, int]
  timer: StepTimer
  device: torch.device
  truth: ConditionalDGP
  x: torch.Tensor
  y: torch.Tensor
  test: TestDesign
  margins: list[Any]
  u: torch.Tensor
  u_test: torch.Tensor
  margin_logs: torch.Tensor
  arms: list[Arm] = field(default_factory=list)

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
      ``truth``, ``train``, ``test`` and ``torch``.
  """
  axes = (cell.dgp.key, cell.d, cell.rep)
  return {
    "truth": _seed(base_seed, config, "truth", *axes),
    "train": _seed(base_seed, config, "train", *axes),
    "test": _seed(base_seed, config, "test", *axes),
    "torch": _seed(base_seed, config, "torch", cell.key),
  }


def member_seed(
  cell: Cell, config: StudyConfig, base_seed: int, decomposition: str
) -> int:
  """The seed a cell's members of one decomposition are drawn from.

  It depends on the study, the DGP, ``d``, the replicate and the
  decomposition alone, so every ``n`` and backend of a replicate draws its
  chain's orders alike.

  Parameters
  ----------
  cell : Cell
      The cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  decomposition : str
      ``"chain"`` or ``"vine"``.

  Returns
  -------
  int
      The ``seed`` a :class:`~npcc.core.RosenblattMixture` drawing the same
      members would be given.
  """
  axes = (cell.dgp.key, cell.d, cell.rep, decomposition)
  return _seed(base_seed, config, "members", *axes)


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
    backend_kwargs=dict(config.backend_kwargs.get(backend, {})),
    pit_folds=cell.pit_folds,
  )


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
  return TestDesign(
    x=x,
    y=y,
    true_logpdf=true_logpdf,
    u_true=u_true,
    true_copula_logpdf=true_copula_logpdf,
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


def _kde_margins(
  cell: Cell, timer: StepTimer, y_cpu: torch.Tensor, test: TestDesign
) -> _Margins:
  """Fit a TLL cell's kernel-density margins, with in-sample transforms."""
  y = y_cpu.numpy()
  y_test = test.y.numpy()
  margins: list[Any] = []
  for j in range(cell.d):
    with timer.step("margin_fit", variable=j):
      kde = Kde1d()
      kde.fit(y[:, j])
    margins.append(kde)
  with timer.step("copula_data"):
    u = np.column_stack(
      [np.asarray(m.cdf(y[:, j])) for j, m in enumerate(margins)]
    )
  with timer.step("margin_eval"):
    logs = np.column_stack(
      [np.log(np.asarray(m.pdf(y_test[:, j]))) for j, m in enumerate(margins)]
    )
    u_test = np.column_stack(
      [np.asarray(m.cdf(y_test[:, j])) for j, m in enumerate(margins)]
    )
  return _Margins(
    margins,
    torch.from_numpy(np.clip(u, _TRIM, 1.0 - _TRIM)),
    torch.from_numpy(np.clip(u_test, _TRIM, 1.0 - _TRIM)),
    torch.from_numpy(logs),
  )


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
    "structure", decomposition="vine", copula_backend=copula_backend, member=0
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
      decomposition="vine",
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
  decomposition: str,
  backend: str,
  seed: int,
) -> Arm:
  """Draw, fit and evaluate one decomposition's members on one backend."""
  cell, timer, device = fitted.cell, fitted.timer, fitted.device
  d = cell.d
  members: list[Member] = []
  if decomposition == "chain":
    with timer.step(
      "structure", decomposition=decomposition, copula_backend=backend
    ):
      orders = draw_orders(d, [seed + j for j in range(config.k_max)])
    members.extend(RosenblattChaincop(o, device=device) for o in orders)
    regressions = d - 1
  else:
    structures = _draw_structures(fitted.u, config.k_max, seed, timer, backend)
    members.extend(
      RosenblattVinecop(None, structure, device=device)
      for structure in structures
    )
    # Two directions for each of the d (d - 1) / 2 pairs.
    regressions = d * (d - 1)
  controls = copula_controls(config, cell, backend, device)
  x = fitted.on_device(fitted.x)
  for j, member in enumerate(members):
    with timer.step(
      "copula_fit",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
      regressions=regressions,
    ):
      member.fit(fitted.u, controls, x=x)
  x_test = fitted.on_device(fitted.test.x)
  u_true = fitted.test.u_true.to(device)
  logs: list[torch.Tensor] = []
  at_truth: list[torch.Tensor] = []
  for j, member in enumerate(members):
    with timer.step(
      "copula_eval",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
    ):
      logs.append(member.logpdf(fitted.u_test, x=x_test).detach().cpu())
    with timer.step(
      "copula_eval_true",
      decomposition=decomposition,
      copula_backend=backend,
      member=j,
    ):
      at_truth.append(member.logpdf(u_true, x=x_test).detach().cpu())
  return Arm(
    decomposition,
    backend,
    torch.stack(logs),
    torch.stack(at_truth),
    members=members,
  )


def _fit_tll(fitted: FittedCell) -> Arm:
  """Fit the TLL vine on the cell's copula-scale data."""
  timer = fitted.timer
  controls = pv.FitControlsVinecop(
    family_set=[pv.BicopFamily.tll], num_threads=1
  )
  with timer.step("copula_fit", decomposition="vine", copula_backend=TLL):
    vine = pv.Vinecop.from_data(fitted.u.numpy(), controls=controls)
  with timer.step("copula_eval", decomposition="vine", copula_backend=TLL):
    logs = np.log(np.asarray(vine.pdf(fitted.u_test.numpy())))
  with timer.step("copula_eval_true", decomposition="vine", copula_backend=TLL):
    at_truth = np.log(np.asarray(vine.pdf(fitted.test.u_true.numpy())))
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
) -> FittedCell:
  """Draw a cell's data, fit its margins once and every arm on them.

  Parameters
  ----------
  cell : Cell
      An unconditional or i.i.d. cell.
  config : StudyConfig
      The study.
  base_seed : int
      The run's base seed.
  device : str, torch.device, or None
      The device; ``None`` picks CUDA where there is one.
  truths : Truths, optional
      The DGP factory and test design, :data:`DGPS` by default.

  Returns
  -------
  FittedCell
      The fitted cell; its timer holds every step so far.

  Raises
  ------
  NotImplementedError
      For a forecasting cell.
  """
  if cell.setting == "forecasting":
    refuse_forecasting()
  dev = resolve_device(device)
  seeds = cell_seeds(cell, config, base_seed)
  timer = StepTimer(dev, cell.axes())
  torch.manual_seed(seeds["torch"])
  with timer.step("data"):
    truth = truths.draw_dgp(
      cell.dgp.kind,
      cell.d,
      seed=seeds["truth"],
      **cell.dgp.params_for(cell.setting),
    )
    _check_truth(truth, cell.setting, cell.dgp.label, cell.d)
    generator = torch.Generator().manual_seed(seeds["train"])
    x = truth.sample_x(cell.n, generator)
    y = truth.sample(x, generator)
  test = _test_design(truth, config, seeds["test"], timer, truths.test_points)
  if cell.backend == TLL:
    parts = _kde_margins(cell, timer, y, test)
  else:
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
  )
  if cell.backend == TLL:
    fitted.arms.append(_fit_tll(fitted))
  else:
    for decomposition in config.decompositions_at(cell.d):
      seed = member_seed(cell, config, base_seed, decomposition)
      for backend in config.copula_backends_for(cell.backend):
        fitted.arms.append(
          _fit_members(fitted, config, decomposition, backend, seed)
        )
        release_gpu()
  if config.independence:
    zeros = torch.zeros(1, test.y.shape[0], dtype=torch.float64)
    fitted.arms.append(Arm(INDEPENDENCE, NO_BACKEND, zeros, zeros.clone()))
  return fitted


def _margin_icdf(
  fitted: FittedCell, u: torch.Tensor, x: torch.Tensor | None
) -> torch.Tensor:
  """Copula-scale draws mapped through the cell's margins, on the CPU."""
  if fitted.cell.backend == TLL:
    u_np = u.numpy()
    cols = [
      np.asarray(m.icdf(u_np[:, j])) for j, m in enumerate(fitted.margins)
    ]
    return torch.from_numpy(np.column_stack(cols))
  u = u.to(fitted.device)
  cols_t = [m.icdf(u[:, j], x=x) for j, m in enumerate(fitted.margins)]
  return torch.stack(cols_t, dim=1).detach().cpu()


def _time_sampling(fitted: FittedCell, m: int, seed: int) -> None:
  """Time ``m`` draws from every fitted arm's full mixture; score nothing.

  The draws are made at the first ``m`` test covariate rows, cycled.
  """
  test_x = fitted.test.x
  rows = fitted.on_device(test_x[torch.arange(m) % test_x.shape[0]])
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
        mixture = RosenblattMixture(arm.members)
        RosenblattDist(mixture, fitted.margins).sample(m, x=rows, seeds=[seed])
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
      described = [
        (json.dumps(m.order), None)
        if isinstance(m, RosenblattChaincop)
        else (None, json.dumps(np.asarray(m.matrix).tolist()))
        for m in arm.members
      ]
    members.extend(
      {**labels, "member": j, "order": order, "structure": structure}
      for j, (order, structure) in enumerate(described)
    )
  return members


def _pointwise(fitted: FittedCell) -> pd.DataFrame:
  """The ``pointwise`` table: every member's log ratios at every point."""
  frames: list[pd.DataFrame] = []
  n_test = int(fitted.test.y.shape[0])
  for arm in fitted.arms:
    joint, copula = _ratios(fitted, arm)
    k = int(joint.shape[0])
    frames.append(
      pd.DataFrame(
        {
          "cell": fitted.cell.key,
          "decomposition": arm.decomposition,
          "copula_backend": arm.copula_backend,
          "member": np.repeat(np.arange(k), n_test),
          "test_index": np.tile(np.arange(n_test), k),
          "log_ratio": joint.reshape(-1).numpy(),
          "copula_log_ratio": copula.reshape(-1).numpy(),
        }
      )
    )
  return pd.concat(frames, ignore_index=True)


def _points(fitted: FittedCell) -> pd.DataFrame:
  """The ``points`` table: each test point's covariates and truth."""
  test = fitted.test
  columns: dict[str, object] = {
    "cell": fitted.cell.key,
    "test_index": np.arange(test.y.shape[0]),
  }
  x = test.x.numpy()
  for j in range(x.shape[1]):
    columns[f"x{j + 1}"] = x[:, j]
  columns["margin_logpdf"] = fitted.margin_logs.sum(dim=1).numpy()
  columns["true_logpdf"] = test.true_logpdf.numpy()
  columns["true_copula_logpdf"] = test.true_copula_logpdf.numpy()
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
    seed = _seed(base_seed, config, "draws", cell.dgp.key, cell.d, cell.rep)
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
      **{f"{role}_seed": seed for role, seed in fitted.seeds.items()},
    }
  ]
  u = fitted.u.detach().cpu().numpy()
  pits = [
    {
      **cell.axes(),
      "variable": j,
      "mean": float(u[:, j].mean()),
      "sd": float(u[:, j].std(ddof=1)),
      "ks": _ks_uniform(u[:, j]),
    }
    for j in range(cell.d)
  ]
  tables = [cells, pits, _member_rows(fitted), scores, fitted.timer.rows]
  return tables, [_points(fitted), _pointwise(fitted)]


def compute_cell(
  cell: Cell,
  config: StudyConfig,
  *,
  base_seed: int,
  device: str | torch.device | None,
  cell_dir: Path | None = None,
  fmt: str = "parquet",
  truths: Truths = DGPS,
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

  Returns
  -------
  list of Rows
      One list of rows per entry of :data:`TABLES`, in order.

  Raises
  ------
  NotImplementedError
      For a forecasting cell.
  """
  fitted = fit_cell(
    cell, config, base_seed=base_seed, device=device, truths=truths
  )
  tables, cell_tables = score_cell(fitted, config, base_seed=base_seed)
  if cell_dir is not None:
    cell_dir.mkdir(parents=True, exist_ok=True)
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


def run_study(
  config: StudyConfig,
  run: RunConfig,
  *,
  resume: bool = False,
  truths: Truths = DGPS,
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

  Returns
  -------
  tables : dict of str to pandas.DataFrame
      Every cell's rows, one table per entry of :data:`TABLES`.
  wall : float
      Seconds spent computing the pending cells.

  Raises
  ------
  NotImplementedError
      If the study runs the forecasting setting.
  """
  if "forecasting" in config.settings:
    refuse_forecasting()
  check_dgps(config, truths)
  if run.device is None and config.device is not None:
    run = replace(run, device=config.device)
  cells_root = run.out / "cells"
  frames, wall = sweep(
    config.cells(),
    lambda cell: compute_cell(
      cell,
      config,
      base_seed=run.base_seed,
      device=run.device,
      cell_dir=cells_root / cell.key,
      fmt=run.fmt,
      truths=truths,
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
#: The columns that name an arm.
_ARM: tuple[str, ...] = (
  "backend",
  "pit_folds",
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
  "decomposition",
  "copula_backend",
  "step",
)
#: The columns of one replicate of one comparison, across cells.
_REPLICATE: tuple[str, ...] = ("setting", "dgp", "d", "n", "rep")


def paired_summary(scores: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
  """Each arm's mean score and its paired difference from the reference.

  Parameters
  ----------
  scores : pandas.DataFrame
      The ``scores`` table.
  config : StudyConfig
      The study, whose reference arm is compared with.

  Returns
  -------
  pandas.DataFrame
      One row per comparison (setting, DGP, ``d``, ``n``, metric, test size)
      and arm: ``reps``, ``mean`` and ``se`` over replicates, and
      ``diff_mean`` and ``diff_se``, the mean and standard error of the
      arm's score less the reference's in the same replicate; ``nan``
      without a reference.
  """
  if scores.empty:
    return pd.DataFrame()
  group = [c for c in _PAIR if c != "rep"]
  keys = [*group, *_ARM]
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
  group: pd.DataFrame, out: Path, fmt: str
) -> dict[tuple[object, ...], dict[str, np.ndarray]]:
  """Every arm's full-mixture log ratios over one replicate's cells."""
  arms: dict[tuple[object, ...], dict[str, np.ndarray]] = {}
  for key, backend, folds in zip(
    group["cell"], group["backend"], group["pit_folds"], strict=True
  ):
    pointwise = read_cell_tables(out, str(key), fmt)["pointwise"]
    by_arm = pointwise.sort_values(["member", "test_index"]).groupby(
      ["decomposition", "copula_backend"], sort=False
    )
    for names, frame in by_arm:
      decomposition, copula_backend = cast("tuple[str, str]", names)
      k = int(frame["member"].max()) + 1
      ratios = {
        metric: mixture_log_density(
          torch.from_numpy(frame[column].to_numpy().reshape(k, -1))
        ).numpy()
        for metric, column in (
          ("kl", "log_ratio"),
          ("copula_kl", "copula_log_ratio"),
        )
      }
      label = (str(backend), int(folds), decomposition, copula_backend, k)
      arms[label] = ratios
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
    arms = _replicate_ratios(group, out, fmt)
    replicate = dict(zip(_REPLICATE, cast("tuple[object, ...]", keys)))
    labels = sorted(arms, key=str)
    for i, a in enumerate(labels):
      for b in labels[i + 1 :]:
        names = {
          **{f"{c}_a": v for c, v in zip(_ARM, a, strict=True)},
          **{f"{c}_b": v for c, v in zip(_ARM, b, strict=True)},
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
      ``scores_summary``, from :func:`paired_summary`;
      ``timing_summary``, each step's seconds per cell -- summed over its
      members and variables -- summarized over replicates per arm; and,
      with test prefixes and ``out``, ``prefix_summary``, from
      :func:`prefix_summary`.
  """
  summaries = {"scores_summary": paired_summary(tables["scores"], config)}
  if out is not None and config.test_prefixes:
    summaries["prefix_summary"] = prefix_summary(
      tables["cells"], config, out, fmt
    )
  timing = tables["timing"]
  if timing.empty:
    summaries["timing_summary"] = pd.DataFrame()
    return summaries
  per_cell = timing.groupby(
    ["cell", "rep", *_TIMING_GROUP], as_index=False, dropna=False
  ).agg(seconds=("seconds", "sum"))
  summaries["timing_summary"] = summary_stats(
    per_cell, list(_TIMING_GROUP), "seconds"
  )
  return summaries
