"""One-step forecasting through the core decompositions, chain rule and vine.

A chronological series is fitted as rows in time order, and every univariate
regression -- margin, chain factor, pair-copula direction -- is a one-step
forecaster. The fake :class:`~tests.conftest.ARForecaster` stands in for
TS-ICL; the series is a Gaussian VAR(1) with a known covariate, so every
level has dependence to fit.
"""

from __future__ import annotations

import math
from typing import Literal, cast

import pytest
import pyvinecopulib as pv
import torch

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  forecast_at,
)
from npcc.core.backends._history import OneStepMargin

Decomposition = Literal["chain", "vine"]

CONTEXT = 8

#: A one-step forecaster's registry name and its extra ``backend_kwargs``.
Backend = tuple[str, dict[str, object]]

AR: Backend = ("ar-forecaster", {})


def _series(
  n: int, d: int, *, seed: int = 0, gaps: tuple[int, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
  """A VAR(1) response and its covariates: one known, ``d`` past-only.

  The past-only block is the response itself, which a window may read at the
  rows before a forecast and a query never at its own row. A gap row is
  missing everywhere, as a day without a verified report is.
  """
  gen = torch.Generator().manual_seed(seed)
  known = torch.randn(n, generator=gen, dtype=torch.float64)
  corr = 0.6 * torch.ones(d, d, dtype=torch.float64) + 0.4 * torch.eye(
    d, dtype=torch.float64
  )
  chol = torch.linalg.cholesky(corr)
  noise = torch.randn(n, d, generator=gen, dtype=torch.float64) @ chol.T
  y = torch.empty(n, d, dtype=torch.float64)
  y[0] = noise[0]
  for t in range(1, n):
    y[t] = 0.5 * y[t - 1] + 0.4 * known[t] + noise[t]
  x = torch.cat([known[:, None], y], dim=1)
  rows = list(gaps)
  y[rows] = math.nan
  x[rows] = math.nan
  return y, x


def _kwargs(
  history_columns: int, pending_rows: int = 0, backend: Backend = AR
) -> dict[str, object]:
  return {
    **backend[1],
    "context_length": CONTEXT,
    "history_columns": history_columns,
    "pending_rows": pending_rows,
  }


def _margin(
  history_columns: int, pending_rows: int = 0, backend: Backend = AR
) -> ConditionalMargin:
  return create_backend(
    backend[0],
    transform="identity",
    quantile_table_config=QuantileTableConfig(smoothing=0),
    eps=1e-6,
    device="cpu",
    batch_size=7,
    backend_kwargs=_kwargs(history_columns, pending_rows, backend),
  )


def _controls(
  history_columns: int, pending_rows: int = 0, backend: Backend = AR
) -> FitControlsRosenblattBicop:
  return FitControlsRosenblattBicop(
    backend=backend[0],
    backend_kwargs=_kwargs(history_columns, pending_rows, backend),
    feature_transform="logit",
    quantile_table_config=QuantileTableConfig(smoothing=0),
    device="cpu",
    batch_size=5,
  )


def _mixed_structure(d: int = 5) -> pv.RVineStructure:
  """A structure whose first tree is neither a star nor a path.

  At ``d = 4`` every structure is a C- or a D-vine, so a structure that is
  neither needs five variables: a first tree whose largest degree is 3.
  """
  for seed in range(100):
    structure = pv.RVineStructure.sample(d, natural_order=False, seeds=[seed])
    order = list(structure.order)
    degree = [0] * d
    for edge in range(d - 1):
      degree[order[edge] - 1] += 1
      degree[int(structure.struct_array(0, edge, False)) - 1] += 1
    if max(degree) == 3:
      return structure
  raise AssertionError("no mixed structure among the first seeds")


def _copula(
  decomposition: Decomposition, d: int
) -> RosenblattChaincop | RosenblattVinecop:
  if decomposition == "chain":
    return RosenblattChaincop(list(range(d, 0, -1)), device="cpu")
  structure = (
    _mixed_structure(d)
    if d == 5
    else pv.RVineStructure.sample(d, natural_order=False, seeds=[1])
  )
  return RosenblattVinecop(None, structure, device="cpu")


def _fit(
  decomposition: Decomposition,
  y: torch.Tensor,
  x: torch.Tensor,
  *,
  pending_rows: int = 0,
  backend: Backend = AR,
) -> RosenblattDist:
  d = y.shape[1]
  history = x.shape[1] - 1
  dist = RosenblattDist(
    _copula(decomposition, d),
    [_margin(history, pending_rows, backend) for _ in range(d)],
  )
  return dist.fit(y, _controls(history, pending_rows, backend), x=x)


def _margins(dist: RosenblattDist) -> list[ConditionalMargin]:
  """The distribution's margins, which these tests build as backends."""
  return [cast("ConditionalMargin", m) for m in dist.margins]


def _forecasters(dist: RosenblattDist) -> list[OneStepMargin]:
  """Every one-step forecaster of a distribution, in a fixed order."""
  out: list[object] = list(dist.margins)
  copula = dist.copula
  if isinstance(copula, RosenblattChaincop):
    out += copula.factors_
  else:
    for row in copula.pair_copulas:
      for pair in row:
        out += [pair.v_given_ux_, pair.u_given_vx_]
  assert all(isinstance(m, OneStepMargin) for m in out)
  return [m for m in out if isinstance(m, OneStepMargin)]


def _zero_history(x: torch.Tensor) -> torch.Tensor:
  query = x.clone()
  query[:, 1:] = 0
  return query


@pytest.mark.parametrize(
  ("decomposition", "name"),
  [
    ("chain", "test_no_look_ahead_at_every_chain_factor"),
    ("vine", "test_no_look_ahead_at_every_vine_edge"),
  ],
)
def test_no_look_ahead_at_every_level(
  decomposition: Decomposition, name: str, one_step_backend: Backend
) -> None:
  """No regression may read row ``s``'s responses, or later ones, at ``s``.

  ``test_no_look_ahead_at_every_chain_factor`` and
  ``test_no_look_ahead_at_every_vine_edge``. Every response from row ``s`` on
  is perturbed. At every margin, chain factor and pair direction, the
  pseudo-observation and log density of each earlier row must not move; at
  row ``s`` the value must be the original fit's forecast of row ``s``
  evaluated at the perturbed row's own response and features. A forecaster
  that had row ``s``'s response in its context, or any later row, would
  fail one or the other, at that level or at any level above it.

  The known covariate is perturbed from row ``s`` on as well. Through the
  TS-ICL adapter, whose horizon runs past the forecast step, a horizon that
  carried a later row's known covariate rather than the query's own would
  move an earlier row, or row ``s`` itself.
  """
  del name
  d = 3
  y, x = _series(50, d, gaps=(14,))
  s = 31
  before = _forecasters(_fit(decomposition, y, x, backend=one_step_backend))
  noise = torch.randn(len(y) - s, d, generator=torch.Generator().manual_seed(5))
  y2, x2 = y.clone(), x.clone()
  y2[s:] += noise.to(y)
  x2[s:, 1:] = y2[s:]
  x2[s:, 0] -= 2.0
  after = _forecasters(_fit(decomposition, y2, x2, backend=one_step_backend))
  assert len(before) == len(after)
  for old, new in zip(before, after, strict=True):
    for read in (OneStepMargin.fitted_cdf, OneStepMargin.fitted_logpdf):
      torch.testing.assert_close(
        read(new)[:s], read(old)[:s], equal_nan=True, rtol=0, atol=1e-12
      )
    assert new._fit_rows is not None
    features, responses, _, _ = new._fit_rows
    with forecast_at([s]):
      pit = old.cdf(responses[s : s + 1], x=features[s : s + 1])
    torch.testing.assert_close(new.fitted_cdf()[s : s + 1], pit)
    assert math.isfinite(float(pit))


def _edge_inputs(
  vine: RosenblattVinecop,
  u: torch.Tensor,
  x: torch.Tensor,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
  """Each edge's arguments at ``u``, through the fitted vine's own cascade.

  The fit engine's cascade with every pair already fitted: each edge receives
  its two arguments and its conditioning matrix, evaluated from the trees
  below, and the h-functions are the pairs' predictions at the step after
  their series.
  """
  seen: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

  def lookup(
    tree: int, edge: int, u_e: torch.Tensor, x_e: torch.Tensor | None = None
  ) -> RosenblattBicop:
    assert x_e is not None
    seen[tree, edge] = (u_e, x_e)
    return vine.get_pair_copula(tree, edge)

  RosenblattVinecop(None, vine.structure, device="cpu").fit(
    u, x=x, fit_edge=lookup
  )
  return seen


@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_prequential_series_match_refit_at_each_origin(
  decomposition: Decomposition, one_step_backend: Backend
) -> None:
  """One fit must give what a refit at every origin gives, row by row.

  The reference fits the whole distribution on the rows before ``s`` and
  predicts row ``s`` as the step after its series. Its conditional PITs --
  each chain factor's, or each vine edge's two h-functions -- and its joint
  log density at row ``s`` must equal the one fit's prequential values,
  pending rows included. A prequential pass that let a later row, or a
  pseudo-observation computed in sample, into any level would differ.
  The prefix has no row after ``s - 1``, so through the TS-ICL adapter a
  horizon read from the rows after ``s`` would differ too.
  """
  d = 3
  y, x = _series(45, d, gaps=(12, 13))
  full = _fit(decomposition, y, x, pending_rows=1, backend=one_step_backend)
  joint = full.fitted_logpdf()
  for s in (26, 33, 44):
    prefix = _fit(
      decomposition, y[:s], x[:s], pending_rows=1, backend=one_step_backend
    )
    query = _zero_history(x[s : s + 1])
    torch.testing.assert_close(
      prefix.logpdf(y[s : s + 1], x=query), joint[s : s + 1]
    )
    u = torch.stack(
      [m.cdf(y[s : s + 1, j], x=query) for j, m in enumerate(_margins(prefix))],
      dim=1,
    ).clamp(1e-10, 1 - 1e-10)
    if decomposition == "chain":
      transform = prefix.copula.rosenblatt(u, x=query)
      for k, factor in enumerate(full.copula.factors_, start=1):
        col = full.copula.order[k] - 1
        torch.testing.assert_close(
          transform[:, col], factor.fitted_cdf()[s : s + 1]
        )
      continue
    inputs = _edge_inputs(prefix.copula, u, query)
    for (tree, edge), (u_e, x_e) in inputs.items():
      pair = full.copula.get_pair_copula(tree, edge)
      before = prefix.copula.get_pair_copula(tree, edge)
      torch.testing.assert_close(
        before.hfunc1(u_e, x=x_e), pair.fitted_hfunc1()[s : s + 1]
      )
      torch.testing.assert_close(
        before.hfunc2(u_e, x=x_e), pair.fitted_hfunc2()[s : s + 1]
      )


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize(
  ("decomposition", "d"), [("chain", 4), ("vine", 4), ("vine", 5)]
)
def test_one_step_forecasts_are_finite(
  decomposition: Decomposition, d: int
) -> None:
  """A fitted series must give finite one-step densities and draws at T + 1.

  The five-variable vine is neither a C- nor a D-vine, so the cascade reaches
  edges whose conditioning sets no fixed root explains.
  """
  y, x = _series(40, d, gaps=(9,))
  dist = _fit(decomposition, y, x)
  query = _zero_history(x[-1:]).expand(6, -1)
  scenarios = y[-1:].expand(6, -1) + torch.linspace(-1, 1, 6)[:, None]
  assert dist.logpdf(scenarios, x=query).isfinite().all()
  draws = dist.sample(6, x=query, seeds=[3])
  assert draws.shape == (6, d)
  assert draws.isfinite().all()
  logs = dist.fitted_logpdf()
  assert logs[-10:].isfinite().all()


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_history_columns_stay_trailing_at_every_edge_and_factor(
  decomposition: Decomposition,
) -> None:
  """Past-only covariates must be the last features of every regression.

  A pair direction conditions on its copula score and, under the
  non-simplified context, the scores of its conditioning set, both placed
  before ``x``; a chain factor on the earlier scores. Were any placed after,
  a forecaster would zero a known score at the query and read a past-only
  value as known.
  """
  y, x = _series(30, 4, gaps=(7,))
  history = x.shape[1] - 1
  for margin in _forecasters(_fit(decomposition, y, x)):
    assert margin._fit_rows is not None
    features = margin._fit_rows[0]
    assert features.shape[1] >= x.shape[1]
    torch.testing.assert_close(features[:, -history:], x[:, 1:], equal_nan=True)


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_gap_and_warm_up_rows_stay_missing(
  decomposition: Decomposition,
) -> None:
  """Rows with no forecast must stay NaN up the levels, never be filled.

  A gap row has no response; a warm-up row has fewer than two in its window.
  Each level adds its own warm-up above the one below, so the copula's
  values start later than the margins', and a gap is missing at every level.
  """
  y, x = _series(40, 3, gaps=(20,))
  dist = _fit(decomposition, y, x)
  margins = torch.stack([m.fitted_cdf() for m in _margins(dist)], dim=1)
  assert margins[[0, 1, 20]].isnan().all()
  assert margins[2:20].isfinite().all()
  joint = dist.fitted_logpdf()
  assert joint[[0, 1, 2, 3, 20]].isnan().all()
  assert joint[-10:].isfinite().all()
  if decomposition == "vine":
    pair = dist.copula.get_pair_copula(1, 0)
    assert pair.fitted_hfunc1()[[0, 1, 2, 3, 4, 5, 20]].isnan().all()


@pytest.mark.usefixtures("register_hermetic_backends")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
@pytest.mark.parametrize("column", [0, 1, 2])
def test_tabular_backend_refuses_gap_rows(
  decomposition: Decomposition, column: int
) -> None:
  """A tabular backend must refuse a row with a missing value, in any column.

  Column 2 is the chain's first variable, which no factor regresses: it is
  only ever a feature, so unless the whole row became a gap, a tabular
  backend would be handed a NaN feature rather than a missing response.
  """
  u = torch.rand(20, 3, generator=torch.Generator().manual_seed(0)).double()
  u[4, column] = math.nan
  copula = _copula(decomposition, 3)
  controls = FitControlsRosenblattBicop(backend="normal-quantile", device="cpu")
  with pytest.raises(ValueError, match="observed responses"):
    copula.fit(u.clamp(0.01, 0.99), controls)


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_forecasts_at_fitted_rows_reproduce_the_fitted_log_density(
  decomposition: Decomposition,
) -> None:
  """A density evaluated at fitted rows must be their prequential density.

  Inside ``forecast_at``, query row ``i`` is the forecast of fitted row
  ``rows[i]``; at that row's own observation and covariates, the joint
  density must be :meth:`RosenblattDist.fitted_logpdf`, which is how a test
  period is scored and sampled from one fit.
  """
  y, x = _series(40, 3, gaps=(17,))
  dist = _fit(decomposition, y, x, pending_rows=1)
  rows = [25, 30, 30, 39]
  with forecast_at(rows):
    logs = dist.logpdf(y[rows], x=x[rows])
  torch.testing.assert_close(logs, dist.fitted_logpdf()[rows])


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_draws_at_many_origins(decomposition: Decomposition) -> None:
  """Draws at the step after the series must not depend on how they are asked.

  Row ``n`` under ``forecast_at`` is the step after the series, so its draws
  must equal the plain draws with the same seed; a mixture's draws at
  several fitted rows must each come from that row's own forecast.
  """
  y, x = _series(40, 3)
  n = len(y)
  dist = _fit(decomposition, y, x)
  query = _zero_history(x[-1:]).expand(8, -1)
  plain = dist.sample(8, x=query, seeds=[4])
  with forecast_at([n] * 8):
    moved = dist.sample(8, x=x[-1:].expand(8, -1), seeds=[4])
  torch.testing.assert_close(moved, plain)

  u = RosenblattDist.fitted_copula_data(dist.margins, y, x=x)
  mixture = RosenblattMixture(d=3, decomposition=decomposition, k=3, seed=1)
  mixture.fit(u, _controls(x.shape[1] - 1), x=x)
  rows = torch.tensor([20, 30, 39]).repeat_interleave(50)
  with forecast_at(rows):
    draws = mixture.sample(len(rows), x=x[rows], seeds=[2])
  assert draws.shape == (150, 3)
  assert ((draws > 0) & (draws < 1)).all()
  logs = mixture.fitted_logpdf()
  members = torch.stack([m.fitted_logpdf() for m in mixture.members])
  torch.testing.assert_close(
    logs, torch.logsumexp(members, 0) - math.log(3), equal_nan=True
  )


@pytest.mark.usefixtures("register_ar_forecaster")
def test_pending_rows_are_gaps_in_every_window() -> None:
  """A response not yet verified must not reach the forecast that follows.

  With one pending row, row ``s`` is forecast as if row ``s - 1`` were a
  gap: its response and its features alike.
  """
  y, x = _series(30, 1)
  y, x = y[:, 0], x[:, :1]
  pending = _margin(0, pending_rows=1).fit(y, x=x)
  for s in (6, 15, 29):
    hidden_y, hidden_x = y[:s].clone(), x[:s].clone()
    hidden_y[-1] = math.nan
    hidden_x[-1] = math.nan
    reference = _margin(0).fit(hidden_y, x=hidden_x)
    torch.testing.assert_close(
      pending.fitted_cdf()[s : s + 1],
      reference.cdf(y[s : s + 1], x=x[s : s + 1]),
    )
    torch.testing.assert_close(
      pending.fitted_logpdf()[s : s + 1],
      reference.pdf(y[s : s + 1], x=x[s : s + 1]).log(),
    )


@pytest.mark.usefixtures("register_ar_forecaster")
def test_min_history_withholds_thin_windows() -> None:
  """A row whose window holds too few responses must have no forecast."""
  y, x = _series(30, 1)
  margin = create_backend(
    "ar-forecaster",
    transform="identity",
    quantile_table_config=QuantileTableConfig(),
    eps=1e-6,
    device="cpu",
    batch_size=None,
    backend_kwargs={"context_length": 8, "min_history": 5},
  ).fit(y[:, 0], x=x[:, :1])
  pits = margin.fitted_cdf()
  assert pits[:5].isnan().all()
  assert pits[5:].isfinite().all()
  with pytest.raises(ValueError, match="min_history"), forecast_at([3]):
    margin.cdf(y[3:4, 0], x=x[3:4, :1])


@pytest.mark.usefixtures("register_hermetic_backends")
def test_tabular_fitted_logpdf_is_read_off_the_fitted_cdf_tables() -> None:
  """An i.i.d. margin's held-out log density must come from its PIT tables.

  With one fold every row is read in sample, so both must equal the plain
  ``cdf`` and ``log pdf`` at the fitted rows.
  """
  y = torch.rand(30, generator=torch.Generator().manual_seed(1)).double()
  margin = create_backend(
    "normal-quantile",
    transform="logit",
    quantile_table_config=QuantileTableConfig(),
    eps=1e-6,
    device="cpu",
    batch_size=None,
    pit_folds=1,
  ).fit(y)
  torch.testing.assert_close(margin.fitted_cdf(), margin.cdf(y))
  torch.testing.assert_close(margin.fitted_logpdf(), margin.pdf(y).log())


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_margins_with_different_warm_ups_share_one_series_of_gaps(
  decomposition: Decomposition,
) -> None:
  """Rows where any margin is warming up must be gaps for the whole copula.

  The margins wait for 2, 4 and 6 observed responses. Were a row kept where
  only some columns had a value, a regression would read a NaN feature at
  an observed response; instead the copula's first value comes after the
  latest margin's.
  """
  y, x = _series(40, 3)
  margins = [
    create_backend(
      "ar-forecaster",
      transform="identity",
      quantile_table_config=QuantileTableConfig(smoothing=0),
      eps=1e-6,
      device="cpu",
      batch_size=7,
      backend_kwargs={**_kwargs(3), "min_history": m},
    )
    for m in (2, 4, 6)
  ]
  dist = RosenblattDist(_copula(decomposition, 3), margins).fit(
    y, _controls(3), x=x
  )
  u = RosenblattDist.fitted_copula_data(dist.margins, y, x=x)
  assert u[:6].isnan().all()
  assert u[6:].isfinite().all()
  joint = dist.fitted_logpdf()
  assert joint[:8].isnan().all()
  assert joint[-10:].isfinite().all()


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("pit_folds", [1, 3])
def test_one_step_margin_refuses_other_fold_counts(pit_folds: int) -> None:
  """A forecaster must not accept a fold count it would not honor.

  Its fitted rows are always read prequentially; accepting ``pit_folds=1``
  would promise in-sample transforms and deliver one-step-ahead ones.
  """
  with pytest.raises(ValueError, match="pit_folds"):
    create_backend(
      "ar-forecaster",
      transform="identity",
      quantile_table_config=QuantileTableConfig(),
      eps=1e-6,
      device="cpu",
      batch_size=None,
      pit_folds=pit_folds,
      backend_kwargs=_kwargs(0),
    )
  controls = FitControlsRosenblattBicop(
    backend="ar-forecaster",
    backend_kwargs=_kwargs(0),
    device="cpu",
    pit_folds=pit_folds,
  )
  u = torch.rand(20, 2, generator=torch.Generator().manual_seed(0)).double()
  with pytest.raises(ValueError, match="pit_folds"):
    RosenblattBicop().fit(u, controls)


@pytest.mark.usefixtures("register_ar_forecaster")
def test_one_direction_density_of_a_series_is_normalized() -> None:
  """A chronological vine's fitted directions must give a normalized density.

  The forecasting output reads each edge's two directions off the
  prequential pass of the fit, at the pseudo-observations the fit read.
  They must be the directions a query at the same fitted rows evaluates,
  their average must be
  :meth:`RosenblattVinecop.fitted_pair_average_logpdf` bit for bit, so the
  averaged vine of a cell scored with the output pairs with one scored
  without it, and at one forecast row the product of the sampler's
  directions must integrate to one where the average does not. A product
  read off other rows, other inputs, or the other direction of an edge
  would fail one of the three.
  """
  y, x = _series(60, 3)
  known = x[:, :1]
  u = torch.special.ndtr((y - y.mean(0)) / y.std(0))
  controls = _controls(0)
  vine = RosenblattVinecop(None, pv.RVineStructure.from_order([1, 2, 3]))
  vine.fit(u, controls, x=known)
  averaged, v_given_u, u_given_v = vine.fitted_logpdf_by_direction()
  torch.testing.assert_close(
    averaged,
    vine.fitted_pair_average_logpdf(),
    rtol=0.0,
    atol=0.0,
    equal_nan=True,
  )
  rows = [40, 47, 59]
  with forecast_at(rows):
    _, at_v, at_u = vine.logpdf_by_direction(u[rows], x=known[rows])
  torch.testing.assert_close(at_v, v_given_u[:, rows])
  torch.testing.assert_close(at_u, u_given_v[:, rows])
  # The directions disagree, so the mass below can tell them apart.
  assert (v_given_u[:, rows] - u_given_v[:, rows]).abs().max() > 0.1
  m, limit = 40, 6.0
  step = 2.0 * limit / m
  axis = -limit + step * (torch.arange(m, dtype=torch.float64) + 0.5)
  z = torch.cartesian_prod(axis, axis, axis)
  log_weight = (
    -0.5 * (z * z).sum(dim=1)
    - 1.5 * math.log(2.0 * math.pi)
    + 3 * math.log(step)
  )
  at = [rows[1]] * z.shape[0]
  with forecast_at(at):
    mean, _, sampled = vine.logpdf_by_direction(
      torch.special.ndtr(z), x=known[at]
    )
  sampler = torch.exp(sampled.sum(dim=0) + log_weight).sum().item()
  average = torch.exp(mean + log_weight).sum().item()
  assert sampler == pytest.approx(1.0, abs=2e-3)
  assert abs(average - 1.0) > 0.01
