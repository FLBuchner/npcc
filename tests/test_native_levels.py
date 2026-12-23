"""A read-out from a subset of a backend's native quantile levels.

:class:`~tests.conftest.ARForecaster` predicts on TS-ICL's 99 native levels,
0.01 to 0.99, so it stands in for every backend with a quantile head: thinned
to Timestral's 21 or to TimesFM's nine, its table must be the one built from
those columns alone, wherever it is read.
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import pyvinecopulib as pv
import torch

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattVinecop,
  forecast_at,
)
from npcc.core._quantile_table import QuantileTable
from npcc.core._transform import resolve_transform
from npcc.core.backends._history import OneStepMargin
from tests.conftest import ARForecaster, NormalQuantileBackend

#: The forecaster's native grid, TS-ICL's.
NATIVE = tuple(i / 100 for i in range(1, 100))
#: Timestral's 21 levels, all on that grid.
TIMESTRAL = (0.01, *(i / 20 for i in range(1, 20)), 0.99)
#: TimesFM's nine levels, the grid every head shares.
TIMESFM = tuple(i / 10 for i in range(1, 10))
CONTEXT = 8


def _series(
  n: int = 40, d: int = 1, *, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
  """A VAR(1) response, ``(n, d)``, and one known covariate, ``(n, 1)``."""
  gen = torch.Generator().manual_seed(seed)
  known = torch.randn(n, 1, generator=gen, dtype=torch.float64)
  noise = torch.randn(n, d, generator=gen, dtype=torch.float64)
  y = torch.empty(n, d, dtype=torch.float64)
  y[0] = noise[0]
  for t in range(1, n):
    y[t] = 0.6 * y[t - 1] + 0.5 * known[t] + noise[t]
  return y, known


def _forecaster(
  levels: tuple[float, ...] | None = None, *, smoothing: float = 0.65
) -> ARForecaster:
  return ARForecaster(
    context_length=CONTEXT,
    transform="identity",
    quantile_table_config=QuantileTableConfig(
      smoothing=smoothing, native_levels=levels
    ),
    device="cpu",
  )


def _fitted(levels: tuple[float, ...] | None = None) -> ARForecaster:
  y, x = _series()
  return _forecaster(levels).fit(y[:, 0], x=x)


def _by_hand(
  margin: OneStepMargin,
  quantiles: torch.Tensor,
  levels: tuple[float, ...],
  *,
  fresh_smoother: bool = False,
) -> QuantileTable:
  """The table built directly from the native columns at ``levels``.

  With ``fresh_smoother`` the levels carry a gradient, which makes
  :class:`QuantileTable` build its smoothing matrix anew instead of reading
  the cached one.
  """
  columns = [round(100 * level) - 1 for level in levels]
  grid = torch.tensor(NATIVE, dtype=torch.float64)[columns]
  cfg = margin.quantile_table_config
  return QuantileTable(
    quantiles[:, columns],
    limit=cfg.normal_limit,
    levels=grid.requires_grad_(fresh_smoother),
    transform=resolve_transform("identity"),
    eps=margin.eps,
    smoothing=cfg.smoothing,
    min_slope=cfg.min_slope,
  )


def _fitted_rows(margin: OneStepMargin) -> torch.Tensor:
  """The rows with a prequential value: all but the two warm-up rows."""
  return torch.arange(2, len(margin._target))


def _native_quantiles(
  margin: ARForecaster, rows: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
  """All 99 native quantiles, at ``T + 1`` or at fitted rows, and the queries.

  At ``T + 1`` the queries are three scenarios of the known covariate; at
  fitted rows, the rows' own features.
  """
  if rows is None:
    query = torch.tensor([[-1.0], [0.0], [0.8]], dtype=torch.float64)
    native = torch.tensor(NATIVE, dtype=torch.float64)
    return margin._predict_quantiles(query, native), query
  query = margin._history[rows]
  return margin._forecast_rows(rows, query, margin.batch_size), query


def test_unset_subset_reads_every_native_level_unchanged() -> None:
  """``native_levels=None`` must leave the read-out exactly as it was.

  Every result computed so far read the whole native grid, so an unset
  subset must read all 99 columns, in order and unaltered, at the step after
  the series and at the fitted rows alike. A default that dropped, reordered
  or re-smoothed a column would move every number already reported.
  """
  margin = _fitted()
  quantiles, query = _native_quantiles(margin)
  table = margin._predict_quantile_table(query)
  assert torch.equal(table.knots, _by_hand(margin, quantiles, NATIVE).knots)

  rows = _fitted_rows(margin)
  quantiles, _ = _native_quantiles(margin, rows)
  responses = margin._target[rows, None]
  expected = _by_hand(margin, quantiles, NATIVE)
  assert torch.equal(
    margin.fitted_cdf()[rows], expected.cdf(responses).squeeze(1)
  )
  assert torch.equal(
    margin.fitted_logpdf()[rows], expected.pdf(responses).squeeze(1).log()
  )


def test_a_subset_of_every_native_level_is_the_unset_read_out() -> None:
  """Naming the whole native grid must read exactly what ``None`` reads.

  A subset is a selection of columns and nothing else; if naming all 99
  levels changed a number -- through a different smoothing matrix, a
  re-sorted grid, or levels taken from the request instead of the model --
  thinning would confound the grid with the read-out.
  """
  unset, full = _fitted(), _fitted(NATIVE)
  for read in (OneStepMargin.fitted_cdf, OneStepMargin.fitted_logpdf):
    torch.testing.assert_close(
      read(full), read(unset), rtol=0, atol=0, equal_nan=True
    )
  _, query = _native_quantiles(unset)
  probe = torch.tensor([-1.5, 0.2, 2.5], dtype=torch.float64)
  assert torch.equal(full.pdf(probe, x=query), unset.pdf(probe, x=query))
  with forecast_at([20, 33]):
    rows = unset._history[[20, 33]]
    assert torch.equal(
      full.cdf(probe[:2], x=rows), unset.cdf(probe[:2], x=rows)
    )


@pytest.mark.parametrize(
  "levels", [TIMESTRAL, TIMESFM, (0.03, 0.5, 0.97)], ids=["21", "9", "3"]
)
def test_a_subset_reads_only_its_own_columns(
  levels: tuple[float, ...],
) -> None:
  """Every read-out must be the table built from the kept columns alone.

  There are three: prediction at the step after the series, the prequential
  pseudo-observations and log densities of the fitted rows, and the
  forecasts at fitted rows under ``forecast_at``. A read-out that bypassed
  the subset would compare a backend's full head against another's thinned
  one.
  """
  margin = _fitted(levels)
  quantiles, query = _native_quantiles(margin)
  table = margin._predict_quantile_table(query)
  assert torch.equal(table.knots, _by_hand(margin, quantiles, levels).knots)

  rows = _fitted_rows(margin)
  quantiles, features = _native_quantiles(margin, rows)
  responses = margin._target[rows, None]
  expected = _by_hand(margin, quantiles, levels)
  assert torch.equal(
    margin.fitted_cdf()[rows], expected.cdf(responses).squeeze(1)
  )
  assert torch.equal(
    margin.fitted_logpdf()[rows], expected.pdf(responses).squeeze(1).log()
  )

  picked = [5, 17, 30]
  with forecast_at(rows[picked]):
    table = margin._predict_quantile_table(features[picked])
  assert torch.equal(
    table.knots, _by_hand(margin, quantiles[picked], levels).knots
  )


def test_a_subset_is_smoothed_with_its_own_matrix() -> None:
  """A subset must be smoothed on its own levels, not on a cached grid's.

  The smoothing matrix of a native grid is cached on its levels. Two
  subsets of the same size read one after the other must each match a
  matrix built afresh for their own levels; a cache keyed on the size, or on
  the full grid, would smooth the second with the first's.
  """
  margin = _fitted(TIMESFM)
  quantiles, query = _native_quantiles(margin)
  other = (0.02, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.98)
  for levels in (TIMESFM, other):
    margin.quantile_table_config = QuantileTableConfig(native_levels=levels)
    table = margin._predict_quantile_table(query)
    expected = _by_hand(margin, quantiles, levels, fresh_smoother=True)
    torch.testing.assert_close(table.knots, expected.knots.detach())


def test_changing_the_subset_after_a_fit_reads_afresh() -> None:
  """A changed subset must not be answered from a table cached before it.

  The last table predicted and the prequential readings are both kept with
  the configuration they were read under. Comparing anything less than the
  whole configuration would return the 99-level answers after the subset
  changed to nine.
  """
  margin = _fitted()
  _, query = _native_quantiles(margin)
  probe = torch.tensor([-1.5, 0.2, 2.5], dtype=torch.float64)
  before = (margin.fitted_cdf(), margin.pdf(probe, x=query))

  margin.quantile_table_config = QuantileTableConfig(native_levels=TIMESFM)
  fresh = _fitted(TIMESFM)
  after = (margin.fitted_cdf(), margin.pdf(probe, x=query))
  expected = (fresh.fitted_cdf(), fresh.pdf(probe, x=query))
  for old, new, want in zip(before, after, expected, strict=True):
    torch.testing.assert_close(new, want, rtol=0, atol=0, equal_nan=True)
    # Inside 0.1 to 0.9 both grids read this normal forecast exactly, so
    # the answers differ only at the responses in its tails.
    assert not torch.allclose(new, old, equal_nan=True)


def test_a_level_within_the_tolerance_selects_its_native_level() -> None:
  """A request within ``1e-6`` of a native level must read that level.

  A level written as a sum or read from a file seldom equals the model's
  own float, so an exact match would refuse a level that is on the grid.
  The kept level is the model's, so both requests read the same table.
  """
  near = (0.1 + 1e-9, 0.5, 0.9 - 1e-9)
  for read in (OneStepMargin.fitted_cdf, OneStepMargin.fitted_logpdf):
    torch.testing.assert_close(
      read(_fitted(near)),
      read(_fitted((0.1, 0.5, 0.9))),
      rtol=0,
      atol=0,
      equal_nan=True,
    )


def test_a_level_off_the_native_grid_is_refused() -> None:
  """A level the model does not predict must be refused, not approximated.

  Off the grid there is no column to keep: reading the nearest one would
  report a grid the model was never read on. The refusal comes before the
  fit, and again at any read-out if the subset is changed afterwards.
  """
  y, x = _series()
  message = (
    r"native_levels must be levels of ARForecaster's native grid, to within "
    r"1e-06; got \[0\.115\]"
  )
  with pytest.raises(ValueError, match=message):
    _forecaster((0.1, 0.115, 0.9)).fit(y[:, 0], x=x)

  margin = _fitted()
  margin.quantile_table_config = QuantileTableConfig(
    native_levels=(0.1, 0.115, 0.9)
  )
  with pytest.raises(ValueError, match=message):
    margin.fitted_cdf()


@pytest.mark.parametrize(
  ("levels", "message"),
  [
    ((0.5,), "at least two levels"),
    ((), "at least two levels"),
    ((0.9, 0.1), "strictly increasing inside"),
    ((0.1, 0.1, 0.5), "strictly increasing inside"),
    ((0.0, 0.5), "strictly increasing inside"),
    ((0.5, 1.0), "strictly increasing inside"),
    ((math.nan, 0.5), "strictly increasing inside"),
  ],
)
def test_a_malformed_subset_is_refused(
  levels: tuple[float, ...], message: str
) -> None:
  """A subset no table can be read from must be refused at configuration.

  A single level has no slope, and unsorted, repeated or boundary levels no
  strictly increasing normal scores; each would fail deep inside the table
  instead of naming the setting.
  """
  with pytest.raises(ValueError, match=f"native_levels must .*{message}"):
    QuantileTableConfig(native_levels=levels)


def test_a_backend_without_a_native_head_refuses_a_subset() -> None:
  """A tabular backend must refuse ``native_levels`` rather than ignore it.

  Its levels are the normal grid of ``n_quantiles``, with no native grid to
  thin; ignoring the subset would report a read-out on levels it never had.
  """
  u = torch.linspace(0.05, 0.95, 30, dtype=torch.float64)
  message = "NormalQuantileBackend must have a native quantile head"
  subset = QuantileTableConfig(native_levels=TIMESFM)
  with pytest.raises(ValueError, match=message):
    NormalQuantileBackend(quantile_table_config=subset, device="cpu").fit(u)

  margin = NormalQuantileBackend(device="cpu").fit(u)
  margin.quantile_table_config = subset
  with pytest.raises(ValueError, match=message):
    margin.cdf(u)


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_a_subset_reaches_every_margin_factor_and_pair_direction(
  decomposition: Literal["chain", "vine"], monkeypatch: pytest.MonkeyPatch
) -> None:
  """Every regression of a fit must read the subset its controls carry.

  Pair copulas and chain factors build their own forecasters from the
  controls, so a setting that stopped at the margins would compare thinned
  margins on top of a copula read on the full grid. Every table read during
  the fit and after it -- the prequential readings of each margin, chain
  factor and pair direction, and their forecasts -- is checked against the
  table built from the subset's columns alone.
  """
  d = 3
  y, x = _series(40, d)
  subset = QuantileTableConfig(smoothing=0, native_levels=TIMESFM)
  columns = [round(100 * level) - 1 for level in TIMESFM]
  read_by: set[int] = set()
  reconstruct = ConditionalMargin._reconstruct

  def spy(
    self: ConditionalMargin, table: torch.Tensor, levels: torch.Tensor | None
  ) -> QuantileTable:
    out = reconstruct(self, table, levels)
    assert levels is not None
    assert table.shape[1] == len(NATIVE)
    expected = QuantileTable(
      table[:, columns],
      limit=subset.normal_limit,
      levels=levels[columns],
      transform=resolve_transform("identity"),
      eps=self.eps,
      smoothing=subset.smoothing,
      min_slope=subset.min_slope,
    )
    assert torch.equal(out.knots, expected.knots)
    read_by.add(id(self))
    return out

  monkeypatch.setattr(ConditionalMargin, "_reconstruct", spy)
  margins = [
    ARForecaster(
      context_length=CONTEXT,
      transform="identity",
      quantile_table_config=subset,
      device="cpu",
    )
    for _ in range(d)
  ]
  copula = (
    RosenblattChaincop(list(range(d, 0, -1)), device="cpu")
    if decomposition == "chain"
    else RosenblattVinecop(
      None,
      pv.RVineStructure.sample(d, natural_order=False, seeds=[1]),
      device="cpu",
    )
  )
  controls = FitControlsRosenblattBicop(
    backend="ar-forecaster",
    backend_kwargs={"context_length": CONTEXT},
    feature_transform="logit",
    quantile_table_config=subset,
    device="cpu",
    batch_size=5,
  )
  dist = RosenblattDist(copula, margins).fit(y, controls, x=x)
  assert dist.fitted_logpdf()[-10:].isfinite().all()

  forecasters: list[object] = list(dist.margins)
  if isinstance(copula, RosenblattChaincop):
    forecasters += copula.factors_
  else:
    for row in copula.pair_copulas:
      for pair in row:
        forecasters += [pair.v_given_ux_, pair.u_given_vx_]
  regressions = d * (d - 1) if decomposition == "vine" else d - 1
  assert len(forecasters) == d + regressions
  s = 30
  for margin in forecasters:
    assert isinstance(margin, OneStepMargin)
    assert margin.quantile_table_config == subset
    # Read through the spy, whether computed now or during the fit.
    assert margin.fitted_cdf()[-10:].isfinite().all()
    assert margin._prequential is not None
    assert margin._fit_rows is not None
    features = margin._fit_rows[0]
    with forecast_at([s]):
      table = margin._predict_quantile_table(features[s : s + 1])
    assert table.knots.shape == (1, len(TIMESFM))
  assert read_by == {id(margin) for margin in forecasters}


def _kl_to_the_normal(
  levels: tuple[float, ...] | None, mean: float, scale: float
) -> float:
  """KL divergence from ``Normal(mean, scale)`` to its table on ``levels``.

  The table is the normal's 99 native quantiles, read through a forecaster's
  read-out with ``levels`` kept, all 99 for ``None``, and the default
  smoothing.
  """
  native = torch.tensor(NATIVE, dtype=torch.float64)
  quantiles = (mean + scale * torch.special.ndtri(native)).unsqueeze(0)
  table = _forecaster(levels)._reconstruct(quantiles, native)
  y = mean + scale * torch.linspace(-40, 40, 400_001, dtype=torch.float64)
  pdf = table.pdf(y.unsqueeze(0)).squeeze(0)
  assert float(torch.trapezoid(pdf, y)) == pytest.approx(1.0, abs=1e-6)
  log_truth = -0.5 * ((y - mean) / scale) ** 2 - math.log(
    scale * math.sqrt(2 * math.pi)
  )
  return float(torch.trapezoid(log_truth.exp() * (log_truth - pdf.log()), y))


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_thinning_keeps_the_read_out_close_to_a_normal(scale: float) -> None:
  """Thinned from 99 to 21 to nine levels, a normal must still read as one.

  The study compares heads on a common grid, which is only fair if the
  thinned read-out stays a good distribution. Inside the kept levels a normal
  is read exactly, so the whole loss comes from the tails: the 99 and 21
  grids share their outermost levels, 0.01 and 0.99, and lose the same,
  about 1.8e-4 nats; the nine, with 10% of mass beyond each end, about
  5.5e-3, the loss ``test_nine_native_levels_read_a_normal`` measures on
  TimesFM's own grid.
  """
  kl = [
    _kl_to_the_normal(levels, 0.7, scale)
    for levels in (None, TIMESTRAL, TIMESFM)
  ]
  assert 0.0 < kl[0] < 5e-4
  assert kl[1] == pytest.approx(kl[0], rel=1e-3)
  assert 10 * kl[0] < kl[2] < 0.01
