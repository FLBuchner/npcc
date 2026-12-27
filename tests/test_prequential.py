"""Prequential PITs of a one-step forecaster's fitted rows."""

from __future__ import annotations

import math

import pytest
import torch

from npcc import QuantileTableConfig, create_backend
from npcc.core.backends._history import OneStepMargin
from tests.conftest import ARForecaster, NormalQuantileBackend

PHI, BETA = ARForecaster.phi, ARForecaster.beta


#: A one-step forecaster's registry name and its extra ``backend_kwargs``.
Backend = tuple[str, dict[str, object]]

AR: Backend = ("ar-forecaster", {})


def _one_step(
  backend: Backend = AR,
  *,
  context_length: int = 8,
  batch_size: int = 16,
  history_columns: int = 1,
) -> OneStepMargin:
  margin = create_backend(
    backend[0],
    transform="identity",
    quantile_table_config=QuantileTableConfig(smoothing=0),
    eps=1e-6,
    device="cpu",
    batch_size=batch_size,
    backend_kwargs={
      **backend[1],
      "context_length": context_length,
      "history_columns": history_columns,
    },
  )
  assert isinstance(margin, OneStepMargin)
  return margin


def _forecaster(
  *, context_length: int = 8, batch_size: int = 16, history_columns: int = 1
) -> ARForecaster:
  margin = _one_step(
    context_length=context_length,
    batch_size=batch_size,
    history_columns=history_columns,
  )
  assert isinstance(margin, ARForecaster)
  return margin


def _series(n: int, seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
  """An AR(1) response with a known covariate, and a past-only feature."""
  gen = torch.Generator().manual_seed(seed)
  known = torch.randn(n, generator=gen, dtype=torch.float64)
  noise = torch.randn(n, generator=gen, dtype=torch.float64)
  y = torch.empty(n, dtype=torch.float64)
  y[0] = noise[0] / math.sqrt(1 - PHI**2)
  for t in range(1, n):
    y[t] = PHI * y[t - 1] + BETA * known[t] + noise[t]
  past = torch.randn(n, generator=gen, dtype=torch.float64)
  return y, torch.stack((known, past), dim=1)


def _with_gaps(y: torch.Tensor, x: torch.Tensor, rows: list[int]) -> None:
  y[rows] = math.nan
  x[rows] = math.nan


def _refit(
  y: torch.Tensor,
  x: torch.Tensor,
  s: int,
  history_columns: int = 1,
  context_length: int = 8,
  backend: Backend = AR,
) -> float:
  """Row ``s``'s PIT from a forecaster fitted on the rows before it alone."""
  margin = _one_step(
    backend, history_columns=history_columns, context_length=context_length
  ).fit(y[:s], x=x[:s])
  query = x[s : s + 1].clone()
  if history_columns:
    query[:, -1] = 0
  return float(margin.cdf(y[s : s + 1], x=query))


def test_no_look_ahead_matches_refit_on_each_prefix(
  one_step_backend: Backend,
) -> None:
  """A row's PIT must not read its own response or any later row.

  The reference refits on the rows before ``s`` and evaluates ``y_s`` at
  ``s``'s known covariate, which is the definition; a context that included
  row ``s`` or one after it would forecast a different distribution. Through
  the TS-ICL adapter, a horizon past the forecast step that read a later
  row's covariate would differ from the refit too, which has none.
  """
  y, x = _series(40)
  _with_gaps(y, x, [12, 25, 26])
  pits = _one_step(one_step_backend).fit(y, x=x).fitted_cdf()
  for s in range(40):
    if pits[s].isnan():
      continue
    reference = _refit(y, x, s, backend=one_step_backend)
    assert float(pits[s]) == pytest.approx(reference, abs=1e-12)
  assert pits.isfinite().sum() == 40 - 2 - 3


@pytest.mark.usefixtures("register_ar_forecaster")
def test_no_look_ahead_later_rows_do_not_move_earlier_pits() -> None:
  """Editing row ``s`` and after must leave every earlier PIT unchanged."""
  y, x = _series(30)
  before = _forecaster().fit(y, x=x).fitted_cdf()
  s = 17
  y[s:] += 5.0
  x[s + 1 :] -= 3.0
  after = _forecaster().fit(y, x=x).fitted_cdf()
  torch.testing.assert_close(after[:s], before[:s], equal_nan=True)
  assert not torch.isclose(after[s], before[s])


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_batch_size_is_invisible(batch_size: int) -> None:
  """Batching must group windows so no PIT depends on its batch neighbors.

  The fake reads the last observed slot across its whole batch, as TS-ICL's
  ``nan_fill="batch"`` does, so a batch that mixed missing patterns would
  move the PITs of the windows beside a gap.
  """
  y, x = _series(60)
  _with_gaps(y, x, [20, 31, 33])
  reference = _forecaster(batch_size=1).fit(y, x=x).fitted_cdf()
  pits = _forecaster(batch_size=batch_size).fit(y, x=x).fitted_cdf()
  torch.testing.assert_close(pits, reference, equal_nan=True, rtol=0, atol=0)


@pytest.mark.usefixtures("register_ar_forecaster")
def test_one_pass_per_group() -> None:
  """A gap-free series must cost one pass per chunk, not one per row.

  The warm-up rows 2..7 each have a window of their own length; the 92 rows
  after share one missing pattern and fill two chunks of 64.
  """
  y, x = _series(100)
  margin = _forecaster(batch_size=64).fit(y, x=x)
  margin.fitted_cdf()
  assert margin.calls == [(1, s) for s in range(2, 8)] + [(64, 8), (28, 8)]
  margin.fitted_cdf()
  assert len(margin.calls) == 8


@pytest.mark.usefixtures("register_ar_forecaster")
def test_warm_up_and_gaps_are_missing() -> None:
  """Rows with no forecast must read NaN rather than a made-up probability.

  Those are rows whose own response is missing and rows whose window holds
  fewer than two observed responses: the first two, and the two after a gap
  as long as the window.
  """
  y, x = _series(50)
  _with_gaps(y, x, [10, 30, 31, 32, 33, 34, 35, 36, 37])
  pits = _forecaster(context_length=8).fit(y, x=x).fitted_cdf()
  missing = sorted(pits.isnan().nonzero().flatten().tolist())
  assert missing == [0, 1, 10, *range(30, 38), 38, 39]
  assert pits.dtype == torch.float64
  finite = pits[pits.isfinite()]
  assert ((finite > 0) & (finite < 1)).all()


@pytest.mark.usefixtures("register_ar_forecaster")
def test_long_series_pits_are_uniform() -> None:
  """A forecaster of the true process must give the closed-form PITs.

  Where the closed form lies inside the native levels, the table reads the
  Gaussian exactly; across the whole series the PITs must look uniform.
  """
  y, x = _series(2000, seed=11)
  pits = _forecaster().fit(y, x=x).fitted_cdf()[2:]
  mean = PHI * y[1:-1] + BETA * x[2:, 0]
  exact = torch.special.ndtr(y[2:] - mean)
  inside = (exact > 0.01) & (exact < 0.99)
  torch.testing.assert_close(pits[inside], exact[inside])
  grid = torch.linspace(0, 1, 101, dtype=torch.float64)
  ecdf = (pits[:, None] <= grid).double().mean(0)
  assert float((ecdf - grid).abs().max()) < 0.04


@pytest.mark.usefixtures("register_ar_forecaster")
def test_cached_pits_follow_the_fit() -> None:
  """A refit, or an edit to a returned tensor, must not change cached PITs."""
  y, x = _series(30)
  margin = _forecaster().fit(y, x=x)
  first = margin.fitted_cdf()
  first[5] = -1.0
  assert float(margin.fitted_cdf()[5]) != -1.0
  shifted = margin.fit(y + 1.0, x=x).fitted_cdf()
  assert not torch.isclose(
    shifted[2:], margin.fit(y, x=x).fitted_cdf()[2:]
  ).any()


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("history_columns", [0, 1])
def test_past_only_columns_stay_in_the_past(history_columns: int) -> None:
  """A past-only series must reach the windows and never the query.

  Z holds either the response history alone or, beside it, the history of
  another series known only after the fact: a trailing past-only column. Each
  window must carry that column's values at the rows before ``s``, and row
  ``s``'s query a zero placeholder in its place; a known covariate must reach
  the query as it is.
  """
  y, x = _series(30)
  _with_gaps(y, x, [11])
  if not history_columns:
    x = x[:, :1]
  margin = _forecaster(history_columns=history_columns).fit(y, x=x)
  pits = margin.fitted_cdf()
  assert sorted(pits.isnan().nonzero().flatten().tolist()) == [0, 1, 11]
  rows = [s for s in range(30) if pits[s].isfinite()]
  windows = [
    (features[i], queries[i])
    for _, features, queries in margin.windows
    for i in range(len(queries))
  ]
  assert len(windows) == len(rows)
  by_query = {float(q[0]): (f, q) for f, q in windows}
  for s in rows:
    features, query = by_query[float(x[s, 0])]
    length = min(s, 8)
    torch.testing.assert_close(
      features, x[s - length : s].float(), equal_nan=True
    )
    torch.testing.assert_close(query[0], x[s, 0])
    if history_columns:
      assert float(query[-1]) == 0.0
    assert float(pits[s]) == pytest.approx(
      _refit(y, x, s, history_columns), abs=1e-12
    )


@pytest.mark.usefixtures("register_ar_forecaster")
def test_two_year_daily_window() -> None:
  """A window of 730 daily steps must be used whole, not cut short.

  The rows past the warm-up must each see exactly 730 past rows, and the
  warm-up rows every row before them.
  """
  y, x = _series(760)
  margin = _forecaster(context_length=730, batch_size=64).fit(y, x=x)
  pits = margin.fitted_cdf()
  assert int(pits.isnan().sum()) == 2
  assert margin.calls[-1] == (30, 730)
  assert len(margin.calls) == 728 + 1
  for s in (5, 400, 729, 730, 759):
    assert float(pits[s]) == pytest.approx(
      _refit(y, x, s, context_length=730), abs=1e-12
    )


@pytest.mark.usefixtures("register_ar_forecaster")
def test_context_length_has_no_default() -> None:
  """A forecaster must not fall back on a window length nobody chose."""
  with pytest.raises(TypeError, match="context_length"):
    create_backend(
      "ar-forecaster",
      transform="identity",
      quantile_table_config=QuantileTableConfig(),
      eps=1e-6,
      device="cpu",
      batch_size=None,
    )


def test_tabular_backend_refuses_gaps() -> None:
  """A tabular backend must refuse a missing response, not fit through it.

  A gap row is how a chronological history keeps its spacing; a backend whose
  context is a set of cases would otherwise train on NaN.
  """
  y = torch.tensor([0.2, math.nan, 0.6], dtype=torch.float64)
  with pytest.raises(ValueError, match="observed responses"):
    NormalQuantileBackend(device="cpu").fit(y)
  assert not NormalQuantileBackend.supports_missing_history
  assert OneStepMargin.supports_missing_history


@pytest.mark.usefixtures("register_ar_forecaster")
def test_prequential_at_reads_the_fitted_rows_values() -> None:
  """Some rows' prequential values must be those of the whole series.

  A run that forecasts only its test rows reuses another run's training
  PITs; if reading a subset gave other values than :meth:`fitted_cdf`, or
  filled a row that is not ready, the two would not be one margin.
  """
  y, x = _series(40)
  _with_gaps(y, x, [5, 17, 18])
  margin = _forecaster()
  margin.fit(y, x=x)
  rows = torch.tensor([30, 1, 17, 25, 39])
  cdf, logpdf = margin.prequential_at(rows)
  torch.testing.assert_close(
    cdf, margin.fitted_cdf()[rows], equal_nan=True, rtol=1e-12, atol=0.0
  )
  torch.testing.assert_close(
    logpdf, margin.fitted_logpdf()[rows], equal_nan=True, rtol=1e-12, atol=0.0
  )
  assert cdf[2].isnan() and cdf[1].isnan()
  with pytest.raises(ValueError, match="rows must lie between"):
    margin.prequential_at(torch.tensor([40]))
