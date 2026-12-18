"""Distribution and batch contracts independent of the model package."""

from __future__ import annotations

import pytest
import torch

from npcc import (
  ForecastDistribution,
  NativeQuantiles,
  SequenceBackend,
  SequenceContext,
  SequenceMargin,
  UnknownBackendError,
  available_sequence_backends,
  create_sequence_backend,
)


class _Recorder(SequenceBackend):
  def __init__(self) -> None:
    super().__init__(batch_size=2)
    self.calls: list[SequenceContext] = []

  def _predict(self, context: SequenceContext, horizon: int) -> NativeQuantiles:
    self.calls.append(context)
    mean = context.target_history.nanmean(1)
    p = mean.new_tensor([0.03, 0.2, 0.5, 0.8, 0.95])
    step = torch.arange(horizon, device=self.device)
    q = mean[:, None, None] + step[None, :, None] + torch.special.ndtri(p)
    return NativeQuantiles(q, p)


def test_sequences_keep_order_and_expose_transforms_once() -> None:
  """Splitting a batch must retain repeated rows and the entire PIT path."""
  model = _Recorder()
  y = torch.tensor([[0.3, 0.7], [0.25, 0.25], [0.3, 0.7]], dtype=torch.float64)
  history = torch.stack((y, 1 - y), dim=-1)
  queries = history[:, :1].expand(-1, 5, -1)
  known = torch.arange(21).reshape(3, 7, 1)
  result = SequenceMargin(backend=model, transform="logit").forecast(
    SequenceContext(y, known, history, queries),
    horizon=5,
  )
  assert [c.target_history.size(0) for c in model.calls] == [2, 1]
  first = model.calls[0]
  torch.testing.assert_close(first.queries, queries[:2].logit())
  torch.testing.assert_close(first.conditioning_history, history[:2].logit())
  torch.testing.assert_close(first.known_covariates, known[:2].double())
  torch.testing.assert_close(first.target_history, y[:2].logit())
  median = result.icdf(torch.full((3, 5), 0.5))
  expected = y.logit().mean(1, keepdim=True) + torch.arange(5)
  torch.testing.assert_close(median, expected.sigmoid())
  grid = torch.tensor([0.001, 0.25, 0.5, 0.75, 0.999], dtype=torch.float64)
  quantiles = result.icdf(grid)
  assert quantiles.shape == (3, 5, 5)
  torch.testing.assert_close(result.cdf(quantiles), grid.expand_as(quantiles))
  torch.testing.assert_close(result.logpdf(median), result.pdf(median).log())
  torch.testing.assert_close(
    result.pdf(median),
    torch.exp(-0.5 * torch.log(torch.tensor(2 * torch.pi, dtype=torch.float64)))
    / (median * (1 - median)),
  )


def test_singleton_restore_preserves_grid_and_tails() -> None:
  """Reloaded knots cannot alias storage or lose singleton forecast axes."""
  forecast = SequenceMargin(backend=_Recorder()).forecast(
    SequenceContext(torch.tensor([[0.5]])), horizon=1
  )
  native = forecast.native_quantiles
  restored = ForecastDistribution(native)
  native.values.zero_()
  points = torch.tensor([0.0001, 0.01, 0.3, 0.5, 0.9999])
  assert restored.icdf(points).shape == (1, 1, 5)
  torch.testing.assert_close(restored.icdf(points), forecast.icdf(points))
  with pytest.raises(ValueError, match="inside"):
    forecast.icdf(torch.tensor([0.0]))
  with pytest.raises(ValueError, match="ForecastDistribution"):
    forecast.cdf(torch.zeros(5, 1))


def test_history_alignment_retains_missing_slots() -> None:
  """A partial edge observation must never shift its neighbors in time."""
  engine = _Recorder()
  history = torch.tensor([[[0.5], [torch.nan], [0.25]]])
  seq = SequenceContext(
    torch.tensor([[1.0, 2.0, torch.nan]]),
    conditioning_history=history,
    queries=torch.tensor([[[0.3]]]),
  )
  SequenceMargin(backend=engine).forecast(seq, horizon=1)
  c = engine.calls[0]
  assert c.conditioning_history is not None
  assert c.conditioning_history[0, 1:].isnan().all()
  assert c.target_history[0, 1:].isnan().all()


@pytest.mark.parametrize(
  "context",
  [
    SequenceContext(torch.ones(2)),
    SequenceContext(torch.full((1, 2), torch.nan)),
    SequenceContext(torch.tensor([[float("inf")]])),
    SequenceContext(torch.ones(1, 2), torch.ones(1, 2, 1)),
    SequenceContext(torch.ones(1, 2), torch.full((1, 3, 1), torch.nan)),
    SequenceContext(torch.ones(1, 2), queries=torch.ones(1, 1, 1) * 0.5),
    SequenceContext(
      torch.ones(1, 2), None, torch.ones(1, 2, 1) * 0.5, torch.zeros(1, 1, 1)
    ),
    SequenceContext(
      torch.ones(1, 2),
      None,
      torch.ones(1, 2, 1) * 0.5,
      torch.full((1, 1, 1), torch.nan),
    ),
  ],
)
def test_bad_context_rejected_before_backend(context: SequenceContext) -> None:
  """Boundary PITs and ambiguous shapes must never reach the model."""
  model = _Recorder()
  with pytest.raises(ValueError):
    SequenceMargin(backend=model).forecast(context, horizon=1)
  assert not model.calls


def test_separate_factory_refuses_row_estimators() -> None:
  """A tabular backend must never silently receive a sequence request."""
  assert "tsicl" in available_sequence_backends()
  with pytest.raises(UnknownBackendError):
    create_sequence_backend("tabpfn")
