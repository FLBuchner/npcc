"""Protect conditional channels at both TS-ICL inputs."""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType

import pytest
import torch

from npcc import ForecastDistribution, SequenceContext, create_sequence_backend


class _Encoder(torch.nn.Module):
  def forward(self, *, series_covar: torch.Tensor) -> torch.Tensor:
    return series_covar.mean(dim=2, keepdim=True)


class _Network(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.encoder = _Encoder()
    self.fail = False

  def forward(self, *, series_covar: torch.Tensor) -> torch.Tensor:
    if self.fail:
      raise RuntimeError("interrupted")
    # Any leak through the encoder changes predictions at every lead.
    encoded = self.encoder(series_covar=series_covar)
    assert isinstance(encoded, torch.Tensor)
    return encoded + series_covar


class _FakeModel:
  max_target_length = 8
  max_context_length = 128

  def __init__(self, **kwargs: object) -> None:
    assert kwargs["nan_fill"] == "batch"
    self.forecaster = _Network()

  def _predict_batch(
    self, *, covar_c: torch.Tensor, covar_t: torch.Tensor
  ) -> torch.Tensor:
    values = torch.cat((covar_c, covar_t), dim=2)
    result = self.forecaster(
      series_covar=values - values.mean(dim=2, keepdim=True)
    )
    assert isinstance(result, torch.Tensor)
    return result

  def forecast(
    self,
    *,
    inputs: torch.Tensor,
    covars: torch.Tensor,
    prediction_length: int,
    **kwargs: object,
  ) -> tuple[None, torch.Tensor]:
    observed = inputs.isfinite()
    assert observed.sum(1).unique().numel() == 1
    past = covars[:, :-prediction_length][observed].reshape(
      len(inputs), -1, covars.shape[-1]
    )
    future = covars[:, -prediction_length:]
    output = self._predict_batch(
      covar_c=past.transpose(1, 2).unsqueeze(-1),
      covar_t=future.transpose(1, 2).unsqueeze(-1),
    )
    return None, output[:, :, -prediction_length:].sum(1, keepdim=True).expand(
      -1, -1, -1, 99
    )


def _paths() -> SequenceContext:
  gen = torch.Generator().manual_seed(7)
  n = 17
  y = torch.randn(1, 32, generator=gen).repeat(n, 1)
  y[:, -1] = torch.nan
  cov = torch.randn(1, 40, 1, generator=gen).repeat(n, 1, 1)
  past = torch.randn(1, 32, 2, generator=gen).repeat(n, 1, 1)
  queries = torch.zeros(n, 8, 2)
  queries[1:].reshape(16, 16).fill_diagonal_(2.0)
  return SequenceContext(y, cov, past, queries)


@pytest.mark.skipif(
  sys.version_info < (3, 12), reason="TS-ICL requires Python 3.12"
)
def test_a3_paths(monkeypatch: pytest.MonkeyPatch) -> None:
  """PITs must stay local through internal scaling, masking and chunking."""
  fake = ModuleType("tsicl")
  monkeypatch.setattr(fake, "TSICL", _FakeModel, raising=False)
  monkeypatch.setitem(sys.modules, "tsicl", fake)
  name = "npcc.core.backends.tsicl"
  monkeypatch.delitem(sys.modules, name, raising=False)
  try:
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "version", lambda _: "0.3.1")
    engine = create_sequence_backend("tsicl", batch_size=5)
    context = _paths()
    q = engine.forecast(context, horizon=8).values
    delta = (q[1:] - q[0]).abs().amax(-1)
    mask = torch.eye(8, dtype=torch.bool).repeat_interleave(2, dim=0)
    assert (delta[mask] > 0).all()
    assert torch.count_nonzero(delta[~mask]) == 0
    assert context.target_history.isnan().sum() == 17
    # Inspect the test double to force a failure while both hooks are active.
    net = vars(engine)["_model"].forecaster
    net.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
      engine.forecast(context, horizon=8)
    assert not net._forward_pre_hooks and not net.encoder._forward_pre_hooks
    net.fail = False
    known = context.known_covariates
    assert known is not None
    marg = SequenceContext(context.target_history, known.clone())
    known[1, -1] = 15
    a = engine.forecast(marg, horizon=8).values
    b = engine.forecast(
      SequenceContext(context.target_history, known), horizon=8
    ).values
    assert (a[1] != b[1]).all()
    with pytest.raises(ValueError, match="single window"):
      engine.forecast(SequenceContext(torch.ones(1, 3)), horizon=9)
  finally:
    sys.modules.pop(name, None)


def test_checkpoint_lead_isolation() -> None:
  """A new checkpoint or execution path may silently mix the PIT queries."""
  path = os.environ.get("NPCC_TSICL_CHECKPOINT")
  if not path:
    pytest.skip("Set NPCC_TSICL_CHECKPOINT to run a local CPU checkpoint")
  pytest.importorskip("tsicl")
  engine = create_sequence_backend("tsicl", model_path=path, batch_size=6)
  context = _paths()
  past = context.conditioning_history
  assert past is not None
  # Give both channels a historical signal. A duplicate query in the last
  # chunk controls for numerical variation between batches.
  y = past[..., 0] + 0.6 * past[..., 1] + 0.2 * context.target_history

  def duplicate(a: torch.Tensor | None) -> torch.Tensor:
    assert a is not None
    return torch.cat([a, a[:1]])

  batch = SequenceContext(
    duplicate(y),
    duplicate(context.known_covariates),
    duplicate(past),
    duplicate(context.queries),
  )
  forecast = engine.forecast(batch, horizon=8)
  q = forecast.values
  torch.testing.assert_close(q[-1], q[0], atol=1e-5, rtol=0)
  delta = (q[1:-1] - q[0]).abs().amax(-1)
  mask = torch.eye(8, dtype=torch.bool).repeat_interleave(2, dim=0)
  torch.testing.assert_close(
    delta[~mask], torch.zeros_like(delta[~mask]), atol=1e-5, rtol=0
  )
  assert (delta[mask] > 0).all()
  distribution = ForecastDistribution(forecast, transform="logit")
  values = torch.full(q.shape[:2], 0.5)
  for scores in (distribution.cdf(values), distribution.logpdf(values)):
    change = (scores[1:-1] - scores[0]).abs()
    torch.testing.assert_close(
      change[~mask], torch.zeros_like(change[~mask]), atol=1e-4, rtol=0
    )
