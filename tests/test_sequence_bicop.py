"""Directional forecasts and rank handling in sequence pairs."""

import pytest
import torch

from npcc import FitControlsSequenceBicop, SequenceRosenblattBicop
from tests._sequence_gaussian import GaussianBackend, gaussian_logpdf


@pytest.mark.parametrize("h", [1, 8])
def test_gaussian_pair(h: int) -> None:
  """Distinct origin and lead effects must survive the flattened cascade."""
  model = GaussianBackend(batch_size=3)
  hist = torch.full((2, 6, 2), 0.4, dtype=torch.float64)
  x = torch.linspace(-0.6, 0.6, 2 * (6 + h), dtype=torch.float64).reshape(
    2, 6 + h, 1
  )
  pair = SequenceRosenblattBicop.from_data(hist, backend=model, x=x)
  u = torch.linspace(0.2, 0.8, 2 * 2 * h * 2, dtype=torch.float64).reshape(
    2, 2, h, 2
  )
  a, b = torch.special.ndtri(u).unbind(-1)
  rho = x[:, None, -h:, 0]
  expected = gaussian_logpdf(a, b, rho)
  torch.testing.assert_close(pair.logpdf(u), expected, atol=0.003, rtol=0)
  torch.testing.assert_close(pair.pdf(u), pair.logpdf(u).exp())
  h1 = pair.hfunc1(u)
  h2 = pair.hfunc2(u)
  torch.testing.assert_close(
    h1,
    torch.special.ndtr((b - rho * a) / (1 - rho.square()).sqrt()),
    atol=2e-5,
    rtol=0,
  )
  torch.testing.assert_close(
    h2,
    torch.special.ndtr((a - rho * b) / (1 - rho.square()).sqrt()),
    atol=2e-5,
    rtol=0,
  )
  torch.testing.assert_close(
    pair.hinv1(torch.stack([u[..., 0], h1], -1)), u[..., 1]
  )
  torch.testing.assert_close(
    pair.hinv2(torch.stack([h2, u[..., 1]], -1)), u[..., 0]
  )


def test_pair_cdf() -> None:
  """Quadrature scenarios crossing batch boundaries must retain the origin."""
  model = GaussianBackend(batch_size=3)
  pair = SequenceRosenblattBicop.from_data(
    torch.full((2, 5, 2), 0.45),
    FitControlsSequenceBicop(cdf_n_int=4),
    backend=model,
    horizon=2,
  )
  u = torch.linspace(0.2, 0.8, 16, dtype=torch.float64).reshape(2, 2, 2, 2)
  torch.testing.assert_close(pair.cdf(u), u.prod(-1), atol=2e-5, rtol=0)


def test_conditioning_history() -> None:
  """Never pass a partial history row, target or inverse level to the predictor."""
  model = GaussianBackend()
  hist = torch.tensor(
    [[[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]]], dtype=torch.float64
  )
  original = hist.clone()
  conditioning = torch.tensor(
    [[[0.8], [torch.nan], [0.4]]], dtype=torch.float64
  )
  pair = SequenceRosenblattBicop.from_data(
    hist, backend=model, horizon=1, conditioning_history=conditioning
  )
  hist.fill_(0.75)
  u = torch.tensor([[[[0.25, 0.6]]]], dtype=torch.float64)
  x = torch.full((1, 1, 1, 1), 0.7, dtype=torch.float64)
  pair.hinv2(u, x=x)
  ctx = model.calls[-1]
  assert ctx.queries is not None and ctx.conditioning_history is not None
  torch.testing.assert_close(
    ctx.queries.sigmoid(), torch.cat([u[:, 0, :, 1:], x[:, 0]], -1)
  )
  assert torch.isnan(ctx.target_history[0, 1])
  assert torch.isnan(ctx.conditioning_history[0, 1]).all()
  torch.testing.assert_close(
    ctx.target_history[0, 0].sigmoid(), original[0, 0, 0]
  )
  with pytest.raises(ValueError, match="conditioning channels"):
    pair.pdf(u)


def test_domain_and_controls() -> None:
  """Incorrect blocks and out-of-domain PITs must fail before inference."""
  model = GaussianBackend()
  hist = torch.full((2, 6, 2), 0.25)
  pair = SequenceRosenblattBicop.from_data(hist, backend=model, horizon=8)
  for bad in [0.0, 1.0, torch.nan, torch.inf]:
    with pytest.raises(ValueError, match="PIT"):
      pair.pdf(torch.full((2, 1, 8, 2), bad))
  with pytest.raises(ValueError, match="shape"):
    pair.pdf(torch.full((2, 8, 2), 0.5))
  with pytest.raises(ValueError, match="complete PIT pair"):
    pair.fit(hist.fill_(torch.nan), backend=model, horizon=8)
  with pytest.raises(ValueError, match="cdf_n_int"):
    FitControlsSequenceBicop(cdf_n_int=0)
  assert not model.calls


def test_pair_sampling_matches_two_dimensional_vine() -> None:
  """Swapped coordinate roles would break the seeded d=2 comparison."""
  from npcc import SequenceRosenblattVinecop

  model = GaussianBackend(batch_size=3)
  hist = torch.full((1, 5, 2), 0.4)
  x = torch.full((1, 13, 1), 0.6)
  pair = SequenceRosenblattBicop.from_data(hist, backend=model, x=x)
  vine = SequenceRosenblattVinecop.from_data(hist, backend=model, x=x)
  u = pair.sample(7, seeds=[31])
  torch.testing.assert_close(u, vine.sample(7, seeds=[31]))
  forward, reverse = pair.pdf_by_direction(u)
  torch.testing.assert_close((forward + reverse) / 2, pair.pdf(u))
  torch.testing.assert_close(pair.logpdf(u), vine.logpdf(u))


def test_refuse_tabular_controls() -> None:
  """Reject projection and row-wise backend settings before loading a model."""
  from npcc import FitControlsRosenblattBicop

  model = GaussianBackend()
  with pytest.raises(ValueError, match="sinkhorn_iters"):
    SequenceRosenblattBicop.from_data(
      torch.full((1, 5, 2), 0.4),
      FitControlsRosenblattBicop(sinkhorn_iters=1),
      backend=model,
      horizon=8,
    )
  assert not model.calls
