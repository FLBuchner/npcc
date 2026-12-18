"""Block ordering and chronological replay of conditional vine ranks."""

import pytest
import torch
from pyvinecopulib import DVineStructure

from npcc import SequenceRosenblattVinecop
from tests._sequence_gaussian import GaussianBackend, gaussian_logpdf


@pytest.mark.parametrize("h", [1, 8])
def test_three_dimensional_replay(h: int) -> None:
  """The second tree must see same-lead raw roots and historical conditional ranks."""
  model = GaussianBackend()
  hist = torch.linspace(0.1, 0.9, 2 * 5 * 3, dtype=torch.float64).reshape(
    2, 5, 3
  )
  x = torch.linspace(-0.5, 0.5, 2 * (5 + h), dtype=torch.float64).reshape(
    2, 5 + h, 1
  )
  ranks = torch.linspace(0.7, 0.3, 2 * 5 * 2, dtype=torch.float64).reshape(
    2, 5, 2
  )
  ranks[:, 0] = torch.nan
  first = SequenceRosenblattVinecop.first_tree(hist, backend=model, x=x)
  u = torch.linspace(0.2, 0.8, 2 * 2 * h * 3, dtype=torch.float64).reshape(
    2, 2, h, 3
  )
  t, r, p = torch.special.ndtri(u).unbind(-1)
  rho = x[:, None, -h:, 0]
  a = (r - rho * t) / (1 - rho.square()).sqrt()
  b = (p - rho * t) / (1 - rho.square()).sqrt()
  expected = torch.special.ndtr(torch.stack([t, a, b], -1))
  torch.testing.assert_close(first.rosenblatt(u), expected, atol=2e-5, rtol=0)
  vine = SequenceRosenblattVinecop.from_data(
    hist, backend=model, x=x, conditional_history=ranks
  )
  model.calls.clear()
  score = vine.logpdf(u)
  assert len(model.calls) == 6
  cond = model.calls[-1]
  assert cond.queries is not None and cond.conditioning_history is not None
  torch.testing.assert_close(
    cond.queries.sigmoid()[..., 1], u[..., 0].flatten(0, 1)
  )
  torch.testing.assert_close(
    cond.conditioning_history[0, 1:, 1].sigmoid(), hist[0, 1:, 0]
  )
  torch.testing.assert_close(
    cond.target_history[0, 1:].sigmoid(), ranks[0, 1:, 1]
  )
  assert cond.target_history[:, 0].isnan().all()
  expected_score = (
    gaussian_logpdf(t, r, rho)
    + gaussian_logpdf(t, p, rho)
    + gaussian_logpdf(a, b, u[..., 0] - 0.5)
  )
  torch.testing.assert_close(score, expected_score, atol=0.006, rtol=0)
  torch.testing.assert_close(vine.inverse_rosenblatt(vine.rosenblatt(u)), u)
  torch.testing.assert_close(vine.rosenblatt(vine.inverse_rosenblatt(u)), u)


def test_chunk_and_query_isolation() -> None:
  """Chunk size and unrelated queries must leave simulated values and scores fixed."""
  hist = torch.full((2, 5, 3), 0.45)
  ranks = torch.full((2, 5, 2), 0.7)
  x = torch.linspace(-0.5, 0.5, 26).reshape(2, 13, 1)
  model = GaussianBackend()
  vine = SequenceRosenblattVinecop.from_data(
    hist, backend=model, x=x, conditional_history=ranks
  )
  draws = vine.sample(3, seeds=[31])
  assert draws.shape == (2, 3, 8, 3)
  score = vine.logpdf(draws)
  model.batch_size = 2
  torch.testing.assert_close(draws, vine.sample(3, seeds=[31]))
  torch.testing.assert_close(score, vine.logpdf(draws))
  changed = draws.clone()
  changed[0, 1, 3, 0] = 0.95
  diff = (vine.logpdf(changed) - score).abs()
  assert diff[0, 1, 3] > 1e-4
  diff[0, 1, 3] = 0
  torch.testing.assert_close(diff, torch.zeros_like(diff))


def test_fixed_structure() -> None:
  """Explicit D-vines must use original labels for conditioning-set channels."""
  model = GaussianBackend()
  hist = torch.linspace(0.1, 0.9, 12, dtype=torch.float64).reshape(1, 4, 3)
  tree = DVineStructure([3, 1, 2])
  with pytest.raises(ValueError, match="cover edges"):
    SequenceRosenblattVinecop.from_data(
      hist, backend=model, horizon=2, structure=tree
    )
  vine = SequenceRosenblattVinecop.from_data(
    hist,
    backend=model,
    horizon=2,
    structure=tree,
    conditional_history={(1, 0): hist[..., 1:]},
  )
  u = torch.linspace(0.2, 0.8, 6, dtype=torch.float64).reshape(1, 1, 2, 3)
  vine.logpdf(u)
  ctx = model.calls[-1]
  assert ctx.queries is not None and ctx.conditioning_history is not None
  torch.testing.assert_close(ctx.queries[..., 1].sigmoid(), u[:, 0, :, 0])
  torch.testing.assert_close(
    ctx.conditioning_history[..., 1].sigmoid(), hist[..., 0]
  )
