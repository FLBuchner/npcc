"""Chronological first-tree replay and the three possible rooted triples."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest
import torch

from npcc import (
  FitControlsRosenblattVinecop,
  RosenblattBicop,
  fit_rolling_vines,
)
from npcc.core.margin import MarginOptions
from tests.conftest import NormalQuantileBackend


@pytest.fixture
def controls(
  register_linear_gaussian_backend: None,
) -> FitControlsRosenblattVinecop:
  """Give each direction distinct fitted coefficients to expose swaps."""
  return FitControlsRosenblattVinecop(
    backend="linear-gaussian", feature_transform="logit"
  )


def test_replayed_vines(controls: FitControlsRosenblattVinecop) -> None:
  """Catch swapped leaves, refitted edges and in-sample rank substitution."""
  generator = torch.Generator().manual_seed(12)
  values = torch.randn(104, 11, generator=generator, dtype=torch.float64)
  values[:, 1] += 0.6 * values[:, 0]
  values[:, 2] -= 0.4 * values[:, 0]
  pits = values[:, :3].sigmoid()
  u, query = pits[:100], pits[100:]
  x, weather = values[:100, 3:5], values[100:, 3:5]
  ranks = values[:100, 5:].reshape(100, 3, 2).sigmoid()
  ranks[:15] = torch.nan
  replay = fit_rolling_vines(u, controls, x=x)
  assert replay.vines == ()
  actual = replay.conditional_pits(query, x=weather)
  result = fit_rolling_vines(u, controls, x=x, conditional_history=ranks)
  assert len(result.vines) == 3
  torch.testing.assert_close(result.conditional_pits(query, x=weather), actual)
  for root, vine in enumerate(result.vines):
    leaves = [j for j in range(3) if j != root]
    expected = torch.ones_like(query[:, 0])
    for k, leaf in enumerate(leaves):
      pair = RosenblattBicop(controls).fit(u[:, [root, leaf]], x=x)
      uv = query[:, [root, leaf]]
      torch.testing.assert_close(actual[:, root, k], pair.hfunc1(uv, x=weather))
      expected *= pair.pdf(uv, x=weather)
      other = result.vines[leaf].get_pair_copula(
        0, [j for j in range(3) if j != leaf].index(root)
      )
      assert other.v_given_ux_ is vine.get_pair_copula(0, k).u_given_vx_
    conditional = RosenblattBicop(controls).fit(
      ranks[15:, root], x=torch.column_stack((u[15:, root], x[15:]))
    )
    expected *= conditional.pdf(
      actual[:, root], x=torch.column_stack((query[:, root], weather))
    )
    torch.testing.assert_close(vine.logpdf(query, x=weather), expected.log())
    probs = vine.rosenblatt(query, x=weather)
    torch.testing.assert_close(vine.inverse_rosenblatt(probs, x=weather), query)


def test_unverified_history(controls: FitControlsRosenblattVinecop) -> None:
  """Partial ranks must never make different vines use different dates."""
  u = torch.full((8, 3), 0.5)
  x = torch.zeros(8, 1)
  ranks = torch.full((8, 3, 2), 0.5)
  ranks[1, 0, 0] = torch.nan
  with pytest.raises(ValueError, match="complete rows"):
    fit_rolling_vines(u, controls, x=x, conditional_history=ranks)
  with pytest.raises(ValueError, match="shape"):
    fit_rolling_vines(u, controls, x=x, conditional_history=ranks[:-1])
  with pytest.raises(ValueError, match="shape"):
    fit_rolling_vines(u[:, :2], controls, x=x)


def test_unavailable_days(
  register_hermetic_backends: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Missing days must retain their time slots in both edge histories."""
  from npcc.core import registry

  class GappedNormal(NormalQuantileBackend):
    supports_missing_history = True

  def factory(**kwargs: object) -> GappedNormal:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return GappedNormal(**cast("MarginOptions", margin))

  monkeypatch.setitem(
    registry._REGISTRY,
    "gapped-normal",
    replace(
      registry.backend_spec("normal-quantile"),
      factory=factory,
      supports_missing_history=True,
    ),
  )
  options = FitControlsRosenblattVinecop(backend="gapped-normal")
  u = torch.full((8, 3), 0.5)
  u[[3, 7]] = torch.nan
  x = torch.zeros(8, 1)
  ranks = torch.full((8, 3, 2), 0.5)
  with pytest.raises(ValueError, match="verified"):
    fit_rolling_vines(u, options, x=x, conditional_history=ranks)
  ranks[[0, 1, 3, 7]] = torch.nan
  with pytest.raises(ValueError, match="without missing slots"):
    fit_rolling_vines(
      u, FitControlsRosenblattVinecop(backend="normal-quantile"), x=x
    )
  result = fit_rolling_vines(u, options, x=x, conditional_history=ranks)
  for vine in result.vines:
    assert vine.get_pair_copula(0, 0).v_given_ux_._nobs == 8
    assert vine.get_pair_copula(1, 0).v_given_ux_._nobs == 6
