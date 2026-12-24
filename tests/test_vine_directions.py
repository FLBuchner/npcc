"""The vine's one-direction log density: the density of its own sampler.

A :class:`~npcc.RosenblattBicop` averages its two Rosenblatt directions, so a
vine of them is not normalized. Taking one direction per edge, along an
order the variables can be drawn in, is; along the order of ``simulate`` it
is the density of the vine's own draws. The pairs here are fitted with
hermetic backends on features in the copula scale itself, so the two
directions of every pair disagree.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import cast

import pytest
import torch
from pyvinecopulib import RVineStructure

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattVinecop,
  RosenblattVinecop,
  select_structure,
)
from npcc.core import registry
from npcc.core.margin import MarginOptions
from tests.conftest import normal_quantiles


class SkewedShiftBackend(ConditionalMargin):
  """A fixed law, ``Normal(0.8 + 1.2 w, 0.7^2)`` on the probit scale.

  ``w`` is the conditioning copula score, the first feature. The law ignores
  the data, so neither direction is a copula and each disagrees with the
  other: ``f(v | u)`` shifts ``v`` by ``u`` and ``f(u | v)`` shifts ``u`` by
  ``v``. Their average then leaves the vine far from normalized, while
  either direction alone, read in a valid order, integrates to one.
  """

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    return None

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    mean = 0.8 + 1.2 * x[:, :1]
    return mean + 0.7 * normal_quantiles(alphas)


@pytest.fixture
def register_skewed_shift_backend() -> Iterator[None]:
  """Register :class:`SkewedShiftBackend` as ``"skewed-shift"``."""

  def factory(**kwargs: object) -> SkewedShiftBackend:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return SkewedShiftBackend(**cast("MarginOptions", margin))

  registry.register_backend("skewed-shift", factory)
  try:
    yield
  finally:
    registry._REGISTRY.pop("skewed-shift", None)


def gaussian_copula_sample(
  n: int, d: int, rho: float, seed: int
) -> torch.Tensor:
  """``n`` draws of an exchangeable Gaussian copula, from a private stream."""
  generator = torch.Generator().manual_seed(seed)
  corr = torch.full((d, d), rho, dtype=torch.float64)
  corr.fill_diagonal_(1.0)
  z = torch.randn(n, d, generator=generator, dtype=torch.float64)
  z = z @ torch.linalg.cholesky(corr).T
  return cast("torch.Tensor", torch.special.ndtr(z))


def fit(
  u: torch.Tensor,
  structure: RVineStructure,
  x: torch.Tensor | None = None,
  backend: str = "linear-gaussian",
) -> RosenblattVinecop:
  controls = FitControlsRosenblattVinecop(
    backend=backend, transform="probit", device="cpu", pit_folds=1
  )
  return RosenblattVinecop(None, structure, device="cpu").fit(u, controls, x=x)


@pytest.fixture
def vine3(register_skewed_shift_backend: None) -> RosenblattVinecop:
  u = gaussian_copula_sample(400, 3, 0.6, seed=1)
  return fit(u, RVineStructure.from_order([1, 2, 3]), backend="skewed-shift")


@pytest.fixture
def vine5(
  register_linear_gaussian_backend: None,
) -> tuple[RosenblattVinecop, torch.Tensor]:
  u = gaussian_copula_sample(400, 5, 0.5, seed=2)
  generator = torch.Generator().manual_seed(3)
  x = torch.rand(400, 1, generator=generator, dtype=torch.float64)
  # The covariate shifts every variable, so the pairs condition on it.
  u = torch.special.ndtr(torch.special.ndtri(u) + 0.8 * x)
  return fit(u, select_structure(u), x=x), x


def grid_mass(
  vine: RosenblattVinecop, m: int = 40, limit: float = 6.0
) -> tuple[float, float, float]:
  """The masses of the averaged, sampler and alternate densities, on a grid.

  The midpoint rule on the normal scores ``z = Phi^{-1}(u)``, where each
  density times the standard normal densities is smooth and decays like a
  Gaussian, so the rule is accurate to far below the test's tolerance.
  """
  step = 2.0 * limit / m
  axis = -limit + step * (torch.arange(m, dtype=torch.float64) + 0.5)
  z = torch.cartesian_prod(*([axis] * vine.d))
  u = torch.special.ndtr(z)
  log_weight = (
    -0.5 * (z * z).sum(dim=1)
    - 0.5 * vine.d * math.log(2.0 * math.pi)
    + vine.d * math.log(step)
  )
  averaged, v_given_u, u_given_v = vine.logpdf_by_direction(u)
  alternate = vine.peeling_directions(vine.alternate_removal())
  chosen = torch.where(alternate[:, None], u_given_v, v_given_u)
  masses = [
    torch.exp(log + log_weight).sum().item()
    for log in (averaged, u_given_v.sum(dim=0), chosen.sum(dim=0))
  ]
  return masses[0], masses[1], masses[2]


def test_averaged_output_is_the_vine_logpdf_bit_for_bit(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """The averaged values must be exactly ``logpdf``'s, so arms still pair.

  The one-direction density is written beside the averaged vine of the same
  evaluation. If that evaluation moved the averaged values by a single bit,
  cells scored with the extra output would no longer pair with the finished
  cells scored without it.
  """
  vine, _ = vine5
  u = gaussian_copula_sample(256, 5, 0.3, seed=4)
  generator = torch.Generator().manual_seed(5)
  x_test = torch.rand(256, 1, generator=generator, dtype=torch.float64)
  plain = vine.logpdf(u, x=x_test)
  averaged, v_given_u, u_given_v = vine.logpdf_by_direction(u, x=x_test)
  assert torch.equal(averaged, plain)
  # The recorded directions are the ones the average was made of.
  mean = torch.logaddexp(v_given_u, u_given_v) - math.log(2.0)
  torch.testing.assert_close(mean.sum(dim=0), plain)
  assert v_given_u.shape == u_given_v.shape == (10, 256)
  assert torch.equal(vine.logpdf(u, x=x_test), plain)


def test_one_direction_density_has_mass_one_at_d3(
  vine3: RosenblattVinecop,
) -> None:
  """The sampler's direction must integrate to one where the average does not.

  The point of the output is a normalized density of the fitted vine. A
  product that mixed the two directions of a pair, or took the wrong one,
  would integrate to something else, as the average does when the
  directions disagree; the alternate order of the control must integrate to
  one too.
  """
  vine = vine3
  u = gaussian_copula_sample(512, 3, 0.6, seed=6)
  _, v_given_u, u_given_v = vine.logpdf_by_direction(u)
  # The pairs' directions disagree, so the test can tell them apart.
  assert (v_given_u - u_given_v).abs().max() > 0.1
  averaged, sampler, alternate = grid_mass(vine)
  assert sampler == pytest.approx(1.0, abs=1e-3)
  assert alternate == pytest.approx(1.0, abs=1e-3)
  assert abs(averaged - 1.0) > 0.05


def test_one_direction_density_is_the_density_of_the_sampler_at_d5(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """The output must be the density of what ``inverse_rosenblatt`` draws.

  The draws are ``u = S(w)``, ``w`` uniform, and ``S`` inverts the
  Rosenblatt transform ``R``, so their density is ``|det dR/du|``. Taking
  the other direction on any edge, or the average, gives another density,
  and the mass estimator's ratios would then not have the sampler's draws
  behind them.
  """
  vine, _ = vine5
  m, d, h = 24, 5, 1e-5
  generator = torch.Generator().manual_seed(7)
  w = 0.02 + 0.96 * torch.rand(m, d, generator=generator, dtype=torch.float64)
  x = torch.rand(m, 1, generator=generator, dtype=torch.float64)
  u = vine.inverse_rosenblatt(w, x=x)
  torch.testing.assert_close(vine.rosenblatt(u, x=x), w, atol=1e-8, rtol=0.0)
  # Central differences of R, every coordinate of every draw in one call.
  shifts = h * torch.eye(d, dtype=torch.float64)
  ahead = (u[:, None, :] + shifts).reshape(-1, d)
  behind = (u[:, None, :] - shifts).reshape(-1, d)
  x_rep = x.repeat_interleave(d, dim=0)
  jac = vine.rosenblatt(ahead, x=x_rep) - vine.rosenblatt(behind, x=x_rep)
  jac = (jac / (2.0 * h)).reshape(m, d, d)
  log_det = torch.linalg.slogdet(jac).logabsdet
  averaged, _, u_given_v = vine.logpdf_by_direction(u, x=x)
  sampler = u_given_v.sum(dim=0)
  torch.testing.assert_close(sampler, log_det, atol=1e-5, rtol=0.0)
  assert (averaged - log_det).abs().max() > 1e-2


def test_peeling_directions_follow_the_removal_order(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """An order must pick the removed variable's side, and refuse an invalid one.

  The sampler's order takes every edge's first argument given its second.
  An order that removed a variable some other edge still conditions on
  would multiply densities that do not integrate to one, so it is refused
  rather than answered.
  """
  vine, _ = vine5
  assert bool(vine.peeling_directions().all())
  alternate = vine.alternate_removal()
  assert alternate != [int(v) for v in vine.order]
  assert not bool(vine.peeling_directions(alternate).all())
  # The last tree's edge conditions on every variable but its own two.
  edges = vine._edges()
  inner = next(iter(edges[-1].given))
  with pytest.raises(ValueError, match="no remaining edge conditions on"):
    vine.peeling_directions(
      [inner, *(v for v in vine.order if int(v) != inner)]
    )
  with pytest.raises(ValueError, match="permutation"):
    vine.peeling_directions([1, 2, 3])
