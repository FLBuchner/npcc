"""The vine's one-direction log density: the density of its own sampler.

A :class:`~npcc.RosenblattBicop` averages its two Rosenblatt directions, so a
vine of them is not normalized. Taking one direction per edge, along an
order the variables can be drawn in, is; along the order of ``sample`` it
is the density of the vine's own draws. The pairs here are fitted with
hermetic backends on features in the copula scale itself, so the two
directions of every pair disagree.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import ClassVar, cast

import pytest
import pyvinecopulib as pv
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import SimplifiedContext

from npcc import (
  FitControlsRosenblattVinecop,
  RosenblattVinecop,
  select_structure,
)
from npcc.core import registry
from npcc.core.margin import MarginOptions
from tests.conftest import SkewedShiftBackend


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


def brute_force_mixture(
  vine: RosenblattVinecop, u: torch.Tensor, x: torch.Tensor | None = None
) -> tuple[torch.Tensor, int]:
  """The mean density over every valid removal order, and how many there are.

  Every permutation of the variables is tried as a removal order; the ones
  :meth:`~npcc.RosenblattVinecop.peeling_directions` accepts are the valid
  ones, and each contributes its product of directions with equal weight.
  """
  _, v_given_u, u_given_v = vine.logpdf_by_direction(u, x=x)
  logs = []
  for removal in itertools.permutations(int(v) for v in vine.order):
    try:
      chosen = vine.peeling_directions(removal)
    except ValueError:
      continue
    logs.append(torch.where(chosen[:, None], u_given_v, v_given_u).sum(dim=0))
  stacked = torch.stack(logs)
  return torch.logsumexp(stacked, dim=0) - math.log(len(logs)), len(logs)


@pytest.mark.parametrize(
  ("d", "structure"),
  [
    (3, "dvine"),
    (4, "cvine"),
    (4, "dvine"),
    (5, "selected"),
  ],
)
def test_order_mixture_is_the_mean_over_every_removal_order(
  d: int, structure: str, register_skewed_shift_backend: None
) -> None:
  """The recursion must be the plain mean over all ``2^(d-1)`` orders.

  It shares the removed variable's directions between the orders through a
  sub-vine at a time. Pairing a variable with the wrong parent, multiplying
  an edge's density into both branches, or weighting a branch by its
  number of edges rather than by one half would give another density, and
  the skewed backend's disagreeing directions make every such slip show.
  """
  u = gaussian_copula_sample(300, d, 0.5, seed=10 + d)
  order = list(range(1, d + 1))
  match structure:
    case "dvine":
      drawn = RVineStructure.from_order(order)
    case "cvine":
      drawn = pv.CVineStructure(order)
    case _:
      drawn = select_structure(u)
  vine = fit(u, drawn, backend="skewed-shift")
  points = gaussian_copula_sample(64, d, 0.2, seed=20 + d)
  expected, n_orders = brute_force_mixture(vine, points)
  assert n_orders == 2 ** (d - 1)
  mixture = vine.order_mixture_logpdf(points)
  assert mixture.dtype == torch.float64
  assert mixture.shape == (64,)
  torch.testing.assert_close(mixture, expected, atol=1e-10, rtol=1e-10)
  # It is neither the averaged vine nor the sampler's direction.
  averaged, _, u_given_v = vine.logpdf_by_direction(points)
  assert (mixture - averaged).abs().max() > 1e-3
  assert (mixture - u_given_v.sum(dim=0)).abs().max() > 1e-3


def test_order_mixture_reads_the_covariates_at_d5(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """With covariates, the mixture must still be the mean over the orders.

  The directions it combines are each pair's conditional densities given
  the covariates; a mixture that dropped ``x`` or read another row's would
  be the density of another model, and must move with the covariates.
  """
  vine, _ = vine5
  points = gaussian_copula_sample(48, 5, 0.3, seed=30)
  generator = torch.Generator().manual_seed(31)
  x = torch.rand(48, 1, generator=generator, dtype=torch.float64)
  expected, n_orders = brute_force_mixture(vine, points, x)
  assert n_orders == 16
  mixture = vine.order_mixture_logpdf(points, x=x)
  torch.testing.assert_close(mixture, expected, atol=1e-10, rtol=1e-10)
  moved = vine.order_mixture_logpdf(points, x=1.0 - x)
  assert (mixture - moved).abs().max() > 1e-3


def test_order_mixture_has_mass_one_at_d3(vine3: RosenblattVinecop) -> None:
  """The mixture must integrate to one where the average does not.

  Its point is a normalized density reading both regressions of every pair.
  A mixture whose weights did not sum to one, or that took one order's
  directions on a sub-vine of another, would not integrate to one.
  """
  vine = vine3
  m, limit = 40, 6.0
  step = 2.0 * limit / m
  axis = -limit + step * (torch.arange(m, dtype=torch.float64) + 0.5)
  z = torch.cartesian_prod(*([axis] * 3))
  log_weight = (
    -0.5 * (z * z).sum(dim=1)
    - 1.5 * math.log(2.0 * math.pi)
    + 3 * math.log(step)
  )
  mixture = vine.order_mixture_logpdf(torch.special.ndtr(z))
  assert torch.exp(mixture + log_weight).sum().item() == pytest.approx(
    1.0, abs=1e-3
  )
  averaged, _, _ = grid_mass(vine)
  assert abs(averaged - 1.0) > 0.05


def test_order_mixture_is_the_averaged_pair_at_d2(
  register_skewed_shift_backend: None,
) -> None:
  """With one pair, the two orders' mean must be the pair's averaged density.

  The orders of two variables are the pair's two directions, so the
  mixture is what :meth:`~npcc.RosenblattVinecop.logpdf` returns. Any other
  value would mean the recursion's base case or its one-half weight is off.
  """
  u = gaussian_copula_sample(300, 2, 0.6, seed=40)
  vine = fit(u, RVineStructure.from_order([1, 2]), backend="skewed-shift")
  points = gaussian_copula_sample(128, 2, 0.3, seed=41)
  _, v_given_u, u_given_v = vine.logpdf_by_direction(points)
  assert (v_given_u - u_given_v).abs().max() > 0.1
  torch.testing.assert_close(
    vine.order_mixture_logpdf(points), vine.logpdf(points)
  )


def test_order_mixture_refuses_a_truncated_vine_and_misshaped_directions(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """A truncated vine, or directions of another vine, must be refused.

  A truncated vine has more removal orders than the recursion counts, and
  directions with a row per edge of some other vine would be mixed along
  the wrong sub-vines; either would return a density that is not the mean
  over the orders, with no sign of it.
  """
  vine, _ = vine5
  directions = torch.zeros(10, 3, dtype=torch.float64)
  with pytest.raises(ValueError, match="one row per edge"):
    vine.mix_orders(directions[:9], directions[:9])
  u = gaussian_copula_sample(400, 4, 0.5, seed=50)
  truncated = fit(u, RVineStructure.from_order([1, 2, 3, 4], trunc_lvl=2))
  with pytest.raises(ValueError, match="untruncated"):
    truncated.order_mixture_logpdf(u[:8])


class ContextShiftBackend(SkewedShiftBackend):
  """:class:`SkewedShiftBackend`, shifted by the mean of its other features.

  ``Normal(1.2 w + 0.9 m, 0.7^2)`` on the probit scale, ``w`` the
  conditioning copula score and ``m`` the mean of every feature after it,
  zero where there is none. Under a simplified context those are the
  covariates alone; under the default one, the conditioning-set scores
  too. So the directions of every pair disagree, move with the covariates,
  and tell a simplified vine from a non-simplified one. The intercept is
  zero: added to the covariate's shift, ``SkewedShiftBackend``'s moves a
  first-tree law so far into the tail that the ``eps`` clamp on the pair's
  argument caps its h-function short of one, and the mass a higher tree's
  density puts above that cap, about one percent of an order's, is lost.
  """

  intercept: ClassVar[float] = 0.0
  shift: ClassVar[float] = 0.9

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    quantiles = super()._predict_quantiles(x, alphas)
    if x.shape[1] < 2:
      return quantiles
    return quantiles + self.shift * x[:, 1:].mean(dim=1, keepdim=True)


@pytest.fixture
def register_context_shift_backend() -> Iterator[None]:
  """Register :class:`ContextShiftBackend` as ``"context-shift"``."""

  def factory(**kwargs: object) -> ContextShiftBackend:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return ContextShiftBackend(**cast("MarginOptions", margin))

  registry.register_backend("context-shift", factory)
  try:
    yield
  finally:
    registry._REGISTRY.pop("context-shift", None)


def fit_context_shift(
  u: torch.Tensor,
  structure: RVineStructure,
  x: torch.Tensor | None = None,
  *,
  simplified: bool = True,
) -> RosenblattVinecop:
  """A vine of :class:`ContextShiftBackend` pairs, simplified by default."""
  controls = FitControlsRosenblattVinecop(
    backend="context-shift", transform="probit", device="cpu", pit_folds=1
  )
  context = SimplifiedContext() if simplified else None
  vine = RosenblattVinecop(None, structure, device="cpu", context=context)
  return vine.fit(u, controls, x=x)


def structure_edges(
  vine: RosenblattVinecop,
) -> list[tuple[int, int, frozenset[int]]]:
  """Each edge's two arguments and conditioning set, read off the structure.

  In the rows of :meth:`~npcc.RosenblattVinecop.logpdf_by_direction`: tree
  by tree, the first argument ``order[edge]`` and the second
  ``struct_array(tree, edge)``, conditioned on the second arguments of the
  trees below.
  """
  s, order = vine.structure, [int(v) for v in vine.order]
  return [
    (
      order[edge],
      int(s.struct_array(tree, edge)),
      frozenset(int(s.struct_array(t, edge)) for t in range(tree)),
    )
    for tree in range(vine.d - 1)
    for edge in range(vine.d - tree - 1)
  ]


def orders_by_enumeration(
  vine: RosenblattVinecop, u: torch.Tensor, x: torch.Tensor | None = None
) -> tuple[torch.Tensor, list[tuple[int, ...]]]:
  """The mean over the valid removal orders of their products, and the orders.

  Written from the vine's structure alone, apart from
  :meth:`~npcc.RosenblattVinecop.peeling_directions` and
  :meth:`~npcc.RosenblattVinecop.mix_orders`. Of the ``d!`` permutations, an
  order is valid when every edge loses one of its two arguments before any
  variable it is conditioned on: a conditional density is then integrated
  out at each removal. The edge contributes the density of whichever of its
  arguments goes first, given the other, and each order its product, with
  equal weight.
  """
  _, v_given_u, u_given_v = vine.logpdf_by_direction(u, x=x)
  edges = structure_edges(vine)
  orders: list[tuple[int, ...]] = []
  logs: list[torch.Tensor] = []
  for removal in itertools.permutations(sorted(int(v) for v in vine.order)):
    rank = {v: k for k, v in enumerate(removal)}
    if any(
      min(rank[a], rank[b]) > min(rank[v] for v in given)
      for a, b, given in edges
      if given
    ):
      continue
    first_goes = torch.tensor([rank[a] < rank[b] for a, b, _ in edges])
    orders.append(removal)
    logs.append(torch.where(first_goes[:, None], u_given_v, v_given_u).sum(0))
  mean = torch.logsumexp(torch.stack(logs), dim=0) - math.log(len(logs))
  return mean, orders


def normal_grid(
  d: int, m: int = 40, limit: float = 6.0
) -> tuple[torch.Tensor, torch.Tensor]:
  """Midpoint-rule nodes on the normal scores, as ``u``, and their log weights.

  :func:`grid_mass`'s rule: a density on ``(0, 1)^d`` times the standard
  normal densities is smooth in ``z = Phi^{-1}(u)`` and decays like a
  Gaussian, so the sum of ``exp(log density + log weight)`` is its mass to
  far below the tests' tolerance.
  """
  step = 2.0 * limit / m
  axis = -limit + step * (torch.arange(m, dtype=torch.float64) + 0.5)
  z = torch.cartesian_prod(*([axis] * d))
  log_weight = (
    -0.5 * (z * z).sum(dim=1)
    - 0.5 * d * math.log(2.0 * math.pi)
    + d * math.log(step)
  )
  return cast("torch.Tensor", torch.special.ndtr(z)), log_weight


@pytest.mark.parametrize(
  ("d", "structure"),
  [(3, "dvine"), (4, "cvine"), (4, "dvine"), (5, "selected")],
)
def test_simplified_order_mixture_with_covariates_is_the_mean_over_orders(
  d: int, structure: str, register_context_shift_backend: None
) -> None:
  """A simplified vine's mixture must be the mean over its valid orders.

  S4 reads the mixture off a simplified vine with covariates, whose pairs
  beyond the first tree condition on the covariates alone. The recursion
  must still average, with equal weight, the products of exactly the
  ``2^(d-1)`` orders that can be drawn, not all ``d!`` permutations, read at
  each point's own covariates. Pairing a removed variable with the wrong
  sub-vine, weighting a branch other than by one half, or reading the
  covariates of another row or the conditioning values the simplified
  pairs ignore would give another density.
  """
  generator = torch.Generator().manual_seed(60 + d)
  u = gaussian_copula_sample(300, d, 0.5, seed=60 + d)
  x = torch.rand(300, 1, generator=generator, dtype=torch.float64)
  order = list(range(1, d + 1))
  match structure:
    case "dvine":
      drawn = RVineStructure.from_order(order)
    case "cvine":
      drawn = pv.CVineStructure(order)
    case _:
      drawn = select_structure(u)
  vine = fit_context_shift(u, drawn, x)
  points = gaussian_copula_sample(64, d, 0.2, seed=70 + d)
  x_test = torch.rand(64, 1, generator=generator, dtype=torch.float64)

  expected, orders = orders_by_enumeration(vine, points, x_test)
  assert len(orders) == 2 ** (d - 1) < math.factorial(d)
  # The enumeration's orders are the ones the sampler's peeling accepts.
  for removal in orders:
    vine.peeling_directions(removal)
  mixture = vine.order_mixture_logpdf(points, x=x_test)
  assert mixture.dtype == torch.float64
  assert mixture.shape == (64,)
  torch.testing.assert_close(mixture, expected, atol=1e-10, rtol=1e-10)

  # The directions disagree, so the orders' products differ.
  _, v_given_u, u_given_v = vine.logpdf_by_direction(points, x=x_test)
  assert (v_given_u - u_given_v).abs().max() > 0.1
  # The mixture moves with the covariates, and the simplified pairs ignore
  # the conditioning values the non-simplified ones read.
  moved = vine.order_mixture_logpdf(points, x=1.0 - x_test)
  assert (mixture - moved).abs().max() > 1e-3
  full = fit_context_shift(u, drawn, x, simplified=False)
  unsimplified = full.order_mixture_logpdf(points, x=x_test)
  assert (mixture - unsimplified).abs().max() > 1e-3


@pytest.mark.parametrize("covariate", [None, 0.2, 0.8])
def test_simplified_order_mixture_has_mass_one_at_d3(
  covariate: float | None, register_context_shift_backend: None
) -> None:
  """The simplified vine's mixture must integrate to one at each covariate.

  The orders arm is scored as a density over the copula alone at each
  test point's covariates. A mixture that did not integrate to one, with
  or without covariates, would shift every log score of the arm by its
  log mass, where the averaged density, whose directions disagree, does
  not integrate to one.
  """
  u = gaussian_copula_sample(400, 3, 0.6, seed=80)
  generator = torch.Generator().manual_seed(81)
  x = (
    None
    if covariate is None
    else torch.rand(400, 1, generator=generator, dtype=torch.float64)
  )
  vine = fit_context_shift(u, RVineStructure.from_order([1, 2, 3]), x)
  grid, log_weight = normal_grid(3)
  x_grid = (
    None
    if covariate is None
    else torch.full((grid.shape[0], 1), covariate, dtype=torch.float64)
  )
  averaged, v_given_u, u_given_v = vine.logpdf_by_direction(grid, x=x_grid)
  mixture = vine.mix_orders(v_given_u, u_given_v)
  mass = torch.exp(mixture + log_weight).sum().item()
  assert mass == pytest.approx(1.0, abs=1e-3)
  assert abs(torch.exp(averaged + log_weight).sum().item() - 1.0) > 0.05
