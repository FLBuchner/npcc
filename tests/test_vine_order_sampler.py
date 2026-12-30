"""Drawing a vine along any removal order, and from the mixture over them.

:meth:`~npcc.RosenblattVinecop.reordered` relabels a fitted vine so that its
sampler removes the variables in a chosen order;
:meth:`~npcc.RosenblattVinecop.order_inverse_rosenblatt` draws each point
along an order of its own, and :meth:`~npcc.RosenblattVinecop.sample` draws
the orders too, the sampler of :meth:`~npcc.RosenblattVinecop.logpdf`. The
pairs are fitted with hermetic backends whose two directions disagree, so a
draw along the wrong direction of any edge has another density.
"""

from __future__ import annotations

import itertools
import math
from typing import Literal, cast

import pytest
import torch
from pyvinecopulib import RVineStructure
from scipy import stats

from npcc import (
  FitControlsRosenblattVinecop,
  RosenblattVinecop,
  select_structure,
)
from tests.test_vine_directions import fit_context_shift, normal_grid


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


def fit_vine(
  u: torch.Tensor,
  structure: RVineStructure,
  x: torch.Tensor | None,
  backend: str,
) -> RosenblattVinecop:
  controls = FitControlsRosenblattVinecop(
    backend=backend, transform="probit", device="cpu", pit_folds=1
  )
  return RosenblattVinecop(None, structure, device="cpu").fit(u, controls, x=x)


def with_covariate(
  n: int, d: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Copula data whose every variable the covariate shifts, and the covariate."""
  u = gaussian_copula_sample(n, d, 0.5, seed=seed)
  generator = torch.Generator().manual_seed(seed + 1)
  x = torch.rand(n, 1, generator=generator, dtype=torch.float64)
  shifted = torch.special.ndtr(torch.special.ndtri(u) + 0.8 * x)
  return cast("torch.Tensor", shifted), x


@pytest.fixture
def vine3(
  register_skewed_shift_backend: None,
) -> tuple[RosenblattVinecop, torch.Tensor]:
  # The skewed law's two directions disagree on every edge, so each order's
  # density is its own; its pairs read the covariate as a feature.
  u, x = with_covariate(400, 3, seed=2)
  return fit_vine(u, select_structure(u), x, "skewed-shift"), x


@pytest.fixture
def vine5(
  register_linear_gaussian_backend: None,
) -> tuple[RosenblattVinecop, torch.Tensor]:
  u, x = with_covariate(400, 5, seed=4)
  return fit_vine(u, select_structure(u), x, "linear-gaussian"), x


@pytest.fixture
def simplified3(register_context_shift_backend: None) -> RosenblattVinecop:
  """A simplified D-vine on three variables whose pairs read a covariate."""
  u, x = with_covariate(400, 3, seed=6)
  return fit_context_shift(u, RVineStructure.from_order([1, 2, 3]), x)


def peeled(
  vine: RosenblattVinecop,
  removal: list[int],
  u: torch.Tensor,
  x: torch.Tensor | None,
) -> torch.Tensor:
  """The density of ``removal``'s directions, read off the vine itself."""
  _, v_given_u, u_given_v = vine.logpdf_by_direction(u, x=x)
  chosen = vine.peeling_directions(removal)[:, None]
  return torch.where(chosen, u_given_v, v_given_u).sum(dim=0)


def log_jacobian(
  vine: RosenblattVinecop, u: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
  """``log |det dR/du|`` of the vine's Rosenblatt transform ``R``, at ``u``.

  Central differences in the normal scores ``z = Phi^{-1}(u)``, where the
  pairs' laws are shifted normals and ``R`` is smooth with bounded
  derivatives, so the step's error is of order ``h^2`` there; the chain rule
  then divides by ``phi(z)``. Differences taken in ``u`` itself meet the
  curvature of ``Phi^{-1}`` near the edges of the unit interval, whose
  third derivative grows like ``(1 - u)^-3`` and leaves an error of order
  ``(h / (1 - u))^2`` at a draw near one.
  """
  m, d = u.shape
  h = 1e-5
  z = torch.special.ndtri(u)
  shifts = h * torch.eye(d, dtype=torch.float64)
  ahead = torch.special.ndtr(z[:, None, :] + shifts).reshape(-1, d)
  behind = torch.special.ndtr(z[:, None, :] - shifts).reshape(-1, d)
  x_rep = x.repeat_interleave(d, dim=0)
  jac = vine.rosenblatt(ahead, x=x_rep) - vine.rosenblatt(behind, x=x_rep)
  # Row j of the block is the derivative along z_j: the transpose of dR/dz,
  # whose determinant it shares.
  jac = (jac / (2.0 * h)).reshape(m, d, d)
  log_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
  log_det = torch.linalg.slogdet(jac).logabsdet
  return cast("torch.Tensor", log_det - log_phi.sum(dim=1))


def chi_square(
  draws: torch.Tensor, log_density: torch.Tensor, grid: torch.Tensor
) -> float:
  """Pearson's statistic of the draws in 64 cells, against a density's masses.

  The cells cut every axis at the normal scores ``-0.9``, ``0`` and ``0.9``,
  which are edges of :func:`normal_grid`'s midpoint cells, so each node
  lies wholly in one cell and a cell's mass is the sum of its nodes'.
  ``log_density`` is the density times the rule's weights at the nodes.
  """
  edges = torch.tensor([-0.9, 0.0, 0.9], dtype=torch.float64)

  def cell(u: torch.Tensor) -> torch.Tensor:
    index = torch.bucketize(torch.special.ndtri(u), edges)
    return (index * torch.tensor([16, 4, 1])).sum(dim=1)

  masses = torch.zeros(64, dtype=torch.float64).index_add_(
    0, cell(grid), torch.exp(log_density)
  )
  masses = masses / masses.sum()
  observed = torch.bincount(cell(draws), minlength=64).to(torch.float64)
  expected = draws.shape[0] * masses
  return float(((observed - expected) ** 2 / expected).sum())


def test_removal_orders_are_every_valid_order(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """The orders must be exactly the valid ones, the sampler's first.

  The mixture's sampler picks among these orders with equal probability. A
  missing order, a duplicate, or an invalid one would draw from another
  mixture than the one :meth:`~npcc.RosenblattVinecop.logpdf` scores. Orders
  asked for by index must be the ones of the full list, since the sampler
  reads only those it drew.
  """
  vine, _ = vine5
  orders = vine.removal_orders()
  valid = []
  for removal in itertools.permutations(int(v) for v in vine.order):
    try:
      vine.peeling_directions(removal)
    except ValueError:
      continue
    valid.append(list(removal))
  assert len(orders) == 16
  assert sorted(orders) == sorted(valid)
  assert orders[0] == [int(v) for v in vine.order]
  assert vine.removal_orders([9, 0, 9]) == [orders[9], orders[0], orders[9]]
  with pytest.raises(ValueError, match=r"indices must lie in \[0, 16\)"):
    vine.removal_orders([16])


@pytest.mark.parametrize("which", range(4))
def test_draws_along_each_order_have_that_orders_density_at_d3(
  which: int, vine3: tuple[RosenblattVinecop, torch.Tensor]
) -> None:
  """A draw along one order must have that order's one-direction density.

  The draws are ``u = S(w)``, ``w`` uniform, with ``S`` the inverse of the
  reordered vine's Rosenblatt transform ``R``, so their density is
  ``|det dR/du|``. A pair left in the wrong direction, or moved to the
  wrong slot, would make that another density than the product of the
  order's directions the mixture averages; a draw that ``R`` did not map
  back to its uniforms would not have been drawn along the order at all.
  """
  vine, _ = vine3
  removal = vine.removal_orders()[which]
  reordered = vine.reordered(removal)
  m, d = 24, 3
  generator = torch.Generator().manual_seed(10 + which)
  w = 0.02 + 0.96 * torch.rand(m, d, generator=generator, dtype=torch.float64)
  x = torch.rand(m, 1, generator=generator, dtype=torch.float64)
  orders = torch.full((m,), which)
  u = vine.order_inverse_rosenblatt(w, orders=orders, x=x)
  assert torch.equal(u, reordered.inverse_rosenblatt(w, x=x))
  torch.testing.assert_close(
    reordered.rosenblatt(u, x=x), w, atol=1e-8, rtol=0.0
  )
  log_det = log_jacobian(reordered, u, x)
  torch.testing.assert_close(
    peeled(vine, removal, u, x), log_det, atol=1e-6, rtol=0.0
  )
  # The orders' densities differ, so the test tells the orders apart.
  others = [r for r in vine.removal_orders() if r != removal]
  for other in others:
    assert (peeled(vine, other, u, x) - log_det).abs().max() > 1e-3


def test_a_reordered_vine_is_the_same_model_at_d5(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """Relabeling must change only the order, never the vine's densities.

  At ``d = 5`` an edge of the third tree conditions on two values, so a
  relabeling that handed a non-simplified pair its conditioning values in
  another column order than it was fitted on would move the averaged
  density; a pair in the wrong slot or direction would move the
  directional products. The original vine must be left as it was.
  """
  vine, _ = vine5
  u = gaussian_copula_sample(64, 5, 0.3, seed=20)
  generator = torch.Generator().manual_seed(21)
  x = torch.rand(64, 1, generator=generator, dtype=torch.float64)
  before = vine.logpdf_by_direction(u, x=x)
  for removal in vine.removal_orders():
    reordered = vine.reordered(removal)
    assert [int(v) for v in reordered.order] == removal
    averaged, _, u_given_v = reordered.logpdf_by_direction(u, x=x)
    torch.testing.assert_close(averaged, before[0])
    torch.testing.assert_close(
      u_given_v.sum(dim=0), peeled(vine, removal, u, x)
    )
  after = vine.logpdf_by_direction(u, x=x)
  for old, new in zip(before, after, strict=True):
    assert torch.equal(old, new)


def test_the_sampler_order_draws_what_inverse_rosenblatt_draws_at_d5(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """Order ``0`` must give the one-order sampler's draws bit for bit.

  The one-order sampler is :meth:`inverse_rosenblatt`, which the
  orders sampler leaves as it is; drawing along its own order through the
  relabeled vine must reproduce it exactly, conditioning values and
  covariates included, so the two samplers differ only where the order
  does. Every other order must draw something else from the same levels.
  """
  vine, _ = vine5
  m = 48
  generator = torch.Generator().manual_seed(22)
  w = torch.rand(m, 5, generator=generator, dtype=torch.float64)
  x = torch.rand(m, 1, generator=generator, dtype=torch.float64)
  onedir = vine.inverse_rosenblatt(w, x=x)
  along = vine.order_inverse_rosenblatt(
    w, orders=torch.zeros(m, dtype=torch.long), x=x
  )
  assert torch.equal(along, onedir)
  for j in range(1, 16):
    other = vine.order_inverse_rosenblatt(w, orders=torch.full((m,), j), x=x)
    assert (other - onedir).abs().max() > 1e-3


def test_each_point_is_drawn_along_its_own_order(
  vine3: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """Point ``i`` must be drawn along ``orders[i]``, at its covariate row.

  The orders of a mixed call are split into one cascade per order and the
  results put back; a point put back in another row, drawn along another
  point's order, or at another row's covariates would be a draw of
  another law.
  """
  vine, _ = vine3
  m = 40
  generator = torch.Generator().manual_seed(23)
  w = torch.rand(m, 3, generator=generator, dtype=torch.float64)
  x = torch.rand(m, 1, generator=generator, dtype=torch.float64)
  orders = torch.randint(4, (m,), generator=generator)
  mixed = vine.order_inverse_rosenblatt(w, orders=orders, x=x)
  for j, removal in enumerate(vine.removal_orders()):
    rows = orders == j
    assert bool(rows.any())
    expected = vine.reordered(removal).inverse_rosenblatt(w[rows], x=x[rows])
    assert torch.equal(mixed[rows], expected)


@pytest.mark.parametrize("fixture", ["vine3", "vine5"])
def test_each_draw_picks_an_order_uniformly_at_random(
  fixture: str,
  request: pytest.FixtureRequest,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """By default every order must be picked with probability ``2^-(d-1)``.

  The mixture weighs its orders equally, so a sampler favoring one, or
  never reaching one, draws from another mixture. Each order's count over
  many draws must lie within four binomial standard deviations of its
  share, and the orders must not follow the draws' positions, which is
  the stratified allocation, not independent draws.
  """
  vine, _ = cast(
    "tuple[RosenblattVinecop, torch.Tensor]", request.getfixturevalue(fixture)
  )
  k = 2 ** (vine.d - 1)
  seen: list[torch.Tensor] = []

  def record(
    w: torch.Tensor, /, *, orders: torch.Tensor, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    del x
    seen.append(orders)
    return w

  monkeypatch.setattr(vine, "order_inverse_rosenblatt", record)
  n = 1000 * k
  vine.sample(n, seeds=[11])
  counts = torch.bincount(seen[0], minlength=k).to(torch.float64)
  assert counts.shape == (k,)
  sd = math.sqrt(n * (1 / k) * (1 - 1 / k))
  assert ((counts - n / k).abs() <= 4.0 * sd).all()
  assert stats.chisquare(counts.numpy()).pvalue > 1e-3
  assert not torch.equal(seen[0], torch.arange(n) % k)
  vine.sample(n, seeds=[11], allocation="stratified")
  assert torch.equal(seen[1], torch.arange(n) % k)


@pytest.mark.parametrize("covariate", [0.2, 0.8])
def test_the_draws_have_the_order_mixture_law_at_each_covariate(
  covariate: float, simplified3: RosenblattVinecop
) -> None:
  """The empirical law of many draws must be the order mixture's at ``x``.

  Pearson's statistic of 20000 draws in 64 cells against the mixture's
  cell masses must stay below the 0.999 quantile of its chi-square law on
  63 degrees of freedom. The one-direction sampler's draws, and the
  mixture's own at the other covariate, must exceed it: the test tells the
  mixture from one of its orders, and the draws move with the covariate as
  the density does.
  """
  vine = simplified3
  n = 20000
  grid, log_weight = normal_grid(3)

  def masses(at: float) -> torch.Tensor:
    x_grid = torch.full((grid.shape[0], 1), at, dtype=torch.float64)
    return vine.logpdf(grid, x=x_grid) + log_weight

  x = torch.full((n, 1), covariate, dtype=torch.float64)
  draws = vine.sample(n, seeds=[12], x=x)
  limit = float(stats.chi2.ppf(0.999, df=63))
  assert chi_square(draws, masses(covariate), grid) < limit
  onedir = vine.sample_along_order(n, seeds=[12], x=x)
  assert chi_square(onedir, masses(covariate), grid) > limit
  assert chi_square(draws, masses(1.0 - covariate), grid) > limit


def test_seeded_draws_repeat_and_both_allocations_share_their_levels(
  vine3: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """A seed must fix the draws, and an allocation only the orders.

  A sampler whose seeded draws moved from call to call could not be
  reproduced. The two allocations read the same levels, so a draw that
  lands on the same order under both must be the same draw up to rounding,
  and the covariates must be read row by row.
  """
  vine, _ = vine3
  n = 64
  generator = torch.Generator().manual_seed(30)
  x = torch.rand(n, 1, generator=generator, dtype=torch.float64)
  first = vine.sample(n, seeds=[7], x=x)
  assert first.shape == (n, 3)
  assert torch.equal(first, vine.sample(n, seeds=[7], x=x))
  assert not torch.equal(first, vine.sample(n, seeds=[8], x=x))
  stratified = vine.sample(n, seeds=[7], x=x, allocation="stratified")
  assert torch.equal(
    stratified, vine.sample(n, seeds=[7], x=x, allocation="stratified")
  )
  base = torch.Generator().manual_seed(7)
  uniforms = torch.rand(n, 4, generator=base, dtype=torch.float64)
  random = torch.clamp((uniforms[:, 0] * 4).long(), max=3)
  same = random == torch.arange(n) % 4
  assert bool(same.any())
  # The same draw, through a cascade over other rows, whose vectorized
  # arithmetic may round differently in the last place.
  torch.testing.assert_close(
    first[same], stratified[same], atol=1e-12, rtol=0.0
  )
  expected = vine.order_inverse_rosenblatt(uniforms[:, 1:], orders=random, x=x)
  assert torch.equal(first, expected)


def test_the_orders_sampler_refuses_what_it_cannot_draw(
  vine3: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """Misaligned covariates, bad orders and unknown allocations must raise.

  Covariates of another length would be read at another draw's row; an
  order index outside the orders, or a fractional one, would land on no
  order; an allocation it does not know would otherwise fall back to one
  silently.
  """
  vine, x = vine3
  w = torch.full((10, 3), 0.5, dtype=torch.float64)
  with pytest.raises(ValueError, match="one row per observation"):
    vine.sample(10, x=x[:3])
  with pytest.raises(ValueError, match="one covariate row per point"):
    vine.order_inverse_rosenblatt(
      w, orders=torch.zeros(10, dtype=torch.long), x=x[:3]
    )
  with pytest.raises(
    ValueError, match=r"orders must be one integer in \[0, 4\)"
  ):
    vine.order_inverse_rosenblatt(w, orders=torch.full((10,), 4))
  with pytest.raises(ValueError, match="orders must be one integer"):
    vine.order_inverse_rosenblatt(w, orders=torch.zeros(10))
  with pytest.raises(ValueError, match=r"levels of shape \(n, 3\)"):
    vine.order_inverse_rosenblatt(w[:, :2], orders=torch.zeros(10).long())
  # A value outside the declared ones on purpose, to prove the guard fires.
  unknown = cast("Literal['random', 'stratified']", "even")
  with pytest.raises(ValueError, match="allocation must be"):
    vine.sample(10, allocation=unknown)


def test_reordered_refuses_an_invalid_order(
  vine3: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """An order that is not a valid removal order must be refused.

  Its directions would not integrate to one, so a vine relabeled along it
  would draw from no density of the fitted pairs.
  """
  vine, _ = vine3
  inner = next(iter(vine._edges()[-1].given))
  rest = [int(v) for v in vine.order if int(v) != inner]
  with pytest.raises(ValueError, match="no remaining edge conditions on"):
    vine.reordered([inner, *rest])
