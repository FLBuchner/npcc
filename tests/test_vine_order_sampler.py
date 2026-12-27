"""Drawing a vine along any removal order, and from the mixture over them.

:meth:`~npcc.RosenblattVinecop.reordered` relabels a fitted vine so that its
sampler removes the variables in a chosen order;
:meth:`~npcc.RosenblattVinecop.sample_orders` spreads draws over every order,
the sampler of :meth:`~npcc.RosenblattVinecop.order_mixture_logpdf`. The
pairs are fitted with hermetic backends whose two directions disagree, so a
draw along the wrong direction of any edge has another density.
"""

from __future__ import annotations

import itertools
from typing import cast

import pytest
import torch
from pyvinecopulib import RVineStructure

from npcc import (
  FitControlsRosenblattVinecop,
  RosenblattVinecop,
  select_structure,
)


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
  return torch.special.ndtr(torch.special.ndtri(u) + 0.8 * x), x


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


def test_removal_orders_are_every_valid_order(
  vine5: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """The orders must be exactly the valid ones, the sampler's first.

  The mixture's sampler gives each order an equal share of the draws. A
  missing order, a duplicate, or an invalid one would draw from another
  mixture than the one :meth:`order_mixture_logpdf` scores.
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


@pytest.mark.parametrize("which", range(4))
def test_draws_along_each_order_have_that_orders_density_at_d3(
  which: int, vine3: tuple[RosenblattVinecop, torch.Tensor]
) -> None:
  """A reordered vine must draw from its order's one-direction density.

  The draws are ``u = S(w)``, ``w`` uniform, with ``S`` the reordered
  vine's inverse Rosenblatt transform, so their density is
  ``|det dR/du|``. A pair left in the wrong direction, or moved to the
  wrong slot, would make that another density than the product of the
  order's directions the mixture averages.
  """
  vine, _ = vine3
  removal = vine.removal_orders()[which]
  reordered = vine.reordered(removal)
  m, d, h = 24, 3, 1e-5
  generator = torch.Generator().manual_seed(10 + which)
  w = 0.02 + 0.96 * torch.rand(m, d, generator=generator, dtype=torch.float64)
  x = torch.rand(m, 1, generator=generator, dtype=torch.float64)
  u = reordered.inverse_rosenblatt(w, x=x)
  torch.testing.assert_close(
    reordered.rosenblatt(u, x=x), w, atol=1e-8, rtol=0.0
  )
  shifts = h * torch.eye(d, dtype=torch.float64)
  ahead = (u[:, None, :] + shifts).reshape(-1, d)
  behind = (u[:, None, :] - shifts).reshape(-1, d)
  x_rep = x.repeat_interleave(d, dim=0)
  jac = reordered.rosenblatt(ahead, x=x_rep) - reordered.rosenblatt(
    behind, x=x_rep
  )
  jac = (jac / (2.0 * h)).reshape(m, d, d)
  log_det = torch.linalg.slogdet(jac).logabsdet
  torch.testing.assert_close(
    peeled(vine, removal, u, x), log_det, atol=1e-5, rtol=0.0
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


def test_sample_orders_spreads_the_draws_evenly_over_the_orders(
  vine3: tuple[RosenblattVinecop, torch.Tensor],
) -> None:
  """Draw ``i`` must come from order ``i mod 4``, at its own covariate row.

  The mixture's draws are a stratified sample only if every order holds its
  share; draws made at another row's covariates, or all along the
  sampler's order, would be draws of another density. Seeded draws must
  repeat.
  """
  vine, _ = vine3
  n = 10
  generator = torch.Generator().manual_seed(30)
  x = torch.rand(n, 1, generator=generator, dtype=torch.float64)
  draws = vine.sample_orders(n, seeds=[7], x=x)
  assert draws.shape == (n, 3)
  assert torch.equal(draws, vine.sample_orders(n, seeds=[7], x=x))
  for j, removal in enumerate(vine.removal_orders()):
    rows = torch.arange(j, n, 4)
    expected = vine.reordered(removal).sample(
      int(rows.numel()), seeds=[7, j], x=x[rows]
    )
    assert torch.equal(draws[rows], expected)
  with pytest.raises(ValueError, match="one covariate row per draw"):
    vine.sample_orders(n, x=x[:3])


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
