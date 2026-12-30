"""The default density and draws of a vine, and of what holds one.

:class:`~npcc.RosenblattVinecop`, a :class:`~npcc.RosenblattMixture` of vines
and the :class:`~npcc.RosenblattDist` around either must evaluate and draw
from one distribution: the equal-weight mixture over the orders each vine can
be drawn in. So must a :class:`~npcc.RosenblattBicop`, the mixture of its two
directions. The product of the pairs' averages and the draws along one order
stay available under names of their own. The pairs are fitted with hermetic
backends whose two directions disagree, so the three densities differ.
"""

from __future__ import annotations

import math
from typing import Literal, TypeAlias, cast

import pytest
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import SimplifiedContext
from scipy import stats

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattBicop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  forecast_at,
  mixture_log_density,
)
from tests.test_vine_directions import (
  fit,
  gaussian_copula_sample,
  normal_grid,
  orders_by_enumeration,
)
from tests.test_vine_order_sampler import chi_square

Kind: TypeAlias = Literal["vine", "mixture", "dist"]
KINDS: tuple[Kind, ...] = ("vine", "mixture", "dist")

#: The 0.999 quantile of the chi-square law of :func:`chi_square`'s 64 cells.
LIMIT = float(stats.chi2.ppf(0.999, df=63))


@pytest.fixture
def vines(register_skewed_shift_backend: None) -> list[RosenblattVinecop]:
  """Two vines on three variables, along two structures."""
  u = gaussian_copula_sample(40, 3, 0.6, seed=1)
  return [
    fit(u, RVineStructure.from_order(order), backend="skewed-shift")
    for order in ([1, 2, 3], [2, 3, 1])
  ]


def normal_margins(d: int) -> list[ConditionalMargin]:
  """Unfitted margins whose law is the standard normal, whatever the data."""
  return [
    create_backend(
      "normal-quantile",
      transform="identity",
      quantile_table_config=QuantileTableConfig(),
      eps=1e-6,
      device="cpu",
      batch_size=None,
    )
    for _ in range(d)
  ]


def around(
  kind: Kind, vines: list[RosenblattVinecop]
) -> RosenblattVinecop | RosenblattMixture | RosenblattDist:
  """The vine, the mixture of both, or its distribution on normal margins."""
  if kind == "vine":
    return vines[0]
  mixture = RosenblattMixture(vines)
  if kind == "mixture":
    return mixture
  y = torch.special.ndtri(gaussian_copula_sample(40, 3, 0.6, seed=1))
  controls = FitControlsRosenblattVinecop(
    backend="skewed-shift", transform="probit", device="cpu", pit_folds=1
  )
  return RosenblattDist(mixture, normal_margins(3)).fit(y, controls)


def copula_log_density(
  model: RosenblattVinecop | RosenblattMixture | RosenblattDist,
  u: torch.Tensor,
) -> torch.Tensor:
  """The model's log density at ``u``, less the normal margins' if it has any."""
  if not isinstance(model, RosenblattDist):
    return model.logpdf(u)
  z = torch.special.ndtri(u)
  margins = -0.5 * (z * z).sum(dim=1) - 0.5 * z.shape[1] * math.log(2 * math.pi)
  return cast("torch.Tensor", model.logpdf(z) - margins)


@pytest.mark.usefixtures("register_hermetic_backends")
@pytest.mark.parametrize("kind", KINDS)
def test_the_density_has_mass_one_at_d3(
  kind: Kind, vines: list[RosenblattVinecop]
) -> None:
  """Each class's ``logpdf`` must integrate to one.

  A class that reached its vines through the product of the pairs' averages
  would report a log score that is off by the log of that product's
  integral, which differs from one here.
  """
  grid, log_weight = normal_grid(3)
  model = around(kind, vines)
  log_density = copula_log_density(model, grid)
  mass = float(torch.exp(log_density + log_weight).sum())
  assert mass == pytest.approx(1.0, abs=2e-3)
  averages = mixture_log_density(
    torch.stack([v.pair_average_logpdf(grid) for v in vines])
  )
  assert abs(float(torch.exp(averages + log_weight).sum()) - 1.0) > 0.05


@pytest.mark.usefixtures("register_hermetic_backends")
@pytest.mark.parametrize("kind", KINDS)
def test_the_draws_have_the_density(
  kind: Kind, vines: list[RosenblattVinecop]
) -> None:
  """Each class's ``sample`` must draw from its own ``logpdf``.

  Pearson's statistic of 20000 draws in 64 cells against the density's cell
  masses must stay below the 0.999 quantile of its chi-square law, and the
  share of draws with ``U_1 < 0.5`` and ``U_2 < 0.5`` within four standard
  errors of its probability. The draws along one order of each vine must
  fail the first: a class still drawing along that order would simulate
  another distribution than the one it scores.
  """
  n = 20000
  grid, log_weight = normal_grid(3)
  model = around(kind, vines)
  log_mass = copula_log_density(model, grid) + log_weight
  draws = model.sample(n, seeds=[12])
  if isinstance(model, RosenblattDist):
    draws = torch.special.ndtr(draws)
  assert chi_square(draws, log_mass, grid) < LIMIT
  inside = ((grid[:, 0] < 0.5) & (grid[:, 1] < 0.5)).double()
  p = float((torch.exp(log_mass) * inside).sum())
  share = float(((draws[:, 0] < 0.5) & (draws[:, 1] < 0.5)).double().mean())
  assert abs(share - p) < 4.0 * math.sqrt(p * (1.0 - p) / n)
  one_order = vines[0] if kind == "vine" else RosenblattMixture(vines)
  along = one_order.sample_along_order(n, seeds=[12])
  assert chi_square(along, log_mass, grid) > LIMIT


@pytest.mark.usefixtures("register_hermetic_backends")
def test_the_mixture_and_the_distribution_average_the_vines_orders(
  vines: list[RosenblattVinecop],
) -> None:
  """A mixture's and a distribution's density must be built from the orders.

  Both must equal the mean over the vines of the mean over each one's
  orders, enumerated here from the structures alone. A path that read a
  vine through another method than its ``logpdf`` would give another value,
  and ``pdf``, ``loglik`` and ``member_logpdfs`` are paths of their own.
  """
  points = gaussian_copula_sample(48, 3, 0.2, seed=30)
  members = torch.stack([orders_by_enumeration(v, points)[0] for v in vines])
  expected = mixture_log_density(members)
  mixture = RosenblattMixture(vines)
  close = torch.testing.assert_close
  close(mixture.member_logpdfs(points), members)
  close(mixture.logpdf(points), expected)
  close(mixture.pdf(points), torch.exp(expected))
  close(mixture.loglik(points), expected.sum())
  dist = around("dist", vines)
  z = torch.special.ndtri(points)
  margins = torch.distributions.Normal(0.0, 1.0).log_prob(z).sum(dim=1)
  close(dist.logpdf(z) - margins, expected)
  close(dist.pdf(z), torch.exp(expected + margins))


def test_every_public_density_of_a_vine_is_the_mixtures(
  vines: list[RosenblattVinecop],
) -> None:
  """No public member may still answer with the product of the averages.

  ``pdf``, ``logpdf``, ``loglik`` and ``cdf`` are inherited and share one
  hook and one sampler; a member with a path of its own, the batched one
  included, would describe another distribution than the rest.
  """
  vine = vines[0]
  points = gaussian_copula_sample(32, 3, 0.2, seed=31)
  expected, _ = orders_by_enumeration(vine, points)
  assert (expected - vine.pair_average_logpdf(points)).abs().max() > 0.01
  torch.testing.assert_close(vine.logpdf(points), expected)
  torch.testing.assert_close(vine.pdf(points), torch.exp(expected))
  torch.testing.assert_close(vine.loglik(points), expected.sum())
  simplified = RosenblattVinecop(
    vine.pair_copulas, vine.structure, context=SimplifiedContext()
  )
  assert torch.equal(
    simplified.logpdf(points, batched=True), simplified.logpdf(points)
  )
  draws = vine.sample(500, qrng=True, seeds=[3])
  below = (draws[None] <= points[:, None]).all(dim=2).double().mean(dim=1)
  assert torch.equal(vine.cdf(points, N=500, seeds=[3]), below)


def test_the_fitted_density_is_the_mixture_over_the_orders(
  register_linear_gaussian_backend: None,
) -> None:
  """``fitted_logpdf`` must estimate the density ``logpdf`` evaluates.

  It is the held-out score of the same model. Summing the pairs' averages
  instead, for a vine or for a mixture's members, would score a product
  that is not a density. With one fold the fitted rows are read in sample,
  where the first tree's values are ``logpdf``'s own.
  """
  u = gaussian_copula_sample(200, 3, 0.5, seed=5)
  vine = fit(u, RVineStructure.from_order([1, 2, 3]))
  _, v_given_u, u_given_v = vine.fitted_logpdf_by_direction()
  fitted = vine.fitted_logpdf()
  assert torch.equal(fitted, vine.mix_orders(v_given_u, u_given_v))
  torch.testing.assert_close(fitted, vine.logpdf(u))
  assert (fitted - vine.fitted_pair_average_logpdf()).abs().max() > 1e-3
  mixture = RosenblattMixture([vine])
  torch.testing.assert_close(mixture.fitted_logpdf(), fitted)


@pytest.fixture
def pair(register_skewed_shift_backend: None) -> RosenblattBicop:
  controls = FitControlsRosenblattBicop(
    backend="skewed-shift", transform="probit", device="cpu", pit_folds=1
  )
  u = gaussian_copula_sample(40, 2, 0.6, seed=1)
  return RosenblattBicop().fit(u, controls)


def test_a_pairs_draws_have_its_density(pair: RosenblattBicop) -> None:
  """``RosenblattBicop.sample`` must draw from the average of the directions.

  Drawing the first argument first every time simulates the ``V | U``
  direction alone, whose first margin is uniform where the average's is not:
  the probability of ``U_1 < 0.3`` tells the two apart.
  """
  n = 20000
  grid, log_weight = normal_grid(2, m=200)
  mass = pair.pdf(grid) * torch.exp(log_weight)
  assert float(mass.sum()) == pytest.approx(1.0, abs=1e-3)
  # An edge of the grid's cells, so the nodes below it hold the probability.
  edge = float(torch.special.ndtr(torch.tensor(-0.54, dtype=torch.float64)))
  draws = pair.sample(n, seeds=[4])
  for column in (0, 1):
    p = float(mass[grid[:, column] < edge].sum())
    se = math.sqrt(p * (1.0 - p) / n)
    share = float((draws[:, column] < edge).double().mean())
    assert abs(share - p) < 4.0 * se
    assert abs(edge - p) > 40.0 * se


def test_a_pair_draws_each_row_at_its_covariates(
  register_context_shift_backend: None,
) -> None:
  """Draw ``i`` must be made at covariate row ``i``, in its own direction.

  The rows are split between the directions and put back; a split that
  misaligned the covariates or the levels would draw each point from
  another row's law. The seed must fix the draws.
  """
  controls = FitControlsRosenblattBicop(
    backend="context-shift", transform="probit", device="cpu", pit_folds=1
  )
  u = gaussian_copula_sample(40, 2, 0.6, seed=1)
  generator = torch.Generator().manual_seed(2)
  x = torch.rand(40, 1, generator=generator, dtype=torch.float64)
  pair = RosenblattBicop().fit(u, controls, x=x)
  draws = pair.sample(40, x=x, seeds=[9])
  assert torch.equal(draws, pair.sample(40, x=x, seeds=[9]))
  base = torch.rand(
    40, 3, generator=torch.Generator().manual_seed(9), dtype=torch.float64
  )
  first = base[:, 0] < 0.5
  assert 0 < int(first.sum()) < 40
  levels = base[:, 1:]
  forward = torch.stack([levels[:, 0], pair.hinv1(levels, x=x)], dim=1)
  reverse = torch.stack([pair.hinv2(levels, x=x), levels[:, 1]], dim=1)
  torch.testing.assert_close(
    draws, torch.where(first[:, None], forward, reverse)
  )
  with pytest.raises(ValueError, match="one row per observation"):
    pair.sample(39, x=x)


@pytest.mark.usefixtures("register_ar_forecaster")
@pytest.mark.parametrize("d", [2, 3])
def test_draws_at_fitted_rows_each_read_their_own_forecast(d: int) -> None:
  """Inside ``forecast_at``, draw ``i`` must read row ``rows[i]``'s forecast.

  A vine splits its draws by order and a pair by direction, so the rows in
  effect must be split with them; rows left whole would be refused or read
  at another draw's origin. Each draw made alone must be the same draw.
  """
  generator = torch.Generator().manual_seed(6)
  u = torch.rand(40, d, generator=generator, dtype=torch.float64)
  x = torch.rand(40, 1, generator=generator, dtype=torch.float64)
  controls = FitControlsRosenblattVinecop(
    backend="ar-forecaster",
    backend_kwargs={"context_length": 8},
    device="cpu",
  )
  rows = [20, 25, 25, 31, 38, 39] * 3
  n = len(rows)
  seed = torch.Generator().manual_seed(7)
  base = torch.rand(n, d + 1, generator=seed, dtype=torch.float64)
  if d == 2:
    pair = RosenblattBicop().fit(u, controls, x=x)
    with forecast_at(rows):
      draws = pair.sample(n, x=x[rows], seeds=[7])
    for i, row in enumerate(rows):
      level = base[i : i + 1, 1:]
      expected = level.clone()
      with forecast_at([row]):
        if base[i, 0] < 0.5:
          expected[:, 1] = pair.hinv1(level, x=x[[row]])
        else:
          expected[:, 0] = pair.hinv2(level, x=x[[row]])
      torch.testing.assert_close(draws[i : i + 1], expected)
    return
  vine = RosenblattVinecop(None, RVineStructure.from_order([1, 2, 3]))
  vine.fit(u, controls, x=x)
  with forecast_at(rows):
    draws = vine.sample(n, x=x[rows], seeds=[7])
  orders = (base[:, 0] * 4).long()
  assert len(orders.unique()) == 4
  for i, row in enumerate(rows):
    with forecast_at([row]):
      expected = vine.order_inverse_rosenblatt(
        base[i : i + 1, 1:], orders=orders[i : i + 1], x=x[[row]]
      )
    torch.testing.assert_close(draws[i : i + 1], expected)


POINTS = torch.tensor(
  [[0.2, 0.5, 0.7], [0.6, 0.3, 0.9], [0.8, 0.85, 0.4]], dtype=torch.float64
)


def test_the_pair_average_keeps_its_recorded_values(
  vines: list[RosenblattVinecop],
) -> None:
  """``pair_average_logpdf`` must return the numbers finished cells hold.

  Finished experiments scored the product of the pairs' averages, and a cell
  run again must reproduce its stored scores. The expected values are
  recorded ones, so a change to the cascade that moved every method here
  alike would still show.
  """
  expected = torch.tensor(
    [-5.988072969537775, -1.519735777215268, -3.8288133129170845],
    dtype=torch.float64,
  )
  torch.testing.assert_close(
    vines[0].pair_average_logpdf(POINTS), expected, rtol=1e-10, atol=0.0
  )


def test_the_fitted_pair_average_keeps_its_recorded_values(
  vines: list[RosenblattVinecop],
) -> None:
  """``fitted_pair_average_logpdf`` must return the numbers cells hold.

  The forecasting study and the application scored their test periods with
  it; the expected values are recorded ones, as for the density at new
  points.
  """
  expected = torch.tensor(
    [-9.783440854065052, -9.204648212124527, -2.5789124293274757],
    dtype=torch.float64,
  )
  torch.testing.assert_close(
    vines[0].fitted_pair_average_logpdf()[:3], expected, rtol=1e-10, atol=0.0
  )


def test_the_draws_along_one_order_keep_their_recorded_values(
  vines: list[RosenblattVinecop],
) -> None:
  """``sample_along_order`` must repeat its draws for a seed, for good.

  The mass estimates and the timed draws of finished cells came from this
  sampler and their seeds. Another block of base uniforms, or another choice
  of members, would redraw them. The expected values are recorded ones; the
  vine's draws are also the inverse transform of the seed's own uniforms.
  """
  vine = vines[0]
  expected = torch.tensor(
    [
      [0.9934116929669369, 0.7829305586669953, 0.36082761942715424],
      [0.9897484078301698, 0.9168965522468507, 0.8514286979373009],
      [0.9966771799156051, 0.9869588569983216, 0.847415919695345],
    ],
    dtype=torch.float64,
  )
  draws = vine.sample_along_order(3, seeds=[5])
  torch.testing.assert_close(draws, expected, rtol=1e-10, atol=0.0)
  generator = torch.Generator().manual_seed(5)
  w = torch.rand(3, 3, generator=generator, dtype=torch.float64)
  assert torch.equal(draws, vine.inverse_rosenblatt(w))
  expected = torch.tensor(
    [
      [0.23017770554339867, 0.9918586304776044, 0.9730572353146326],
      [0.9841698093549259, 0.8870544784088827, 0.12138246846258027],
      [0.12894906420363683, 0.9955197194723924, 0.9624338013370337],
      [0.044876357169488124, 0.9810982623787146, 0.7433589180033104],
    ],
    dtype=torch.float64,
  )
  torch.testing.assert_close(
    RosenblattMixture(vines).sample_along_order(4, seeds=[5]),
    expected,
    rtol=1e-10,
    atol=0.0,
  )


def test_a_mixture_of_chains_draws_the_same_either_way(
  register_linear_gaussian_backend: None,
) -> None:
  """A chain has one order, so both samplers of its mixture must agree.

  A mixture that spread a chain's draws over other orders, or read the
  covariates of another draw's row in one of the two, would simulate
  another density than the chain's.
  """
  u = gaussian_copula_sample(150, 3, 0.5, seed=8)
  generator = torch.Generator().manual_seed(9)
  x = torch.rand(150, 1, generator=generator, dtype=torch.float64)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  mixture = RosenblattMixture(d=3, decomposition="chain", k=2)
  mixture.fit(u, controls, x=x)
  assert torch.equal(
    mixture.sample(150, x=x, seeds=[3]),
    mixture.sample_along_order(150, x=x, seeds=[3]),
  )


def test_a_truncated_vine_is_read_by_the_kept_methods_only(
  register_skewed_shift_backend: None,
) -> None:
  """A truncated vine must be refused by name, not mixed over some orders.

  Its last trees are open, so its orders are not those of one vine. The
  defaults must point to the methods that do answer, and those must work.
  """
  u = gaussian_copula_sample(40, 4, 0.5, seed=50)
  vine = fit(
    u,
    RVineStructure.from_order([1, 2, 3, 4], trunc_lvl=2),
    backend="skewed-shift",
  )
  with pytest.raises(ValueError, match=r"untruncated.*pair_average_logpdf"):
    vine.logpdf(u)
  with pytest.raises(ValueError, match=r"untruncated.*pair_average_logpdf"):
    vine.pdf(u)
  with pytest.raises(ValueError, match="fitted_pair_average_logpdf"):
    vine.fitted_logpdf()
  with pytest.raises(ValueError, match=r"untruncated.*sample_along_order"):
    vine.sample(5)
  assert vine.pair_average_logpdf(u).isfinite().all()
  assert vine.fitted_pair_average_logpdf().isfinite().all()
  assert vine.sample_along_order(5, seeds=[1]).shape == (5, 4)


@pytest.mark.parametrize("d", [2, 3])
def test_a_projected_pair_is_refused_rather_than_read_unprojected(
  d: int, register_skewed_shift_backend: None
) -> None:
  """A Sinkhorn projection must not be dropped without a word.

  The orders read each pair's two directions, which the projection does not
  rescale, so with it the mixture would not be the density the controls ask
  for: at ``d = 2`` it would differ from the pair's own ``pdf``. The
  products of the pairs' averages keep the projection.
  """
  u = gaussian_copula_sample(40, d, 0.6, seed=1)
  controls = FitControlsRosenblattVinecop(
    backend="skewed-shift",
    transform="probit",
    device="cpu",
    pit_folds=1,
    sinkhorn_iters=5,
  )
  structure = RVineStructure.from_order(list(range(1, d + 1)))
  vine = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)
  with pytest.raises(ValueError, match=r"sinkhorn_iters=None; got \[5\]"):
    vine.logpdf(u)
  with pytest.raises(ValueError, match="sample_along_order"):
    vine.sample(5)
  pair = vine.get_pair_copula(0, 0)
  with pytest.raises(ValueError, match="sinkhorn_iters=None; got 5"):
    pair.sample(5)
  average = vine.pair_average_logpdf(u)
  assert average.isfinite().all()
  if d == 2:
    torch.testing.assert_close(torch.exp(average), pair.pdf(u))
    mean = torch.logaddexp(*(torch.log(p) for p in pair.pdf_by_direction(u)))
    assert (average - (mean - math.log(2.0))).abs().max() > 1e-3


def test_an_unfitted_vine_says_so() -> None:
  """Every density and sampler must name the missing fit.

  With no pair to read, the cascade would otherwise fail on an index that
  says nothing about the cause.
  """
  vine = RosenblattVinecop(None, RVineStructure.from_order([1, 2, 3]))
  for read in (
    lambda: vine.logpdf(POINTS),
    lambda: vine.pair_average_logpdf(POINTS),
    lambda: vine.logpdf_by_direction(POINTS),
    vine.fitted_logpdf,
    vine.fitted_pair_average_logpdf,
    lambda: vine.sample(3),
  ):
    with pytest.raises(RuntimeError, match="must be fitted"):
      read()


def test_one_order_of_a_large_vine_is_found_without_the_others() -> None:
  """An order must be read off its index, not off a list of all of them.

  At ``d = 40`` there are ``2^39`` orders, so a sampler that listed them
  before picking the few it draws along would never return. The first index
  must be the structure's own order and the last a valid one.
  """
  d = 40
  structure = RVineStructure.from_order(list(range(1, d + 1)))
  vine = RosenblattVinecop(None, structure, device="cpu")
  own, last = vine.removal_orders([0, 2 ** (d - 1) - 1])
  assert own == [int(v) for v in vine.order]
  assert last != own
  assert vine.peeling_directions(last).shape == (d * (d - 1) // 2,)
