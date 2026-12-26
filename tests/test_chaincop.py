"""The chain-rule copula: its factors, features, sampler and refusals."""

from __future__ import annotations

import itertools
import math
from typing import cast

import numpy as np
import pytest
import torch

from npcc.core import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  RosenblattChaincop,
  Transform,
  create_backend,
  draw_orders,
)


def _controls(
  feature_transform: Transform = "identity",
) -> FitControlsRosenblattBicop:
  return FitControlsRosenblattBicop(
    backend="linear-gaussian",
    transform="probit",
    feature_transform=feature_transform,
    device="cpu",
  )


def _sample(n: int, d: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
  """Dependent copula data with ``x`` shifting every score, and ``x``."""
  gen = torch.Generator().manual_seed(seed)
  x = torch.rand(n, 1, generator=gen, dtype=torch.float64)
  z = torch.randn(n, d, generator=gen, dtype=torch.float64)
  z = z + 0.8 * z[:, [0]] + (x - 0.5)
  return cast("torch.Tensor", torch.special.ndtr(z / z.std(dim=0))), x


def _first_draw(d: int, seed: int) -> list[int]:
  """The order a seed's generator draws first, as 1-based labels."""
  return [int(v) + 1 for v in np.random.default_rng(seed).permutation(d)]


#: A correlation matrix with three different dependence strengths.
_SIGMA = torch.tensor(
  [[1.0, 0.7, 0.3], [0.7, 1.0, -0.4], [0.3, -0.4, 1.0]], dtype=torch.float64
)


def _gaussian_copula_logpdf(u: torch.Tensor) -> torch.Tensor:
  """The log-density of the Gaussian copula with correlation ``_SIGMA``."""
  z = torch.special.ndtri(u)
  inv = torch.linalg.inv(_SIGMA)
  quad = torch.einsum("ni,ij,nj->n", z, inv - torch.eye(3), z)
  return -0.5 * torch.logdet(_SIGMA) - 0.5 * quad


@pytest.mark.parametrize("order", list(itertools.permutations([1, 2, 3])))
def test_every_order_reproduces_a_gaussian_copula(
  register_linear_gaussian_backend: None, order: tuple[int, int, int]
) -> None:
  """A chain along any order recovers a Gaussian copula's density.

  On normal scores a Gaussian copula's factors are linear-Gaussian
  regressions on the earlier scores, which the linear-Gaussian backend fits
  and the quantile read-out reproduces up to its table's resolution. So
  every order's density must match the true one up to that error, which is
  some 0.03 in the median and 0.11 at the 95th percentile, with single
  points between table levels further off; a factor conditioning on the
  wrong columns, a missing Jacobian, or a first variable not left uniform
  each move the median past 1 and decorrelate the two.
  """
  gen = torch.Generator().manual_seed(8)
  chol = torch.linalg.cholesky(_SIGMA)
  z = torch.randn(4000, 3, generator=gen, dtype=torch.float64) @ chol.T
  u = torch.special.ndtr(z)
  test_z = torch.randn(300, 3, generator=gen, dtype=torch.float64) @ chol.T
  test = torch.special.ndtr(test_z[(test_z.abs() < 2.5).all(dim=1)])

  chain = RosenblattChaincop(order).fit(u, _controls("probit"))
  with torch.inference_mode():
    got = chain.logpdf(test)
  expected = _gaussian_copula_logpdf(test)
  error = (got - expected).abs()
  assert float(error.median()) < 0.05
  assert float(error.quantile(0.95)) < 0.15
  assert abs(float(got.mean() - expected.mean())) < 0.02
  assert float(torch.corrcoef(torch.stack([got, expected]))[0, 1]) > 0.99


@pytest.mark.parametrize("feature_transform", ["identity", "probit"])
@pytest.mark.parametrize(("order", "direction"), [((1, 2), 0), ((2, 1), 1)])
def test_an_order_of_two_is_a_rosenblatt_direction(
  register_linear_gaussian_backend: None,
  order: tuple[int, int],
  direction: int,
  feature_transform: Transform,
) -> None:
  """At d = 2 the chain along an order is the pair copula's direction.

  A factor is meant to be the estimator a Rosenblatt direction is, with more
  features. A different clamp, feature transform, response or Jacobian would
  make the chain compare against something other than the vine's own
  building block. The test points include two inside ``eps`` of the
  boundary, where only the clamp decides the answer.

  To float tolerance rather than bit for bit: the linear-Gaussian backend's
  least-squares fit rounds with the alignment of its buffers.
  """
  u, x = _sample(200, 2)
  test, x_test = _sample(50, 2, seed=1)
  test[0] = torch.tensor([1e-9, 0.5], dtype=torch.float64)
  test[1] = torch.tensor([0.3, 1.0 - 1e-9], dtype=torch.float64)
  controls = _controls(feature_transform)
  pair = RosenblattBicop(controls).fit(u, x=x)
  chain = RosenblattChaincop(order).fit(u, controls, x=x)
  expected = pair.pdf_by_direction(test, x=x_test)[direction]
  with torch.inference_mode():
    got = chain.pdf(test, x=x_test)
  torch.testing.assert_close(got, expected, rtol=1e-10, atol=0)


def test_the_inverse_rosenblatt_inverts_the_rosenblatt(
  register_linear_gaussian_backend: None,
) -> None:
  """A draw's levels must be what the order's factors give back at the draw.

  The sampler reads each score from its factor's quantile table given the
  scores drawn before it. Conditioning on other columns, or in another
  order, than the density's factors do would draw from another distribution
  than the one scored; the round trip through ``rosenblatt`` would then not
  return the levels. The order (3, 1, 2) puts the variables out of place,
  and each level stays in its own variable's column.
  """
  u, x = _sample(200, 3)
  chain = RosenblattChaincop([3, 1, 2]).fit(u, _controls(), x=x)
  gen = torch.Generator().manual_seed(5)
  w = 0.01 + 0.98 * torch.rand(300, 3, generator=gen, dtype=torch.float64)
  x_new = torch.rand(300, 1, generator=gen, dtype=torch.float64)
  with torch.inference_mode():
    drawn = chain.inverse_rosenblatt(w, x=x_new)
    back = chain.rosenblatt(drawn, x=x_new)
  torch.testing.assert_close(drawn[:, 2], w[:, 2], rtol=0, atol=0)
  torch.testing.assert_close(back, w, rtol=0, atol=1e-9)


def test_the_draws_follow_the_density(
  register_linear_gaussian_backend: None,
) -> None:
  """The sampler and the density must describe one distribution.

  Here the probability of each cell of a 4 x 4 grid, from 40,000 seeded
  draws at one ``x``, must match the density's integral over the cell (a
  400-point midpoint rule per axis) to within 4 standard errors; the data's
  first score is far from uniform, which is where a mismatch would show.
  """
  gen = torch.Generator().manual_seed(6)
  z = torch.randn(400, 2, generator=gen, dtype=torch.float64)
  x = torch.rand(400, 1, generator=gen, dtype=torch.float64)
  first = 0.5 * z[:, 0] + 0.6 * (x[:, 0] - 0.5)
  second = 0.7 * first + 0.7 * z[:, 1] - 0.3 * x[:, 0]
  u = torch.special.ndtr(torch.stack([first, second], dim=1))
  chain = RosenblattChaincop([2, 1]).fit(u, _controls(), x=x)
  at = torch.full((40_000, 1), 0.3, dtype=torch.float64)
  with torch.inference_mode():
    draws = chain.sample(40_000, x=at, seeds=[11])
    m = 400
    mid = (torch.arange(m, dtype=torch.float64) + 0.5) / m
    grid = torch.cartesian_prod(mid, mid)
    density = chain.pdf(
      grid, x=torch.full((m * m, 1), 0.3, dtype=torch.float64)
    )
  cells = (grid * 4).floor().long().clamp(max=3)
  draw_cells = (draws * 4).floor().long().clamp(max=3)
  for i in range(4):
    for j in range(4):
      inside = (cells[:, 0] == i) & (cells[:, 1] == j)
      expected = float(density[inside].sum()) / (m * m)
      got = float(
        ((draw_cells[:, 0] == i) & (draw_cells[:, 1] == j)).double().mean()
      )
      se = math.sqrt(max(expected * (1 - expected), 1e-6) / 40_000)
      assert got == pytest.approx(expected, abs=4 * se + 2e-3), (i, j)


def test_a_draw_is_seeded_and_refuses_an_unfitted_chain(
  register_linear_gaussian_backend: None,
) -> None:
  """A rerun must redraw the same points; an unfitted chain must say so."""
  u, x = _sample(150, 3)
  with pytest.raises(RuntimeError, match="fitted"):
    RosenblattChaincop([1, 2, 3]).sample(5, x=x[:5], seeds=[1])
  chain = RosenblattChaincop([2, 3, 1]).fit(u, _controls(), x=x)
  with torch.inference_mode():
    a = chain.sample(50, x=x[:50], seeds=[7])
    b = chain.sample(50, x=x[:50], seeds=[7])
  torch.testing.assert_close(a, b, rtol=0, atol=0)
  assert ((a > 0) & (a < 1)).all()


def test_each_factor_conditions_on_the_earlier_scores_and_x(
  register_linear_gaussian_backend: None,
) -> None:
  """Factor k is the response u_pi(k) given (u_pi(1), ..., u_pi(k-1), x).

  Built by hand from the registry for the order (3, 1, 2): a factor read off
  the wrong columns, or in another column order, would condition on other
  information than the chain rule asks for, and the density it multiplies
  into would not be ``c``'s.
  """
  u, x = _sample(150, 3)
  test, x_test = _sample(40, 3, seed=2)
  chain = RosenblattChaincop([3, 1, 2]).fit(u, _controls(), x=x)
  expected = []
  for response, given in ((0, [2]), (1, [2, 0])):
    factor = create_backend(
      "linear-gaussian",
      transform="probit",
      quantile_table_config=QuantileTableConfig(),
      eps=1e-6,
      device="cpu",
      batch_size=None,
      backend_kwargs={},
    )
    factor.fit(u[:, response], x=torch.cat([u[:, given], x], dim=1))
    expected.append(
      factor.pdf(test[:, response], x=torch.cat([test[:, given], x_test], 1))
    )
  factors = chain.factor_pdfs(test, x=x_test)
  assert factors.shape == (2, 40)
  torch.testing.assert_close(factors, torch.stack(expected), rtol=1e-10, atol=0)
  torch.testing.assert_close(
    chain.logpdf(test, x=x_test), factors.log().sum(dim=0), rtol=0, atol=0
  )
  torch.testing.assert_close(
    chain.loglik(test, x=x_test), factors.log().sum(), rtol=1e-12, atol=0
  )


def test_the_first_variable_is_left_uniform(
  register_linear_gaussian_backend: None,
) -> None:
  """There is no factor for pi(1), so its margin stays uniform.

  On the copula scale U_pi(1) is uniform and its density 1. A chain that
  fitted one to the data -- here a first column far from uniform -- would
  carry that misfit into every point. Integrating the density over
  u_pi(2), on the probit scale, must give 1 at every u_pi(1).
  """
  gen = torch.Generator().manual_seed(4)
  z = torch.randn(300, 2, generator=gen, dtype=torch.float64)
  first = 0.4 * z[:, 0] - 0.8
  u = torch.special.ndtr(torch.stack([first, 0.6 * first + 0.8 * z[:, 1]], 1))
  chain = RosenblattChaincop([1, 2]).fit(u, _controls())
  assert len(chain.factors_) == 1
  t = torch.linspace(-4.5, 4.5, 4001, dtype=torch.float64)
  phi = torch.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
  for a in (0.05, 0.3, 0.8):
    grid = torch.stack([torch.full_like(t, a), torch.special.ndtr(t)], dim=1)
    total = torch.trapezoid(chain.pdf(grid) * phi, t)
    assert float(total) == pytest.approx(1.0, abs=1e-4)


def test_the_unconditional_cdf_is_a_monte_carlo_estimate(
  register_linear_gaussian_backend: None,
) -> None:
  """``cdf`` estimates C(u) from draws, and refuses a conditional query.

  A distribution's ``cdf`` reaches the copula's; at the corners of the unit
  cube it must be 0 and 1, and in between it must not decrease. With ``x``
  a single Monte-Carlo sample cannot serve rows that condition differently,
  so the call must refuse rather than ignore ``x``.
  """
  u, _ = _sample(200, 3)
  chain = RosenblattChaincop([1, 2, 3]).fit(u, _controls())
  points = torch.tensor(
    [[1e-6] * 3, [0.3] * 3, [0.6] * 3, [1 - 1e-6] * 3], dtype=torch.float64
  )
  with torch.inference_mode():
    values = chain.cdf(points, N=2000, seeds=[1])
  assert float(values[0]) == 0.0
  assert float(values[-1]) == 1.0
  assert bool((values.diff() >= 0).all())
  with pytest.raises(NotImplementedError, match="x=None"):
    chain.cdf(points, x=torch.zeros(4, 1, dtype=torch.float64))


def test_draw_orders_are_distinct_uniform_permutations_of_their_seeds() -> None:
  """An order is a function of its seed and the orders before it.

  A rerun would otherwise mix other orders than it scored; an order missing
  a variable would leave a margin of the copula unmodeled; and a repeated
  order would weigh twice in an equal-weight mixture, so a repeat is drawn
  again from its own seed's generator, and no more than ``d!`` are drawn.
  """
  seeds = [11, 12, 11]
  orders = draw_orders(5, seeds)
  assert orders[:2] == [_first_draw(5, 11), _first_draw(5, 12)]
  assert all(sorted(o) == [1, 2, 3, 4, 5] for o in orders)
  rng = np.random.default_rng(11)
  rng.permutation(5)
  assert orders[2] == [int(v) + 1 for v in rng.permutation(5)]
  assert draw_orders(4, [1, 2, 3]) == [_first_draw(4, s) for s in (1, 2, 3)]
  assert len(draw_orders(2, [1, 2, 3, 4])) == 2
  assert {o[0] for s in range(60) for o in draw_orders(3, [s])} == {1, 2, 3}
  with pytest.raises(ValueError, match="at least 2"):
    draw_orders(1, [1])


@pytest.mark.parametrize("order", [[1], [1, 1], [0, 1], [1, 3]])
def test_an_order_must_be_a_permutation(order: list[int]) -> None:
  """A repeated or missing label would drop or double a factor silently."""
  with pytest.raises(ValueError, match="order must be a permutation"):
    RosenblattChaincop(order)


def test_a_projection_and_weights_are_refused_rather_than_dropped(
  register_hermetic_backends: None,
) -> None:
  """A chain factor has no second direction to balance, and takes no weights.

  Accepting ``sinkhorn_iters`` and ignoring it would report a projected
  configuration for an unprojected fit; accepting weights would return the
  unweighted fit under a weighted-looking call.
  """
  u, _ = _sample(40, 2)
  controls = FitControlsRosenblattBicop(
    backend="normal-quantile", sinkhorn_iters=5, device="cpu"
  )
  with pytest.raises(ValueError, match="sinkhorn_iters=None"):
    RosenblattChaincop([1, 2]).fit(u, controls)

  class WeightedControls:
    weights = torch.ones(40, dtype=torch.float64)

    def to_dict(self) -> dict[str, object]:
      return {"backend": "normal-quantile", "device": "cpu"}

  with pytest.raises(TypeError, match="honors no observation weights"):
    RosenblattChaincop([1, 2]).fit(u, WeightedControls())


def test_a_fit_checks_its_data_and_the_argument_order(
  register_linear_gaussian_backend: None,
) -> None:
  """A column per variable, scores strictly inside (0, 1), controls second.

  A column too few would read one variable as another; an exact 0 or 1 is a
  defect upstream that a clamp would hide, as a pair copula refuses it; and
  covariates passed positionally would bind to ``controls``.
  """
  u, x = _sample(60, 3)
  chain = RosenblattChaincop([1, 2, 3])
  with pytest.raises(RuntimeError, match="must be fitted"):
    chain.pdf(u)
  with pytest.raises(ValueError, match=r"u must have shape \(n, 3\)"):
    chain.fit(u[:, :2], _controls(), x=x)
  bad = u.clone()
  bad[0, 1] = 1.0
  with pytest.raises(ValueError, match="strictly inside"):
    chain.fit(bad, _controls(), x=x)
  with pytest.raises(TypeError, match="covariates are passed as `x=`"):
    # A covariate matrix in the `controls` slot, on purpose.
    chain.fit(u, x)  # ty: ignore[invalid-argument-type]
