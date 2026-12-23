"""The simulation truths: exact margins, densities, samplers and seeding."""

from __future__ import annotations

import itertools
import math
from collections import Counter

import mpmath
import numpy as np
import pytest
import pyvinecopulib as pv
import torch
from scipy import stats

from npcc.experiments.dgps import (
  FixedCovariateDGP,
  GaussianMixtureDGP,
  VineDGP,
  _pairs,
  _rvine,
  draw_dgp,
  draw_test_points,
)
from npcc.experiments.dgps.margins import (
  LocationScaleMargins,
  sn_logcdf,
  sn_logsf,
  sn_ppf,
)


def _gen(seed: int = 0) -> torch.Generator:
  return torch.Generator().manual_seed(seed)


def _vine(kind: str, d: int, seed: int) -> VineDGP:
  dgp = draw_dgp(kind, d, seed=seed)
  assert isinstance(dgp, VineDGP)
  return dgp


def _fixed_vinecop(dgp: VineDGP, x1: float) -> pv.Vinecop:
  """The vine truth at one ``x1`` as a parametric pyvinecopulib vine."""
  x = np.full((1, dgp.p), x1)
  fn = dgp._parameter_fn(x)
  pcs = [
    [
      pv.Bicop(cop.family, cop.rotation, fn(t, e, np.full((1, t), 0.5)))
      for e, cop in enumerate(row)
    ]
    for t, row in enumerate(dgp._pairs)
  ]
  return pv.Vinecop.from_structure(structure=dgp.structure, pair_copulas=pcs)


# ---------------------------------------------------------------------------
# Margins
# ---------------------------------------------------------------------------


def _sn_cdf_reference(z: float) -> float:
  """The unit skew-normal cdf with shape 4, by 40-digit quadrature."""
  with mpmath.workdps(40):

    def f(t: mpmath.mpf) -> mpmath.mpf:
      return 2 * mpmath.npdf(t) * mpmath.ncdf(4 * t)

    return float(mpmath.quad(f, [-mpmath.inf, z - 1, z]))


@pytest.mark.parametrize("z", [-6.0, -3.0, -1.5, -1.0, -0.3, 0.0, 0.8, 2.5])
def test_skew_normal_cdf_is_accurate_in_both_tails(z: float) -> None:
  """Owen's T formula loses every digit in the light left tail.

  ``Phi(z) - 2 T(z, 4)`` is a difference of two numbers near ``Phi(z)`` whose
  result is many orders smaller there; a PIT computed that way would carry
  no correct digit and feed a wrong copula density at the lower corner.
  """
  ref = _sn_cdf_reference(z)
  assert math.exp(float(sn_logcdf(np.array([z]))[0])) == pytest.approx(
    ref, rel=1e-10
  )
  assert -math.expm1(float(sn_logsf(np.array([z]))[0])) == pytest.approx(
    ref, rel=1e-10, abs=1e-15
  )


def test_skew_normal_quantile_inverts_the_cdf() -> None:
  """A quantile off by a tail-dependent amount would bias every sampled y."""
  u = np.array([1e-300, 1e-40, 1e-12, 1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-12])
  z = sn_ppf(u)
  lower = u < 0.5
  logp = np.where(lower, sn_logcdf(z), sn_logsf(z))
  target = np.where(lower, np.log(u), np.log1p(-u))
  np.testing.assert_allclose(logp, target, rtol=1e-10, atol=1e-12)


def test_margins_match_scipy_and_have_unit_variance_errors() -> None:
  """Margins off from their stated law would make the exact density wrong.

  The Student t and skew-normal errors are standardized, so each margin's
  variance is ``sigma_j(x)^2``; the cdf, density and quantile agree with
  scipy's distributions at the same location and scale.
  """
  margins = LocationScaleMargins(
    location_slopes=(1.5, -0.5, 2.0),
    log_scale_slopes=(0.3, -0.8, 0.6),
    noises=("normal", "student5", "skewnormal4"),
  )
  x = np.array([[0.2, 0.9, 0.1]])
  mu = (0.2 - 0.5) * np.array([1.5, -0.5, 2.0])
  sigma = np.exp((0.9 - 0.5) * np.array([0.3, -0.8, 0.6]))
  alpha = 4.0
  delta = alpha / math.sqrt(1 + alpha**2)
  sn_mean = delta * math.sqrt(2 / math.pi)
  sn_sd = math.sqrt(1 - 2 * delta**2 / math.pi)
  laws = [
    stats.norm(mu[0], sigma[0]),
    stats.t(5, mu[1], sigma[1] * math.sqrt(3 / 5)),
    stats.skewnorm(alpha, mu[2] - sigma[2] * sn_mean / sn_sd, sigma[2] / sn_sd),
  ]
  for j, law in enumerate(laws):
    assert law.var() == pytest.approx(sigma[j] ** 2, rel=1e-12)
    assert law.mean() == pytest.approx(mu[j], abs=1e-12)
  y = np.array([[law.ppf(0.37) for law in laws]])
  np.testing.assert_allclose(margins.cdf(y, x)[0], 0.37, rtol=1e-10)
  np.testing.assert_allclose(
    margins.logpdf(y, x)[0],
    [law.logpdf(y[0, j]) for j, law in enumerate(laws)],
    rtol=1e-10,
  )
  np.testing.assert_allclose(
    margins.ppf(np.full((1, 3), 0.37), x), y, rtol=1e-10
  )


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_true_pits_are_uniform_on_simulated_data(kind: str) -> None:
  """The sampler and the margin cdf must describe the same law.

  A mismatch (a quantile from one parametrization, a cdf from another) shows
  as non-uniform PITs, which no density test at fixed points would see.
  """
  dgp = draw_dgp(kind, 4, seed=5)
  g = _gen(1)
  x = dgp.sample_x(3000, g)
  u = dgp.margin_cdf(dgp.sample(x, g), x).numpy()
  for j in range(dgp.d):
    assert stats.kstest(u[:, j], "uniform").pvalue > 1e-3


# ---------------------------------------------------------------------------
# Pair families and the R-vine engine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", _pairs.FAMILIES)
def test_tau_maps_reproduce_kendalls_tau(family: str) -> None:
  """A wrong tau-to-parameter map moves every edge off its stated regime."""
  tau = np.array([1e-3, 0.05, 0.3, 0.7])
  theta = _pairs.tau_to_parameter(family, tau)
  cop = pv.Bicop(_pairs._PV_FAMILY[family])
  back = [float(cop.parameters_to_tau(np.array([[t]]))) for t in theta]
  np.testing.assert_allclose(back, tau, rtol=1e-6)


def test_tau_maps_refuse_a_tau_out_of_range() -> None:
  """An out-of-range tau would extrapolate the tabulated inverse silently."""
  with pytest.raises(ValueError, match="tau must lie in"):
    _pairs.tau_to_parameter("joe", np.array([0.95]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vine_engine_matches_pyvinecopulib_at_fixed_x(seed: int) -> None:
  """The hand-written R-vine recursion must be pyvinecopulib's at fixed x.

  At one covariate value DGP A is an ordinary parametric vine, so its
  density, Rosenblatt transform and inverse must reproduce ``Vinecop``'s; an
  indexing slip in the matrix walk would not.
  """
  dgp = _vine("A", 5, seed)
  vc = _fixed_vinecop(dgp, 0.3)
  u = vc.sample(300, seeds=[seed + 1])
  x = torch.full((300, dgp.p), 0.3, dtype=torch.float64)
  ut = torch.from_numpy(u)
  np.testing.assert_allclose(
    dgp.copula_logpdf(ut, x).numpy(), np.log(vc.pdf(u)), rtol=1e-9, atol=1e-9
  )
  np.testing.assert_allclose(
    dgp.rosenblatt(ut, x).numpy(), vc.rosenblatt(u), atol=1e-9
  )
  w = np.random.default_rng(seed).uniform(0.01, 0.99, size=(300, dgp.d))
  inv = _rvine.inverse_rosenblatt(
    dgp.structure, dgp._pairs, dgp._parameter_fn(x.numpy()), w
  )
  np.testing.assert_allclose(inv, vc.inverse_rosenblatt(w), atol=1e-8)


@pytest.mark.parametrize("kind", ["A", "B"])
def test_rosenblatt_inverts_the_sampler(kind: str) -> None:
  """Forward and inverse transforms must be one map, row by row.

  For B this is the non-simplified case pyvinecopulib cannot check: a pair
  reading the wrong conditioning values in one direction only would break
  the round trip.
  """
  dgp = _vine(kind, 6, 3)
  g = _gen(2)
  x = dgp.sample_x(400, g)
  w = np.random.default_rng(0).uniform(0.001, 0.999, size=(400, dgp.d))
  u = _rvine.inverse_rosenblatt(
    dgp.structure, dgp._pairs, dgp._parameter_fn(x.numpy()), w
  )
  back = dgp.rosenblatt(torch.from_numpy(u), x).numpy()
  np.testing.assert_allclose(back, w, atol=1e-7)


@pytest.mark.parametrize("kind", ["A", "B"])
def test_rosenblatt_of_simulated_data_is_uniform(kind: str) -> None:
  """The sampler must draw from the density's own conditional laws.

  Rosenblatt-transformed draws are independent uniforms exactly when sampler
  and density agree; each coordinate is checked by Kolmogorov-Smirnov and
  each pair for zero rank correlation.
  """
  dgp = _vine(kind, 5, 11)
  g = _gen(3)
  x = dgp.sample_x(3000, g)
  u = dgp.copula_sample(x, g)
  r = dgp.rosenblatt(u, x).numpy()
  for j in range(dgp.d):
    assert stats.kstest(r[:, j], "uniform").pvalue > 1e-3
  rho = stats.spearmanr(r).statistic
  off = rho[~np.eye(dgp.d, dtype=bool)]
  assert np.abs(off).max() < 0.08


def test_b_reduces_to_a_when_the_conditioning_effect_is_zero() -> None:
  """B with gamma = 0 must be A exactly: same draws, density and sample."""
  a = _vine("A", 6, 21)
  b = draw_dgp("B", 6, seed=21, conditioning_effect=0.0)
  assert isinstance(b, VineDGP)
  assert a.edges == b.edges
  np.testing.assert_array_equal(a.structure.matrix, b.structure.matrix)
  x = a.sample_x(200, _gen(4))
  ya, yb = a.sample(x, _gen(5)), b.sample(x, _gen(5))
  torch.testing.assert_close(ya, yb, rtol=0.0, atol=0.0)
  torch.testing.assert_close(
    a.logpdf(ya, x), b.logpdf(ya, x), rtol=0.0, atol=0.0
  )


def test_b_pairs_depend_on_their_conditioning_values() -> None:
  """A B that ignored u_D would be A under another name.

  Per row, B's density differs from A's on the same draws, and the tau of a
  tree-2 edge moves with its conditioning value as the stated formula says.
  """
  a = _vine("A", 5, 8)
  b = _vine("B", 5, 8)
  x1 = np.array([0.4, 0.4])
  cond = np.array([[0.1], [0.9]])
  tau_a = a.edge_tau(1, 0, x1, cond)
  tau_b = b.edge_tau(1, 0, x1, cond)
  np.testing.assert_allclose(tau_b, tau_a * (1 + 0.4 * (2 * cond[:, 0] - 1)))
  x = a.sample_x(300, _gen(6))
  y = a.sample(x, _gen(7))
  assert float((a.logpdf(y, x) - b.logpdf(y, x)).abs().max()) > 1e-3


def test_vine_tau_bands_decay_with_the_tree() -> None:
  """Deep trees as strong as tree 1 would make the truth far from simplified."""
  dgp = _vine("B", 8, 2)
  x1 = np.linspace(0, 1, 101)
  for tree in range(dgp.d - 1):
    hi = max(0.7 ** (tree + 1), 0.05)
    for edge in range(dgp.d - tree - 1):
      cond = np.full((101, tree), 0.999)
      tau = np.abs(dgp.edge_tau(tree, edge, x1, cond))
      factor = 1.4 if tree >= 1 else 1.0
      assert tau.max() <= factor * hi + 1e-12
      assert tau.min() > 0.0


def _vine_key(structure: pv.RVineStructure) -> frozenset[tuple[object, ...]]:
  """The vine's edge sets, which identify it whatever its matrix."""
  d = int(structure.dim)
  order = structure.order
  edges = set()
  for tree in range(d - 1):
    for edge in range(d - tree - 1):
      a = int(order[edge])
      b = int(structure.struct_array(tree, edge, False))
      cond = frozenset(
        int(structure.struct_array(s, edge, False)) for s in range(tree)
      )
      edges.add((tree, frozenset({a, b}), cond))
  return frozenset(edges)


@pytest.mark.parametrize(("d", "count"), [(4, 24), (5, 480)])
def test_structure_sampler_is_uniform_over_regular_vines(
  d: int, count: int
) -> None:
  """The paper states the structure is uniform over R-vines; this checks it.

  There are ``d!/2 * 2^((d-2)(d-3)/2)`` regular vines on ``d`` labeled
  variables (24 at d = 4, 480 at d = 5). Every one must appear, and the
  counts must pass a chi-square test of equal frequencies.
  """
  draws = 40 * count
  counts = Counter(
    _vine_key(pv.RVineStructure.sample(d, seeds=[s]))
    for s in range(1, draws + 1)
  )
  assert len(counts) == count
  assert math.factorial(d) // 2 * 2 ** ((d - 2) * (d - 3) // 2) == count
  assert stats.chisquare(list(counts.values())).pvalue > 1e-3


# ---------------------------------------------------------------------------
# DGP C
# ---------------------------------------------------------------------------


def test_mixture_density_is_the_weighted_sum() -> None:
  """C's density must be x1 c_F + (1 - x1) c_B, with the right weight side."""
  dgp = draw_dgp("C", 4, seed=3)
  assert isinstance(dgp, GaussianMixtureDGP)
  u = np.random.default_rng(1).uniform(0.02, 0.98, size=(50, 4))
  x = np.random.default_rng(2).uniform(size=(50, 3))
  z = stats.norm.ppf(u)

  def c(corr: np.ndarray) -> np.ndarray:
    mvn = stats.multivariate_normal(np.zeros(4), corr)
    return np.exp(mvn.logpdf(z) - stats.norm.logpdf(z).sum(axis=1))

  expected = x[:, 0] * c(dgp.corr_factor) + (1 - x[:, 0]) * c(dgp.corr_block)
  got = dgp.copula_logpdf(torch.from_numpy(u), torch.from_numpy(x)).exp()
  np.testing.assert_allclose(got.numpy(), expected, rtol=1e-10)


def test_mixture_components_are_valid_and_as_described() -> None:
  """An indefinite or mislabeled component would not be the stated truth."""
  dgp = draw_dgp("C", 20, seed=4)
  assert isinstance(dgp, GaussianMixtureDGP)
  for corr in (dgp.corr_factor, dgp.corr_block):
    np.testing.assert_allclose(np.diag(corr), 1.0)
    assert np.linalg.eigvalsh(corr).min() > 0.0
  off = ~np.eye(20, dtype=bool)
  assert dgp.corr_factor[off].min() >= 0.49 - 1e-12
  block = dgp.corr_block[off]
  assert np.abs(block).max() <= 0.49 + 1e-12
  assert (block < 0).any() and (block > 0).any() and (block == 0).any()


def test_mixture_sampler_follows_the_weight() -> None:
  """A sampler with the weights swapped would still have uniform margins.

  At x1 near 1 the draws must carry the factor component's strong positive
  correlation, at x1 near 0 the block component's.
  """
  dgp = draw_dgp("C", 5, seed=6)
  assert isinstance(dgp, GaussianMixtureDGP)
  for x1, corr in ((0.999, dgp.corr_factor), (0.001, dgp.corr_block)):
    x = torch.tensor([[x1, 0.5, 0.5]], dtype=torch.float64).repeat(4000, 1)
    z = stats.norm.ppf(dgp.copula_sample(x, _gen(8)).numpy())
    np.testing.assert_allclose(np.corrcoef(z.T), corr, atol=0.06)


# ---------------------------------------------------------------------------
# All kinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_copula_density_integrates_to_one(kind: str) -> None:
  """An unnormalized truth makes every KL estimate biased by its log mass.

  At d = 2 the copula density is integrated on a midpoint grid in the
  normal-score domain, where every family's mass is well resolved, at three
  covariate values.
  """
  dgp = draw_dgp(kind, 2, seed=12)
  z = np.linspace(-7, 7, 701)
  dz = z[1] - z[0]
  zz = np.stack(np.meshgrid(z, z, indexing="ij"), -1).reshape(-1, 2)
  u = torch.from_numpy(stats.norm.cdf(zz))
  jac = stats.norm.logpdf(zz).sum(axis=1)
  for x1 in (0.1, 0.5, 0.9):
    x = torch.tensor([[x1, 0.5, 0.5]], dtype=torch.float64).repeat(len(zz), 1)
    mass = np.exp(dgp.copula_logpdf(u, x).numpy() + jac).sum() * dz * dz
    assert mass == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_copula_density_integrates_to_one_at_d3(kind: str) -> None:
  """A density wrong in its trees >= 2 only would still integrate at d = 2.

  At d = 3 the second tree, where B's pairs read their conditioning value,
  is integrated too, on a coarser normal-score grid.
  """
  dgp = draw_dgp(kind, 3, seed=13)
  z = np.linspace(-6, 6, 121)
  dz = z[1] - z[0]
  zz = np.stack(np.meshgrid(z, z, z, indexing="ij"), -1).reshape(-1, 3)
  u = torch.from_numpy(stats.norm.cdf(zz))
  jac = stats.norm.logpdf(zz).sum(axis=1)
  x = torch.tensor([[0.35, 0.5, 0.5]], dtype=torch.float64).repeat(len(zz), 1)
  mass = np.exp(dgp.copula_logpdf(u, x).numpy() + jac).sum() * dz**3
  assert mass == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_logpdf_is_copula_plus_margins(kind: str) -> None:
  """Sklar's decomposition is what the copula-only KL relies on."""
  dgp = draw_dgp(kind, 4, seed=14)
  g = _gen(10)
  x, y = draw_test_points(dgp, n_x=3, m=50, generator=g)
  u = dgp.margin_cdf(y, x)
  joint = dgp.logpdf(y, x)
  assert isinstance(dgp, (VineDGP, GaussianMixtureDGP))
  marg = torch.from_numpy(dgp.margins.logpdf(y.numpy(), x.numpy()).sum(axis=1))
  torch.testing.assert_close(joint, dgp.copula_logpdf(u, x) + marg)


def test_seeds_reproduce_exactly_and_differ_across_truths() -> None:
  """Paired comparisons need one truth per (experiment, DGP, d, rep).

  The same seed must give the same truth and the same draws; a different
  seed must give a different one.
  """
  from npcc.experiments._study import derive_seed

  seeds = {
    (dgp, d, rep): derive_seed("S1", dgp, d, rep)
    for dgp, d, rep in itertools.product("ABC", (5, 10), (0, 1))
  }
  assert len(set(seeds.values())) == len(seeds)
  for kind in "ABC":
    s = seeds[(kind, 5, 0)]
    one, two = draw_dgp(kind, 5, seed=s), draw_dgp(kind, 5, seed=s)
    other = draw_dgp(kind, 5, seed=seeds[(kind, 5, 1)])
    x = one.sample_x(30, _gen(11))
    torch.testing.assert_close(
      one.sample(x, _gen(12)), two.sample(x, _gen(12)), rtol=0.0, atol=0.0
    )
    y = one.sample(x, _gen(12))
    assert not torch.equal(one.logpdf(y, x), other.logpdf(y, x))


def test_fixed_covariate_truth_is_the_conditional_one_at_x0() -> None:
  """The unconditional truth of S2 must be the conditional one at x0."""
  base = draw_dgp("B", 4, seed=15)
  fixed = draw_dgp("B", 4, seed=15, fixed_x={"x1": 0.3})
  assert isinstance(fixed, FixedCovariateDGP)
  assert fixed.p == 0
  assert fixed.x0 == (0.3, 0.5, 0.5)
  empty = fixed.sample_x(100, _gen(13))
  assert empty.shape == (100, 0)
  y = fixed.sample(empty, _gen(14))
  x = torch.tensor([[0.3, 0.5, 0.5]], dtype=torch.float64).repeat(100, 1)
  torch.testing.assert_close(y, base.sample(x, _gen(14)))
  torch.testing.assert_close(fixed.logpdf(y, empty), base.logpdf(y, x))
  with pytest.raises(ValueError, match="fixed_x keys"):
    draw_dgp("A", 4, seed=1, fixed_x={"x9": 0.5})


def test_draw_dgp_refuses_what_it_cannot_honor() -> None:
  """A silently ignored setting would run a different study than configured."""
  with pytest.raises(ValueError, match="kind must be one of"):
    draw_dgp("D", 4, seed=1)
  with pytest.raises(ValueError, match="takes no conditioning_effect"):
    draw_dgp("A", 4, seed=1, conditioning_effect=0.2)
  with pytest.raises(TypeError):
    draw_dgp("C", 4, seed=1, not_a_setting=1.0)
  dgp = draw_dgp("A", 4, seed=1)
  with pytest.raises(ValueError, match=r"x must have shape \(n, 3\)"):
    dgp.logpdf(torch.zeros(2, 4, dtype=torch.float64), torch.zeros(2, 2))
