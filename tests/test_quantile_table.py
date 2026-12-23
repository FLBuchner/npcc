"""Tests for the distribution a quantile table is read as."""

from __future__ import annotations

import math

import pytest
import torch

from npcc.core import QuantileTableConfig
from npcc.core._quantile_table import (
  QuantileTable,
  cached_native_smoother,
  smoother,
)
from npcc.core._transform import normal_cdf, resolve_transform
from tests.conftest import TAIL_MASS, NormalQuantileBackend

LIMIT = QuantileTableConfig().normal_limit
SCORES = QuantileTableConfig().normal_scores()


def noisy_table(
  transform: str, *, seed: int = 0, rows: int = 3
) -> torch.Tensor:
  """A plausible fitted table: a skewed location-scale row plus level noise."""
  generator = torch.Generator().manual_seed(seed)
  # Probit with a scale below one keeps the response density bounded at the
  # ends, so a uniform grid can integrate it.
  rows_by_transform = {
    "identity": 1.0 + 2.0 * SCORES + 0.2 * SCORES.square(),
    "logit": 0.3 + 1.4 * SCORES,
    "probit": 0.2 + 0.8 * SCORES,
  }
  row = rows_by_transform[transform]
  noise = 0.1 * torch.randn(
    (rows, SCORES.shape[0]), generator=generator, dtype=torch.float64
  )
  return row + noise


def make_table(
  quantiles: torch.Tensor,
  transform: str,
  *,
  smoothing: float = 1.0,
  min_slope: float = 0.2,
) -> QuantileTable:
  return QuantileTable(
    quantiles,
    limit=LIMIT,
    transform=resolve_transform(transform),
    eps=1e-12,
    smoothing=smoothing,
    min_slope=min_slope,
  )


def response_grid(transform: str, rows: int) -> torch.Tensor:
  """A fine grid over the support, wide enough to hold all but ~1e-9 of it."""
  if transform == "identity":
    y = torch.linspace(-60.0, 80.0, 400_001, dtype=torch.float64)
  else:
    y = torch.linspace(1e-12, 1.0 - 1e-12, 400_001, dtype=torch.float64)
  return y.unsqueeze(0).expand(rows, -1).contiguous()


@pytest.mark.parametrize("transform", ["logit", "probit", "identity"])
def test_tails_hold_exactly_the_mass_beyond_the_table(transform: str) -> None:
  """The distribution function is ``Phi(-L)`` at the first knot, and so on.

  Anything else means the tails and the table disagree about how much mass
  each holds, and the density no longer integrates to one.
  """
  table = make_table(noisy_table(transform), transform)
  g = resolve_transform(transform)
  ends = g.inverse(table.knots[:, [0, -1]])

  expected = torch.tensor([TAIL_MASS, 1.0 - TAIL_MASS], dtype=torch.float64)
  torch.testing.assert_close(table.cdf(ends), expected.expand_as(ends))


@pytest.mark.parametrize("transform", ["logit", "probit", "identity"])
def test_density_integrates_to_one(transform: str) -> None:
  """The tails make the table a proper distribution, for every tail shape.

  With density zero beyond the table, ``2 * Phi(-L)`` of mass was missing; a
  tail of the wrong height would add or remove mass instead.
  """
  table = make_table(noisy_table(transform), transform)
  y = response_grid(transform, 3)

  mass = torch.trapezoid(table.pdf(y), y, dim=1)

  torch.testing.assert_close(
    mass, torch.ones(3, dtype=torch.float64), atol=2e-4, rtol=0.0
  )


@pytest.mark.parametrize("transform", ["logit", "probit", "identity"])
def test_cdf_inverts_icdf_everywhere(transform: str) -> None:
  """``cdf(icdf(p)) == p`` in the table and in both tails.

  The inverse h-function is the quantile function, so a mismatch would make a
  simulated vine reproduce the wrong conditional distribution.
  """
  table = make_table(noisy_table(transform), transform)
  p = torch.tensor(
    [
      1e-10,
      1e-5,
      TAIL_MASS / 2,
      0.01,
      0.3,
      0.5,
      0.9,
      1 - TAIL_MASS / 2,
      1 - 1e-7,
    ],
    dtype=torch.float64,
  ).expand(3, -1)

  torch.testing.assert_close(table.cdf(table.icdf(p)), p, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("transform", ["logit", "probit", "identity"])
def test_pdf_is_the_derivative_of_cdf(transform: str) -> None:
  """The density and the h-function describe one distribution.

  The previous reconstruction interpolated the density and the distribution
  function separately, so the pair copula's density was not the derivative of
  its h-function. Checked by central differences at random levels, which land
  in the table and in both tails.
  """
  table = make_table(noisy_table(transform), transform)
  generator = torch.Generator().manual_seed(2)
  levels = 1e-4 + (1 - 2e-4) * torch.rand(
    (3, 400), generator=generator, dtype=torch.float64
  )
  y = table.icdf(levels)
  h = 1e-6 * (1.0 + y.abs())

  numeric = (table.cdf(y + h) - table.cdf(y - h)) / (2 * h)

  relative = (numeric - table.pdf(y)).abs() / table.pdf(y)
  assert relative.median() < 1e-6


def test_density_is_positive_with_tied_extreme_quantiles() -> None:
  """Tied outer quantiles still give a positive, finite density everywhere.

  A tree backend's extreme quantiles collapse onto a leaf's minimum. The old
  reconstruction read that as zero width and returned density zero beyond it,
  hence ``-inf`` log-likelihoods; it is the case that motivated the tails.
  """
  q = noisy_table("logit").clone()
  q[:, :5] = q[:, 4:5]
  q[:, -4:] = q[:, -4:-3]
  table = make_table(q, "logit", smoothing=0.0)
  y = torch.logspace(-11, 0, 500, dtype=torch.float64).clamp_max(1 - 1e-11)
  y = y.unsqueeze(0).expand(3, -1).contiguous()

  density = table.pdf(y)

  assert torch.isfinite(density).all()
  assert (density > 0).all()


def test_min_slope_bounds_the_density() -> None:
  """A near-tie between two quantiles cannot produce an unbounded density.

  Sorting crossed quantiles leaves such ties; the old floor allowed densities
  up to ``1e6``, which is what made a quantile-table reconstruction spike.
  """
  q = (2.0 * SCORES).unsqueeze(0).clone()
  q[0, 10] = q[0, 11] - 1e-9
  table = make_table(q, "identity", smoothing=0.0, min_slope=0.2)
  y = torch.linspace(-8.0, 8.0, 20_001, dtype=torch.float64).unsqueeze(0)

  mean_slope = 2.0
  bound = 1.0 / math.sqrt(2.0 * math.pi) / (0.2 * mean_slope)
  assert table.pdf(y).max() <= bound * (1 + 1e-12)


def test_crossed_rows_are_sorted() -> None:
  """Rows need not arrive monotone; a crossed row reads as its sorted self."""
  q = noisy_table("logit", rows=1)
  shuffled = q[
    :, torch.randperm(q.shape[1], generator=torch.Generator().manual_seed(1))
  ]
  y = torch.linspace(0.01, 0.99, 50, dtype=torch.float64).unsqueeze(0)

  torch.testing.assert_close(
    make_table(shuffled, "logit").pdf(y), make_table(q, "logit").pdf(y)
  )


@pytest.mark.parametrize("smoothing", [0.0, 0.65, 4.0])
def test_smoothing_leaves_a_normal_table_unchanged(smoothing: float) -> None:
  """A straight line in normal scores has nothing to smooth.

  So the hermetic normal backends are exact whatever the smoothing is, and a
  smoother that moved such a table would be biased.
  """
  q = (0.5 + 1.7 * SCORES).unsqueeze(0)

  table = make_table(q, "identity", smoothing=smoothing)

  torch.testing.assert_close(table.knots, q)


def test_smoother_keeps_the_middle_and_smooths_the_ends() -> None:
  """A level keeps more of its own estimate the more precise that estimate is.

  The weights are the precision of a sample quantile, highest at the median.
  Inverted, they would smooth the peak of the density hardest and leave the
  noisiest levels -- the outermost, which a per-level model estimates from a
  handful of observations -- almost as fitted.
  """
  own = smoother(21, LIMIT, 0.65).diagonal()

  assert bool((torch.diff(own[:11]) > 0).all())
  assert own[10] > 3 * own[0]
  torch.testing.assert_close(own, own.flip(0))


def clayton_conditional(
  theta: float, u: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Exact ``V | U = u`` under Clayton: its quantiles and its density.

  Returns the logit-scale quantiles at the default levels, an evaluation grid
  on ``v`` uniform in its normal score, the quadrature weights of that grid,
  and the true conditional density on it.
  """
  alpha = normal_cdf(SCORES)
  v_q = (
    (alpha * u ** (theta + 1)) ** (-theta / (1 + theta)) + 1 - u**-theta
  ) ** (-1 / theta)
  s = torch.linspace(-8.0, 8.0, 40001, dtype=torch.float64)
  v = normal_cdf(s)
  keep = (v > 0) & (v < 1)
  s, v = s[keep], v[keep]
  weight = torch.exp(-0.5 * s * s) / math.sqrt(2 * math.pi) * (16.0 / 40000)
  # A float to a float power is typed Any; the result is a tensor.
  density: torch.Tensor = (
    (1 + theta)
    * (u * v) ** (-theta - 1)
    * (u**-theta + v**-theta - 1) ** (-2 - 1 / theta)
  )
  return torch.logit(v_q).unsqueeze(0), v.unsqueeze(0), weight, density


@pytest.mark.parametrize(("smoothing", "iae"), [(0.0, 0.0283), (0.65, 0.1162)])
def test_bias_on_an_exact_table_is_the_one_the_ab_measured(
  smoothing: float, iae: float
) -> None:
  """The smoother keeps the bias it had when the A/B chose it.

  On the exact conditional quantiles of a Clayton copula at tau = 0.7, the
  default bandwidth roughly quadruples the unsmoothed table's error. It was
  adopted anyway because it removes far more of a per-level tree backend's
  noise and leaves TabPFN's error unchanged (the A/B in ``scripts/qt_ab`` at
  cb04041); a change to the smoother that moved these numbers would void that
  comparison.
  """
  q, v, weight, truth = clayton_conditional(theta=2 * 0.7 / 0.3, u=0.5)
  table = make_table(q, "logit", smoothing=smoothing)

  error = ((table.pdf(v)[0] - truth).abs() * weight).sum()

  assert float(error) == pytest.approx(iae, abs=5e-4)


def test_exponential_tail_meets_a_straight_table_continuously() -> None:
  """Where the outer cells agree, the tail continues the table without a jump.

  The rate is read off the outer few cells rather than the outermost one, so a
  noisy table may jump at its edge; a normal one, whose cells all agree, must
  not, or the rate is wrong rather than merely robust.
  """
  q = (0.5 + 1.7 * SCORES).unsqueeze(0)
  table = make_table(q, "identity", smoothing=2.0)
  first, last = table.knots[:, :1], table.knots[:, -1:]
  h = 1e-7

  torch.testing.assert_close(
    table.pdf(first + h), table.pdf(first - h), rtol=1e-4, atol=0.0
  )
  torch.testing.assert_close(
    table.pdf(last - h), table.pdf(last + h), rtol=1e-4, atol=0.0
  )


def test_values_must_have_one_row_per_table_row() -> None:
  """A query with the wrong row count is refused rather than broadcast."""
  table = make_table(noisy_table("logit"), "logit")

  with pytest.raises(ValueError, match=r"must have shape \(3, k\)"):
    table.pdf(torch.full((2, 4), 0.5, dtype=torch.float64))


@pytest.mark.parametrize("smoothing", [0.0, QuantileTableConfig().smoothing])
def test_margin_reads_its_table_with_the_configured_smoothing(
  smoothing: float,
) -> None:
  """The margin smooths with the configuration's bandwidth, nothing else.

  Every backend shares one read-out; a margin that dropped or replaced the
  configured bandwidth would read its table differently from the others.
  """
  noisy = noisy_table("identity", rows=1)

  class Noisy(NormalQuantileBackend):
    def _predict_quantiles(
      self, x: torch.Tensor, alphas: torch.Tensor
    ) -> torch.Tensor:
      return noisy.expand(x.shape[0], -1).clone()

  config = QuantileTableConfig(smoothing=smoothing)
  margin = Noisy(transform="identity", quantile_table_config=config)
  margin._fitted = True

  x = torch.zeros((1, 1), dtype=torch.float64)

  knots = margin._predict_quantile_table(x).knots

  expected = QuantileTable(
    noisy,
    limit=config.normal_limit,
    transform=resolve_transform("identity"),
    eps=margin.eps,
    smoothing=smoothing,
    min_slope=config.min_slope,
  ).knots
  torch.testing.assert_close(knots, expected, rtol=0.0, atol=0.0)


def test_levels_are_the_normal_grid() -> None:
  """The levels are ``Phi`` of equally spaced normal scores.

  The table interpolates linearly in those scores, so levels that drifted
  from them -- linearly spaced ones, say -- would be read at the wrong
  abscissae and bias every density.
  """
  config = QuantileTableConfig(n_quantiles=11, normal_limit=2.0)
  scores = torch.linspace(-2.0, 2.0, 11, dtype=torch.float64)

  torch.testing.assert_close(config.normal_scores(), scores)
  torch.testing.assert_close(
    config.alphas(), torch.special.ndtr(scores), rtol=1e-12, atol=0.0
  )
  assert QuantileTableConfig().alphas().shape == (21,)


def test_configuration_is_immutable() -> None:
  """A shared configuration cannot be changed under the margins holding it."""
  config = QuantileTableConfig()

  with pytest.raises(AttributeError):
    # Assigning to a frozen dataclass on purpose: the guard under test.
    config.n_quantiles = 11  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
  "settings",
  [
    {"n_quantiles": 4},
    {"normal_limit": 0.0},
    {"normal_limit": 7.0},
    {"smoothing": -0.1},
    {"smoothing": math.inf},
    {"smoothing": math.nan},
    {"smoothing": None},
    {"smoothing": True},
    {"smoothing": "0.65"},
    {"min_slope": 1.0},
    {"min_slope": -0.1},
  ],
)
def test_rejects_invalid_configuration(settings: dict[str, object]) -> None:
  """A setting the reconstruction cannot use fails at construction.

  Beyond its limits each one fails later and less legibly: too few levels
  leave no interior cells, a limit past about 8 rounds the outer level to 1,
  an infinite smoothing makes every table NaN, a bool would read as a
  bandwidth of 0 or 1, ``None`` or a string would raise a ``TypeError`` that
  names neither the setting nor the fix, and a slope floor of 1 flattens
  every table to its mean slope.
  """
  with pytest.raises(ValueError, match="must"):
    QuantileTableConfig(**settings)  # ty: ignore[invalid-argument-type] - some wrong types are the point


@pytest.mark.parametrize("smoothing", [0.0, 0.65, 4.0])
def test_native_levels_keep_their_normal_score_locations(
  smoothing: float,
) -> None:
  """Nonuniform native levels cannot be relabeled as an evenly spaced grid."""
  levels = torch.tensor([0.02, 0.13, 0.4, 0.5, 0.71, 0.91], dtype=torch.float64)
  scores = torch.special.ndtri(levels)
  q = (1.2 + 2.3 * scores).unsqueeze(0)
  table = QuantileTable(
    q,
    levels=levels,
    limit=LIMIT,
    transform=resolve_transform("identity"),
    eps=1e-12,
    smoothing=smoothing,
    min_slope=0.2,
  )
  torch.testing.assert_close(table.knots, q)
  torch.testing.assert_close(table.cdf(q), levels.unsqueeze(0))
  torch.testing.assert_close(table.icdf(levels.unsqueeze(0)), q)


@pytest.mark.parametrize("transform", ["identity", "log", "logit"])
def test_asymmetric_native_tails_invert_and_integrate(transform: str) -> None:
  """Each native endpoint needs its own tail mass, including transformed tails."""
  levels = torch.tensor([0.1, 0.2, 0.45, 0.75, 0.95], dtype=torch.float64)
  q = (0.2 + 0.7 * torch.special.ndtri(levels)).unsqueeze(0)
  table = QuantileTable(
    q,
    levels=levels,
    limit=LIMIT,
    transform=resolve_transform(transform),
    eps=1e-12,
    smoothing=0.0,
    min_slope=0.2,
  )
  p = torch.tensor(
    [[1e-7, 0.01, 0.15, 0.5, 0.9, 0.99, 1.0 - 1e-7]],
    dtype=torch.float64,
  )
  torch.testing.assert_close(table.cdf(table.icdf(p)), p, atol=1e-12, rtol=1e-9)
  ends = resolve_transform(transform).inverse(q[:, [0, -1]])
  torch.testing.assert_close(table.cdf(ends), levels[[0, -1]].unsqueeze(0))
  # Integrate on a probability-spaced response grid to retain transformed tails.
  grid = torch.linspace(1e-7, 1.0 - 1e-7, 100_001, dtype=torch.float64)[None]
  y = table.icdf(grid)
  mass = torch.trapezoid(table.pdf(y), y, dim=1)
  torch.testing.assert_close(mass, torch.ones_like(mass), atol=2e-4, rtol=0)
  assert bool((torch.diff(table.cdf(y), dim=1) > 0).all())


@pytest.mark.parametrize(
  "levels",
  [
    [0.1, 0.5],
    [0.1, 0.5, 0.5],
    [0.0, 0.5, 0.9],
    [0.1, 0.5, 1.0],
    [0.5, 0.1, 0.9],
    [0.1, math.nan, 0.9],
  ],
)
def test_invalid_native_levels_are_refused(levels: list[float]) -> None:
  """A malformed probability grid must fail before interpolation or smoothing."""
  with pytest.raises(ValueError, match="QuantileTable levels must"):
    QuantileTable(
      torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float64),
      levels=torch.tensor(levels, dtype=torch.float64),
      limit=LIMIT,
      transform=resolve_transform("identity"),
      eps=1e-12,
      smoothing=0.65,
      min_slope=0.2,
    )


def test_explicit_regular_grid_matches_existing_reconstruction() -> None:
  """Native-grid support cannot move the established tabular interpolation."""
  q = (0.2 + 1.4 * SCORES).unsqueeze(0)
  old = make_table(q, "identity", smoothing=0.0)
  native = QuantileTable(
    q,
    levels=normal_cdf(SCORES),
    limit=LIMIT,
    transform=resolve_transform("identity"),
    eps=1e-12,
    smoothing=0.0,
    min_slope=0.2,
  )
  y = torch.linspace(-10.0, 10.0, 501, dtype=torch.float64)[None]
  p = torch.linspace(0.00001, 0.99999, 501, dtype=torch.float64)[None]
  torch.testing.assert_close(native.pdf(y), old.pdf(y))
  torch.testing.assert_close(native.cdf(y), old.cdf(y))
  torch.testing.assert_close(native.icdf(p), old.icdf(p))


@pytest.mark.parametrize("transform", ["log", "logit", "probit"])
def test_density_is_zero_outside_response_support(transform: str) -> None:
  """Uniform finite tails must stop at the declared response support."""
  table = make_table((0.2 + SCORES).unsqueeze(0), transform)
  y = torch.tensor([[-1.0, -0.1]], dtype=torch.float64)
  if transform != "log":
    y = torch.cat([y, 1.0 - y], dim=1)
  torch.testing.assert_close(table.pdf(y), torch.zeros_like(y))


def test_native_smoothing_cache() -> None:
  """A cached inference matrix must preserve gradients and distinguish grids."""
  levels = torch.tensor([0.06, 0.25, 0.51, 0.72, 0.9], dtype=torch.float64)
  q = torch.tensor(
    [[-2.0, -0.5, 0.0, 0.8, 2.0]], dtype=torch.float64, requires_grad=True
  )

  def knots(grid: torch.Tensor, bandwidth: float = 0.51) -> torch.Tensor:
    return QuantileTable(
      q,
      levels=grid,
      limit=LIMIT,
      transform=resolve_transform("identity"),
      eps=1e-12,
      smoothing=bandwidth,
      min_slope=0.2,
    ).knots

  with torch.inference_mode():
    expected = knots(levels)
  hits = cached_native_smoother.cache_info().hits
  result = knots(levels.clone())
  assert cached_native_smoother.cache_info().hits == hits + 1
  torch.testing.assert_close(result, expected)
  (gradient,) = torch.autograd.grad(result.sum(), q)
  assert gradient.isfinite().all()
  assert not torch.allclose(result, knots(levels, 0.21))
  different = levels.clone()
  different[1] = 0.18
  assert not torch.allclose(result, knots(different))

  # A variable grid must retain its own graph, even on a cache hit by value.
  grid = levels.clone().requires_grad_()
  direct = knots(grid)
  torch.testing.assert_close(direct, result)
  dq, dp = torch.autograd.grad(direct.sum(), (q, grid))
  torch.testing.assert_close(dq, gradient)
  assert dp.isfinite().all() and dp.abs().sum() > 0


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_nine_native_levels_read_a_normal(scale: float) -> None:
  """TimesFM's nine levels, 0.1 to 0.9, must read as a proper Normal law.

  The read-out is one method for every backend, so the coarsest native grid
  gets no tuning of its own: the default smoothing and floors apply. Inside
  the levels the table must be the Normal itself, since its quantiles are
  linear in normal scores; beyond them, 10% of mass on each side goes to an
  exponential tail, which must keep the density positive, the distribution
  proper and invertible, and the loss to the true law small. The true law
  here is also the one-step law of a Gaussian AR(1), so this is the read-out
  every prequential PIT of such a forecaster goes through.
  """
  levels = torch.arange(1, 10, dtype=torch.float64) / 10
  mean = 0.7
  cfg = QuantileTableConfig()
  table = QuantileTable(
    (mean + scale * torch.special.ndtri(levels)).unsqueeze(0),
    limit=cfg.normal_limit,
    levels=levels,
    transform=resolve_transform("identity"),
    eps=1e-6,
    smoothing=cfg.smoothing,
    min_slope=cfg.min_slope,
  )
  inner = mean + scale * torch.linspace(-1.28, 1.28, 41, dtype=torch.float64)
  exact = torch.special.ndtr((inner - mean) / scale)
  torch.testing.assert_close(table.cdf(inner.unsqueeze(0)).squeeze(0), exact)

  y = mean + scale * torch.linspace(-40, 40, 400_001, dtype=torch.float64)
  pdf = table.pdf(y.unsqueeze(0)).squeeze(0)
  assert bool((pdf > 0).all()) and bool(pdf.isfinite().all())
  assert float(torch.trapezoid(pdf, y)) == pytest.approx(1.0, abs=1e-6)
  log_truth = -0.5 * ((y - mean) / scale) ** 2 - math.log(
    scale * math.sqrt(2 * math.pi)
  )
  # Kullback-Leibler divergence from the Normal; about 0.0055 nats.
  kl = torch.trapezoid(log_truth.exp() * (log_truth - pdf.log()), y)
  assert 0.0 < float(kl) < 0.01

  probe = mean + scale * torch.linspace(-5, 5, 101, dtype=torch.float64)
  p = table.cdf(probe.unsqueeze(0))
  assert bool((p.diff() > 0).all())
  torch.testing.assert_close(table.icdf(p).squeeze(0), probe)
  h = 1e-5 * scale
  slope = (
    table.cdf((probe + h).unsqueeze(0)) - table.cdf((probe - h).unsqueeze(0))
  ) / (2 * h)
  torch.testing.assert_close(
    slope.squeeze(0),
    table.pdf(probe.unsqueeze(0)).squeeze(0),
    rtol=1e-4,
    atol=1e-8,
  )
