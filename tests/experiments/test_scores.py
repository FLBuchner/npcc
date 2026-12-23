"""The shared scores of a joint forecast.

Each score is checked against its formula written out case by case.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from npcc.experiments import scores


def test_the_joint_nll_adds_the_margins_to_the_copula() -> None:
  """The log score must add every margin's log-density to the copula's.

  A sum over the wrong axis, or a dropped copula term, leaves a number of the
  right shape; only the sum, written out, tells them apart.
  """
  rng = np.random.default_rng(3)
  logcop = rng.normal(size=4)
  logpdf = rng.normal(size=(4, 3))
  want = [-(logcop[i] + logpdf[i].sum()) for i in range(4)]
  np.testing.assert_allclose(scores.joint_nll(logcop, logpdf), want, rtol=1e-14)


def test_the_energy_score_is_its_formula() -> None:
  """The energy estimator must average every pair of distinct draws.

  A pair term over the halves only, or with each draw's zero distance to
  itself in the denominator, still gives a plausible number, and the latter
  favors a forecast scored on few draws; only the formula, written out,
  tells them apart.
  """
  rng = np.random.default_rng(0)
  draws = rng.normal(size=(4, 7, 3))
  observed = rng.normal(size=(4, 3))
  want = []
  for i in range(4):
    first = np.mean([np.linalg.norm(x - observed[i]) for x in draws[i]])
    pairs = [
      np.linalg.norm(draws[i, s] - draws[i, t])
      for s in range(7)
      for t in range(7)
      if s != t
    ]
    want.append(first - 0.5 * np.mean(pairs))
  got = scores.energy_score(draws, observed)
  np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_draw_scores_are_fair() -> None:
  """Each draw score's mean over few draws must be the forecast's score.

  An estimator with each draw paired with itself, or a variogram score with
  the plug-in mean squared, is biased by ``O(1 / m)``: at ``m = 3`` it ranks
  a forecast by how many draws it got. Averaged over many replicates of
  three draws from ``N(0, 1)``, each fair score must match its value on a
  large sample.
  """
  rng = np.random.default_rng(5)
  observed = np.array([[0.3, -1.1]])
  big = rng.normal(size=(1, 200_000, 2))
  small = rng.normal(size=(40_000, 3, 2))
  y = np.repeat(observed, len(small), axis=0)
  # The large sample's own bias is O(1 / 200000), far below the tolerance.
  np.testing.assert_allclose(
    scores.energy_score(small, y).mean(),
    np.linalg.norm(big[0] - observed, axis=1).mean()
    - 0.5 * np.linalg.norm(big[0, ::2] - big[0, 1::2], axis=1).mean(),
    atol=0.01,
  )
  seen = np.abs(observed[0, 0] - observed[0, 1]) ** 0.5
  drawn = np.abs(big[0, :, 0] - big[0, :, 1]) ** 0.5
  np.testing.assert_allclose(
    scores.variogram_score(small, y).mean(),
    (seen - drawn.mean()) ** 2,
    atol=0.01,
  )
  np.testing.assert_allclose(
    scores.crps_sample(small[..., 0], y[:, 0]).mean(),
    _normal_crps(observed[0, 0]),
    atol=0.01,
  )


def _normal_crps(y: float | np.ndarray) -> float | np.ndarray:
  """The CRPS of ``N(0, 1)`` at ``y``, in closed form."""
  pdf = np.exp(-0.5 * np.square(y)) / np.sqrt(2.0 * np.pi)
  cdf = 0.5 * (1.0 + _erf(np.asarray(y) / np.sqrt(2.0)))
  return y * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi)


def _erf(x: np.ndarray) -> np.ndarray:
  return np.vectorize(math.erf)(x)


def test_the_variogram_score_is_its_formula() -> None:
  """The variogram score must sum every pair once, at order 1/2, fairly.

  A pair counted twice, or the order applied to the mean rather than to each
  draw, changes the score's scale and its ranking of forecasts; a term
  without the sample variance's share taken off is biased by ``1 / m``.
  """
  rng = np.random.default_rng(1)
  draws = rng.normal(size=(5, 6, 4))
  observed = rng.normal(size=(5, 4))
  want = np.zeros(5)
  for n in range(5):
    for i in range(4):
      for j in range(i + 1, 4):
        seen = abs(observed[n, i] - observed[n, j]) ** 0.5
        drawn = np.mean(
          [abs(draws[n, s, i] - draws[n, s, j]) ** 0.5 for s in range(6)]
        )
        values = [abs(draws[n, s, i] - draws[n, s, j]) ** 0.5 for s in range(6)]
        want[n] += (seen - drawn) ** 2 - np.var(values, ddof=1) / 6
  got = scores.variogram_score(draws, observed)
  np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_energy_score_needs_two_draws() -> None:
  """One draw has no second half, and its spread term would be empty."""
  with pytest.raises(ValueError, match="at least two"):
    scores.energy_score(np.zeros((2, 1, 3)), np.zeros((2, 3)))


def test_the_sample_crps_is_its_formula() -> None:
  """The CRPS of the draws must average every pair of distinct draws.

  A pair term with each draw paired with itself is the empirical
  distribution's CRPS, biased by ``O(1 / m)``; the double sum over distinct
  pairs, written out, tells them apart.
  """
  rng = np.random.default_rng(2)
  draws = rng.normal(size=(4, 9))
  observed = rng.normal(size=4)
  want = [
    np.abs(draws[i] - observed[i]).mean()
    - 0.5 * np.abs(draws[i][:, None] - draws[i][None]).sum() / (9 * 8)
    for i in range(4)
  ]
  np.testing.assert_allclose(
    scores.crps_sample(draws, observed), want, rtol=1e-12
  )
  np.testing.assert_allclose(
    scores.crps_sample(np.full((1, 2), 2.0), np.array([5.0])), [3.0]
  )
  with pytest.raises(ValueError, match="shapes"):
    scores.crps_sample(np.zeros((2, 1)), np.zeros(2))


def test_the_quantile_crps_is_the_normal_one() -> None:
  """The CRPS of a fine Normal quantile table must be the Normal's.

  A mean pinball loss over the levels, the usual stand-in, leaves out the
  tails beyond the end levels and is off by a share that does not vanish
  with the observation's distance; the exact integral of the read-out is
  within the table's own resolution of the closed form.
  """
  levels = np.arange(1, 100_000) / 100_000
  table = np.array([_quantile(a) for a in (levels,)])[0]
  y = np.array([-3.0, -0.4, 0.0, 1.3, 5.0])
  got = scores.crps_quantiles(y, np.tile(table, (len(y), 1)), levels)
  np.testing.assert_allclose(got, _normal_crps(y), atol=2e-5)


def test_the_quantile_crps_integrates_its_read_out() -> None:
  """The CRPS must integrate the interpolated table, tails held flat.

  A table read out differently from how it is sampled scores a forecast
  that is not the one drawn from. Twice the pinball loss of the
  interpolated table, integrated on a fine grid of levels, must agree.
  """
  rng = np.random.default_rng(4)
  levels = np.sort(rng.uniform(0.02, 0.98, size=9))
  table = np.sort(rng.normal(size=(6, 9)), axis=1)
  table[0, 3:6] = table[0, 3]
  y = rng.normal(scale=2.0, size=6)
  y[0] = table[0, 3]
  grid = (np.arange(2_000_000) + 0.5) / 2_000_000
  want = []
  for i in range(6):
    q = np.interp(grid, levels, table[i])
    e = y[i] - q
    want.append(2.0 * np.maximum(grid * e, (grid - 1.0) * e).mean())
  got = scores.crps_quantiles(y, table, levels)
  np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)
  with pytest.raises(ValueError, match="nondecreasing"):
    scores.crps_quantiles(y[:1], table[:1, ::-1], levels)


def _quantile(a: np.ndarray) -> np.ndarray:
  """The standard Normal quantile, by bisection on the error function."""
  lo, hi = np.full_like(a, -12.0), np.full_like(a, 12.0)
  for _ in range(80):
    mid = 0.5 * (lo + hi)
    below = 0.5 * (1.0 + _erf(mid / np.sqrt(2.0))) < a
    lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
  return 0.5 * (lo + hi)
