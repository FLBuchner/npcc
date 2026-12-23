"""The shared scores of a joint forecast.

Each score is checked against its formula written out case by case.
"""

from __future__ import annotations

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
  """The energy estimator must be the mean distance less half the halves'.

  A second term over the wrong pairs, or not halved, still gives a plausible
  number; only the formula, written out, tells them apart.
  """
  rng = np.random.default_rng(0)
  draws = rng.normal(size=(4, 7, 3))
  observed = rng.normal(size=(4, 3))
  want = []
  for i in range(4):
    first = np.mean([np.linalg.norm(x - observed[i]) for x in draws[i]])
    pairs = [np.linalg.norm(draws[i, s] - draws[i, s + 3]) for s in range(3)]
    want.append(first - 0.5 * np.mean(pairs))
  got = scores.energy_score(draws, observed)
  np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_variogram_score_is_its_formula() -> None:
  """The variogram score must sum every pair once, at order 1/2.

  A pair counted twice, or the order applied to the mean rather than to each
  draw, changes the score's scale and its ranking of forecasts.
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
        want[n] += (seen - drawn) ** 2
  got = scores.variogram_score(draws, observed)
  np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_energy_score_needs_two_draws() -> None:
  """One draw has no second half, and its spread term would be empty."""
  with pytest.raises(ValueError, match="at least two"):
    scores.energy_score(np.zeros((2, 1, 3)), np.zeros((2, 3)))


def test_the_sample_crps_is_its_formula() -> None:
  """The CRPS of the draws must average every pair, the draw itself included.

  A pair term over distinct pairs only, or the energy score's halves, would
  score the same draws differently; the double sum, written out, does not.
  """
  rng = np.random.default_rng(2)
  draws = rng.normal(size=(4, 9))
  observed = rng.normal(size=4)
  want = [
    np.abs(draws[i] - observed[i]).mean()
    - 0.5 * np.abs(draws[i][:, None] - draws[i][None]).mean()
    for i in range(4)
  ]
  np.testing.assert_allclose(
    scores.crps_sample(draws, observed), want, rtol=1e-12
  )
  np.testing.assert_allclose(
    scores.crps_sample(np.full((1, 1), 2.0), np.array([5.0])), [3.0]
  )
  with pytest.raises(ValueError, match="shapes"):
    scores.crps_sample(np.zeros((2, 0)), np.zeros(2))
