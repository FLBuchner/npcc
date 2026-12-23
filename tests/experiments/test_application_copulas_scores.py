"""The inverse margins that map the application's copula draws to responses."""

from __future__ import annotations

import numpy as np

from npcc.experiments.application import joint_scores


def test_a_draw_at_a_level_is_that_levels_quantile() -> None:
  """The inverse margins must read each case's own quantile table.

  A draw mapped through another case's table, or another variable's, lands
  on the wrong quantile, which the synthetic tables below tell apart; and a
  draw between two levels must interpolate linearly between their quantiles.
  """
  rng = np.random.default_rng(2)
  levels = np.array([0.1, 0.5, 0.9])
  quantiles = np.sort(rng.normal(size=(4, 3, 2)), axis=1)
  at_levels = np.broadcast_to(levels[None, :, None], (4, 3, 2))
  np.testing.assert_array_equal(
    joint_scores.inverse_margins(at_levels, levels, quantiles), quantiles
  )
  midway = np.full((4, 1, 2), 0.3)
  np.testing.assert_allclose(
    joint_scores.inverse_margins(midway, levels, quantiles)[:, 0],
    0.5 * (quantiles[:, 0] + quantiles[:, 1]),
    rtol=1e-12,
  )
