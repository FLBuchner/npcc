"""Copula draws of a joint forecast, mapped to the response scale.

The scores of those draws, and the joint log score, are in
:mod:`npcc.experiments.scores`, which the simulation study shares.
"""

from __future__ import annotations

import numpy as np


def inverse_margins(
  uniforms: np.ndarray, levels: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
  """Copula draws mapped to responses through each case's quantile table.

  Draw ``s`` of case ``i`` in variable ``j`` is the linear interpolation of
  ``(levels, quantiles[i, :, j])`` at ``uniforms[i, s, j]``; a level below
  the first or above the last takes the end quantile.

  Parameters
  ----------
  uniforms : numpy.ndarray, shape (n, m, d)
      Draws from the copula, in ``[0, 1]``.
  levels : numpy.ndarray, shape (L,)
      Increasing probability levels.
  quantiles : numpy.ndarray, shape (n, L, d)
      Each case's marginal quantiles at ``levels``, nondecreasing along the
      level axis.

  Returns
  -------
  numpy.ndarray, shape (n, m, d)
      The draws on the response scale.
  """
  draws = np.empty_like(uniforms, dtype=np.float64)
  for j in range(uniforms.shape[2]):
    for i in range(uniforms.shape[0]):
      draws[i, :, j] = np.interp(uniforms[i, :, j], levels, quantiles[i, :, j])
  return draws
