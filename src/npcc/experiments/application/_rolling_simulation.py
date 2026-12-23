"""Schedule the inverse Rosenblatt cascade for all three rooted triples."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Inverse = Callable[
  [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
  np.ndarray,
]


def simulate(base: np.ndarray, predict: Inverse) -> np.ndarray:
  """Invert the three C-vines in two batches of independent pair queries.

  Parameters
  ----------
  base : numpy.ndarray, shape (b, m, 3)
      Independent uniforms for b dates and m draws, shared across roots.
  predict : callable
      Evaluate inverse h-functions in row order. Arguments are rows of
      variable indices (target, conditioning, optional root), date offsets,
      conditioning PITs, probabilities and the root PITs for the upper tree
      or None. The caller handles inference chunks and pair-level clamping.

  Returns
  -------
  numpy.ndarray
      Simulated PITs in date, root, draw, variable order.
  """
  # VinecopBase trims the raw uniforms at float64 precision. The root also
  # serves as a covariate, where it must retain this finer precision.
  u = np.clip(base, 1e-10, 1.0 - 1e-10)
  dates, draws, _ = u.shape
  day, root, draw = np.indices((dates, 3, draws)).reshape(3, -1)
  i, j = np.array([[1, 2], [0, 2], [0, 1]])[root].T
  rows = u[day, draw]
  index = np.arange(len(day))
  r = rows[index, root]
  # For leaves i < j, the independent uniform for j is already its rank
  # given the root. The upper inversion needs no simulated leaf values.
  q = rows[index, j]
  p = predict(np.column_stack((i, j, root)), day, q, rows[index, i], r)
  # Both conditional ranks are now known, so invert both leaves together.
  leaves = np.column_stack((i, j)).ravel()
  values = predict(
    np.column_stack((leaves, root.repeat(2))),
    day.repeat(2),
    r.repeat(2),
    np.column_stack((p, q)).ravel(),
    None,
  )
  rows[index.repeat(2), leaves] = values
  return rows.reshape(dates, 3, draws, 3)
