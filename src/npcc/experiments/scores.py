"""Scores of a joint probabilistic forecast: its log score and its draw scores.

Shared by the simulation study and the weather applications. Every function
takes one row per test case, and every score is negatively oriented: lower is
better.

- :func:`joint_nll` is the log score of a copula model, read off its two
  halves: the copula's log-density at the margins' probability integral
  transforms and the margins' own log-densities.
- :func:`crps_quantiles` is the CRPS of a margin given as a quantile table,
  computed exactly on the distribution the table reads out.
- :func:`energy_score`, :func:`variogram_score` and :func:`crps_sample`
  score draws from the forecast. Draws are ``(n, m, d)``, ``m`` per case, and
  observations ``(n, d)``, both on the scale the score is read on: a caller
  whose variables have different units divides each by a scale of its own
  first, so that no variable's units dominate a distance. Each is *fair*: its
  expectation over ``m`` independent draws is the score of the forecast the
  draws come from, whatever ``m``, so arms with the same forecast tie in
  expectation however few draws they are scored on.
"""

from __future__ import annotations

import numpy as np

__all__ = [
  "crps_quantiles",
  "crps_sample",
  "energy_score",
  "joint_nll",
  "variogram_score",
]

#: Cases per block of the energy score's pair distances, which take
#: ``O(m^2 d)`` memory per case.
_PAIR_BLOCK = 2**22


def joint_nll(logcop: np.ndarray, logpdf: np.ndarray) -> np.ndarray:
  """The joint negative log-likelihood of each case, its log score.

  The joint density is the copula density at the margins' probability
  integral transforms times the margins' densities, so its negative log is
  ``-(logcop + sum_j logpdf[:, j])``.

  Parameters
  ----------
  logcop : numpy.ndarray, shape (n,)
      The copula log-density of each case.
  logpdf : numpy.ndarray, shape (n, d)
      Each margin's log-density of each case.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The joint negative log-likelihood.
  """
  return -(logcop + logpdf.sum(axis=1))


def crps_quantiles(
  observed: np.ndarray, quantiles: np.ndarray, levels: np.ndarray
) -> np.ndarray:
  """The CRPS of each case's quantile table, exact on its read-out.

  The table is read out as the distribution whose quantile function is the
  linear interpolation of ``(levels, quantiles)``, held at the first
  quantile below the first level and at the last above the last: the
  distribution that inverting a uniform through the table with
  :func:`numpy.interp` draws from. Its CRPS is twice the integral of the
  pinball loss over the level, ``2 int_0^1 rho_a(y - Q(a)) da`` with
  ``rho_a(e) = max(a e, (a - 1) e)``. On each piece of the read-out, split
  where ``Q(a)`` crosses ``y``, the integrand is the product of two linear
  functions of ``a``, so Simpson's rule integrates it exactly.

  Parameters
  ----------
  observed : numpy.ndarray, shape (n,)
      Each case's observation.
  quantiles : numpy.ndarray, shape (n, L)
      Each case's quantiles at ``levels``, nondecreasing along a row.
  levels : numpy.ndarray, shape (L,)
      Increasing probability levels in ``(0, 1)``.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The CRPS, in the observations' units; lower is better.

  Raises
  ------
  ValueError
      If the shapes do not match, the levels are not increasing inside the
      unit interval, or a row of quantiles decreases by more than rounding.
  """
  y = np.asarray(observed, dtype=np.float64)
  q = np.asarray(quantiles, dtype=np.float64)
  a = np.asarray(levels, dtype=np.float64)
  if a.ndim != 1 or q.shape != (*y.shape, len(a)) or y.ndim != 1:
    raise ValueError(
      f"observed, quantiles and levels must have shapes (n,), (n, L) and "
      f"(L,); got {y.shape}, {q.shape} and {a.shape}"
    )
  if not (np.all(np.diff(a) > 0) and a[0] > 0 and a[-1] < 1):
    raise ValueError(f"levels must increase inside (0, 1); got {a}")
  # A read-out's rounding may step back by a few ulps; more is a defect.
  if np.any(np.diff(q, axis=1) < -1e-9 * (1.0 + np.abs(q[:, 1:]))):
    raise ValueError("quantiles must be nondecreasing along each row")
  knots = np.concatenate([[0.0], a, [1.0]])
  q = np.concatenate([q[:, :1], q, q[:, -1:]], axis=1)
  a0, a1 = knots[:-1], knots[1:]
  q0, q1 = q[:, :-1], q[:, 1:]
  slope = (q1 - q0) / (a1 - a0)
  # Where the piece crosses the observation; its end when it does not.
  inside = (q0 < y[:, None]) & (y[:, None] < q1)
  safe = np.where(inside, slope, 1.0)
  cross = np.where(inside, a0 + (y[:, None] - q0) / safe, a1)

  def piece(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    def loss(alpha: np.ndarray) -> np.ndarray:
      error = y[:, None] - (q0 + slope * (alpha - a0))
      return np.maximum(alpha * error, (alpha - 1.0) * error)

    mid = 0.5 * (lo + hi)
    return (hi - lo) / 6.0 * (loss(lo) + 4.0 * loss(mid) + loss(hi))

  # Each half is one sign of the error, so the maximum picks one linear
  # factor throughout it and the integrand is a quadratic there.
  return 2.0 * (piece(a0, cross) + piece(cross, a1)).sum(axis=1)


def energy_score(draws: np.ndarray, observed: np.ndarray) -> np.ndarray:
  """The energy score of each case, its fair estimate from the draws.

  ``ES = E||X - y|| - E||X - X'|| / 2``. The first term is the mean over the
  ``m`` draws, the second the mean over the ``m (m - 1)`` ordered pairs of
  distinct draws: each pair is two independent draws, so the estimate is
  unbiased for the score of the forecast the draws come from.

  Parameters
  ----------
  draws : numpy.ndarray, shape (n, m, d)
      Draws from each case's forecast, ``m >= 2``.
  observed : numpy.ndarray, shape (n, d)
      Each case's observation.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The energy score; lower is better.

  Raises
  ------
  ValueError
      If there are fewer than two draws per case.
  """
  n, m, d = draws.shape
  if m < 2:
    raise ValueError(f"draws must hold at least two per case; got {m}")
  energy = np.linalg.norm(draws - observed[:, None], axis=2).mean(axis=1)
  spread = np.empty(n)
  block = max(1, _PAIR_BLOCK // (m * m * d))
  for start in range(0, n, block):
    x = draws[start : start + block]
    # The diagonal, each draw with itself, is zero and adds nothing.
    gaps = np.linalg.norm(x[:, :, None] - x[:, None], axis=3)
    spread[start : start + block] = gaps.sum(axis=(1, 2)) / (m * (m - 1))
  return energy - 0.5 * spread


def crps_sample(draws: np.ndarray, observed: np.ndarray) -> np.ndarray:
  """The CRPS of each case, its fair estimate from the draws.

  ``CRPS = E|X - y| - E|X - X'| / 2``, the energy score in one dimension:
  the first mean runs over the ``m`` draws, the second over the ``m (m - 1)``
  ordered pairs of distinct draws, which makes the estimate unbiased for the
  CRPS of the forecast the draws come from. The pair sum is read off the
  sorted draws, ``sum_{i != j} |x_i - x_j| = 2 sum_{k=1}^m (2k - m - 1)
  x_(k)``, in ``O(m log m)`` time.

  Parameters
  ----------
  draws : numpy.ndarray, shape (n, m)
      Draws of one variable from each case's forecast, ``m >= 2``.
  observed : numpy.ndarray, shape (n,)
      Each case's observation.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The CRPS, in the variable's units; lower is better.

  Raises
  ------
  ValueError
      If the shapes do not match or there are fewer than two draws.
  """
  draws = np.asarray(draws, dtype=np.float64)
  observed = np.asarray(observed, dtype=np.float64)
  if draws.ndim != 2 or observed.shape != draws.shape[:1] or draws.shape[1] < 2:
    raise ValueError(
      f"draws and observed must have shapes (n, m) and (n,) with m >= 2; got "
      f"{draws.shape} and {observed.shape}"
    )
  m = draws.shape[1]
  accuracy = np.abs(draws - observed[:, None]).mean(axis=1)
  weights = 2.0 * np.arange(1, m + 1) - m - 1
  spread = np.sort(draws, axis=1) @ weights / (m * (m - 1))
  return accuracy - spread


def variogram_score(
  draws: np.ndarray, observed: np.ndarray, *, p: float = 0.5
) -> np.ndarray:
  """The variogram score of order ``p`` of each case, its fair estimate.

  ``VS_p = sum_{i < j} (v_ij - E V_ij)^2`` with unit weights, where
  ``v_ij = |y_i - y_j|^p`` and ``V_ij = |X_i - X_j|^p``. Plugging the draws'
  mean ``V_ij-bar`` in for ``E V_ij`` overstates each term by
  ``Var V_ij / m`` on average, which penalizes a forecast for being scored
  on few draws. The fair estimate subtracts the unbiased estimate of that
  excess, ``s_ij^2 / m`` with ``s_ij^2`` the draws' sample variance of
  ``V_ij`` (``m - 1`` in the denominator), so it is unbiased for the
  score. One case's estimate can then fall below zero; the mean over cases
  is what it is read for.

  Parameters
  ----------
  draws : numpy.ndarray, shape (n, m, d)
      Draws from each case's forecast, ``m >= 2``.
  observed : numpy.ndarray, shape (n, d)
      Each case's observation.
  p : float, default 0.5
      The order.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The variogram score; lower is better.

  Raises
  ------
  ValueError
      If there are fewer than two draws per case.
  """
  m = draws.shape[1]
  if m < 2:
    raise ValueError(f"draws must hold at least two per case; got {m}")
  score = np.zeros(observed.shape[0])
  for i in range(observed.shape[1]):
    for j in range(i):
      seen = np.abs(observed[:, i] - observed[:, j]) ** p
      drawn = np.abs(draws[:, :, i] - draws[:, :, j]) ** p
      excess = drawn.var(axis=1, ddof=1) / m
      score += (seen - drawn.mean(axis=1)) ** 2 - excess
  return score
