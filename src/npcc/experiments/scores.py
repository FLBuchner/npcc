"""Scores of a joint probabilistic forecast: its log score and two draw scores.

Shared by the simulation study and the weather applications. Every function
takes one row per test case, and every score is negatively oriented: lower is
better.

- :func:`joint_nll` is the log score of a copula model, read off its two
  halves: the copula's log-density at the margins' probability integral
  transforms and the margins' own log-densities.
- :func:`energy_score` and :func:`variogram_score` score draws from the
  forecast. Draws are ``(n, m, d)``, ``m`` per case, and observations
  ``(n, d)``, both on the scale the score is read on: a caller whose
  variables have different units divides each by a scale of its own first,
  so that no variable's units dominate a distance.
"""

from __future__ import annotations

import numpy as np

__all__ = ["energy_score", "joint_nll", "variogram_score"]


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


def energy_score(draws: np.ndarray, observed: np.ndarray) -> np.ndarray:
  """The energy score of each case, estimated from its draws.

  ``ES = E||X - y|| - E||X - X'|| / 2``. The first term is the mean over the
  ``m`` draws. The second pairs the first half of the draws with the second,
  ``h = m // 2`` independent pairs, which estimates it without bias in
  ``O(m)`` memory where every pair would take ``O(m^2)``; with an odd ``m``
  the last draw enters the first term only.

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
  m = draws.shape[1]
  if m < 2:
    raise ValueError(f"draws must hold at least two per case; got {m}")
  half = m // 2
  energy = np.linalg.norm(draws - observed[:, None], axis=2).mean(axis=1)
  spread = np.linalg.norm(draws[:, :half] - draws[:, half : 2 * half], axis=2)
  return energy - 0.5 * spread.mean(axis=1)


def variogram_score(
  draws: np.ndarray, observed: np.ndarray, *, p: float = 0.5
) -> np.ndarray:
  """The variogram score of order ``p`` of each case, with unit weights.

  ``VS_p = sum_{i < j} (|y_i - y_j|^p - E|X_i - X_j|^p)^2``, the expectation
  the mean over the draws.

  Parameters
  ----------
  draws : numpy.ndarray, shape (n, m, d)
      Draws from each case's forecast.
  observed : numpy.ndarray, shape (n, d)
      Each case's observation.
  p : float, default 0.5
      The order.

  Returns
  -------
  numpy.ndarray, shape (n,)
      The variogram score; lower is better.
  """
  score = np.zeros(observed.shape[0])
  for i in range(observed.shape[1]):
    for j in range(i):
      seen = np.abs(observed[:, i] - observed[:, j]) ** p
      drawn = (np.abs(draws[:, :, i] - draws[:, :, j]) ** p).mean(axis=1)
      score += (seen - drawn) ** 2
  return score
