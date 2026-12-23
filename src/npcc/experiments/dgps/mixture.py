"""DGP C: a covariate-weighted mixture of two Gaussian copulas.

``c(u | x) = w(x1) c_F(u) + (1 - w(x1)) c_B(u)`` with ``w(x1) = x1``:

* ``R_F`` is one-factor, ``R_F = l l' + diag(1 - l_j^2)``, with strong
  loadings ``l_j ~ Unif[factor_loadings]`` (default ``[0.7, 0.95]``);
* ``R_B`` is a block matrix: a random permutation of the variables is cut
  into ``max(2, ceil(d / block_size))`` contiguous blocks of near-equal size,
  each with its own factor, and ``R_B = L L' + diag(1 - m_j^2)`` where
  variable ``j``'s only nonzero loading is ``m_j = s_j v_j`` on its block's
  factor, ``v_j ~ Unif[block_loadings]`` (default ``[0.3, 0.7]``) and
  ``s_j = -1`` with probability ``negative_share`` (default 0.5). Within a
  block the correlations ``m_i m_j`` are weaker and of either sign, between
  blocks they are zero.

Both are positive definite by construction, since every ``1 - l_j^2`` and
``1 - m_j^2`` is positive. The mixture is not a simplified vine on any
structure, and favors neither decomposition. A draw picks the factor
component with probability ``w(x1)``, draws ``Z ~ N(0, R)``, and returns
``Phi(Z)``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import special

from npcc.experiments.dgps.base import CopulaDGP
from npcc.experiments.dgps.margins import (
  NOISES,
  LocationScaleMargins,
  draw_margins,
)


def _gaussian_copula_logpdf(z: np.ndarray, chol: np.ndarray) -> np.ndarray:
  """``log c_R(Phi(z))`` from the normal scores ``z`` and ``chol(R)``."""
  # Triangular solve: rows of z are observations, so solve L a = z'.
  a = np.linalg.solve(chol, z.T).T
  logdet = 2.0 * np.log(np.diag(chol)).sum()
  return -0.5 * logdet - 0.5 * ((a * a).sum(axis=1) - (z * z).sum(axis=1))


class GaussianMixtureDGP(CopulaDGP):
  """Mixture of two Gaussian copulas with weight ``x1`` on the first.

  Parameters
  ----------
  name : str
      The truth's label.
  margins : LocationScaleMargins
      The true margins.
  corr_factor : numpy.ndarray
      ``R_F``, ``(d, d)``, the component of weight ``x1``.
  corr_block : numpy.ndarray
      ``R_B``, ``(d, d)``, the component of weight ``1 - x1``.
  p : int, default 3
      The covariate dimension.
  """

  def __init__(
    self,
    name: str,
    margins: LocationScaleMargins,
    corr_factor: np.ndarray,
    corr_block: np.ndarray,
    p: int = 3,
  ) -> None:
    super().__init__(name, margins, p)
    d = margins.d
    for label, corr in (
      ("corr_factor", corr_factor),
      ("corr_block", corr_block),
    ):
      if corr.shape != (d, d) or not np.allclose(np.diag(corr), 1.0):
        raise ValueError(
          f"GaussianMixtureDGP: {label} must be a ({d}, {d}) correlation "
          f"matrix; got shape {corr.shape}"
        )
    self.corr_factor = corr_factor
    self.corr_block = corr_block
    # np.linalg.cholesky raises on a matrix that is not positive definite.
    self._chol = (
      np.linalg.cholesky(corr_factor),
      np.linalg.cholesky(corr_block),
    )

  @staticmethod
  def weight(x1: np.ndarray) -> np.ndarray:
    """The factor component's weight, ``w(x1) = x1``.

    Parameters
    ----------
    x1 : numpy.ndarray
        The covariate, ``(n,)``, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``(n,)``.
    """
    return np.clip(x1, 0.0, 1.0)

  def component_logpdfs(self, u: np.ndarray) -> np.ndarray:
    """Log densities of the two components at ``u``.

    Parameters
    ----------
    u : numpy.ndarray
        Copula-scale points, ``(n, d)``.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)``: the factor component, then the block one.
    """
    z = special.ndtri(u)
    return np.column_stack([_gaussian_copula_logpdf(z, c) for c in self._chol])

  def _copula_logpdf(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    w = self.weight(x[:, 0])
    with np.errstate(divide="ignore"):
      logw = np.column_stack([np.log(w), np.log1p(-w)])
    return special.logsumexp(logw + self.component_logpdfs(u), axis=1)

  def _copula_sample(
    self, x: np.ndarray, generator: torch.Generator
  ) -> np.ndarray:
    n = x.shape[0]
    pick = torch.rand(n, generator=generator, dtype=torch.float64).numpy()
    eps = torch.randn((n, self.d), generator=generator, dtype=torch.float64)
    eps = eps.numpy()
    factor = pick < self.weight(x[:, 0])
    z = np.where(factor[:, None], eps @ self._chol[0].T, eps @ self._chol[1].T)
    return special.ndtr(z)

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of the truth.

    Returns
    -------
    dict
        The two correlation matrices, the margins and the label.
    """
    return {
      "name": self.name,
      "d": self.d,
      "corr_factor": self.corr_factor.tolist(),
      "corr_block": self.corr_block.tolist(),
      "location_slopes": list(self.margins.location_slopes),
      "log_scale_slopes": list(self.margins.log_scale_slopes),
      "noises": list(self.margins.noises),
    }


def _from_loadings(load: np.ndarray) -> np.ndarray:
  """``L L' + diag(1 - rowsum(L^2))``, a correlation matrix when rows < 1."""
  corr = load @ load.T
  np.fill_diagonal(corr, 1.0)
  return corr


def draw_mixture_dgp(
  d: int,
  *,
  seed: int,
  name: str = "C",
  factor_loadings: tuple[float, float] = (0.7, 0.95),
  block_loadings: tuple[float, float] = (0.3, 0.7),
  block_size: int = 5,
  negative_share: float = 0.5,
  n_covariates: int = 3,
  location_slope_max: float = 2.0,
  log_scale_slope_max: float = 1.0,
  noises: tuple[str, ...] = NOISES,
) -> GaussianMixtureDGP:
  """Draw one Gaussian-mixture truth (DGP C).

  The draws, from ``numpy.random.default_rng(seed)`` in this order: the
  margins, the ``d`` factor loadings, the permutation that assigns the
  blocks, the ``d`` block-loading magnitudes and the ``d`` signs.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seed : int
      The truth's seed.
  name : str, default "C"
      The truth's label.
  factor_loadings : tuple of float, default (0.7, 0.95)
      The range of the one-factor loadings.
  block_loadings : tuple of float, default (0.3, 0.7)
      The range of the block loadings' magnitudes.
  block_size : int, default 5
      The target block size; there are ``max(2, ceil(d / block_size))``
      blocks.
  negative_share : float, default 0.5
      The probability of a negative block loading.
  n_covariates : int, default 3
      The covariate dimension.
  location_slope_max, log_scale_slope_max : float
      The margins' slope bounds.
  noises : tuple of str, default NOISES
      The margins' error laws, cycled.

  Returns
  -------
  GaussianMixtureDGP
      The truth.
  """
  if d < 2:
    raise ValueError(f"draw_mixture_dgp: d must be >= 2; got {d}")
  for label, (lo, hi) in (
    ("factor_loadings", factor_loadings),
    ("block_loadings", block_loadings),
  ):
    if not 0.0 <= lo <= hi < 1.0:
      raise ValueError(
        f"draw_mixture_dgp: {label} must satisfy 0 <= lo <= hi < 1; got "
        f"{(lo, hi)}"
      )
  rng = np.random.default_rng(seed)
  margins = draw_margins(
    d,
    rng,
    location_slope_max=location_slope_max,
    log_scale_slope_max=log_scale_slope_max,
    noises=noises,
  )
  factor = rng.uniform(*factor_loadings, size=d)
  n_blocks = min(d, max(2, math.ceil(d / block_size)))
  perm = rng.permutation(d)
  magnitude = rng.uniform(*block_loadings, size=d)
  sign = np.where(rng.uniform(size=d) < negative_share, -1.0, 1.0)
  block_of = np.empty(d, dtype=np.int64)
  for b, members in enumerate(np.array_split(perm, n_blocks)):
    block_of[members] = b
  load = np.zeros((d, n_blocks))
  load[np.arange(d), block_of] = sign * magnitude
  return GaussianMixtureDGP(
    name,
    margins,
    _from_loadings(factor[:, None]),
    _from_loadings(load),
    p=n_covariates,
  )
