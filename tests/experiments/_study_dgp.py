"""A Gaussian truth with exact densities, standing in for the study's DGPs.

It satisfies the runner's ``ConditionalDGP`` protocol: ``Y | x`` is normal
with every pair at correlation ``rho(x1) = rho + 0.3 (x1 - 1/2)`` and every
mean at ``x2 - 1/2``. With ``fixed_x`` it draws no covariates and is the
law at that covariate value, a covariate left out sitting at ``1/2``. Its
test design, :func:`sobol_test_points`, stands in for the DGP module's.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

import torch

_LOG_2PI = math.log(2.0 * math.pi)


def _std_normal_cdf(z: torch.Tensor) -> torch.Tensor:
  return 0.5 * torch.erfc(-z / math.sqrt(2.0))


def _std_normal_icdf(u: torch.Tensor) -> torch.Tensor:
  return math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)


def _gaussian_logpdf(z: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
  """Centered Gaussian log density of rows ``z`` given Cholesky factors."""
  white = cast(
    "torch.Tensor",
    torch.linalg.solve_triangular(chol, z.unsqueeze(-1), upper=False),
  )
  half_logdet = torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(dim=-1)
  quad = white.squeeze(-1).square().sum(dim=-1)
  return -0.5 * (quad + z.shape[-1] * _LOG_2PI) - half_logdet


class GaussianTruth:
  """An equicorrelated Gaussian law whose correlation moves with ``x1``."""

  name = "gauss"

  def __init__(
    self, d: int, rho: float, fixed_x: tuple[float, float] | None
  ) -> None:
    self.d = d
    self.rho = rho
    self.fixed_x = fixed_x
    self.p = 0 if fixed_x is not None else 2

  def _full(self, x: torch.Tensor) -> torch.Tensor:
    if self.fixed_x is None:
      return x
    row = torch.tensor(self.fixed_x, dtype=torch.float64)
    return row.expand(x.shape[0], 2)

  def _law(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean rows and the Cholesky factors of the correlations."""
    full = self._full(x)
    r = (self.rho + 0.3 * (full[:, 0] - 0.5)).reshape(-1, 1, 1)
    eye = torch.eye(self.d, dtype=torch.float64)
    corr = (1.0 - r) * eye + r
    mean = (full[:, 1:2] - 0.5).expand(-1, self.d)
    return mean, cast("torch.Tensor", torch.linalg.cholesky(corr))

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(n, self.p, generator=generator, dtype=torch.float64)

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    z = torch.randn(x.shape[0], self.d, generator=generator, dtype=x.dtype)
    return self.from_normal_scores(z, x)

  def from_normal_scores(
    self, z: torch.Tensor, x: torch.Tensor
  ) -> torch.Tensor:
    """The inverse Rosenblatt map from independent normal scores."""
    mean, chol = self._law(x)
    return mean + (chol @ z.unsqueeze(-1)).squeeze(-1)

  def logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    mean, chol = self._law(x)
    return _gaussian_logpdf(y - mean, chol)

  def margin_cdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    mean, _ = self._law(x)
    return _std_normal_cdf(y - mean)

  def copula_logpdf(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    z = _std_normal_icdf(u)
    _, chol = self._law(x)
    independent = -0.5 * (z.square() + _LOG_2PI).sum(dim=1)
    return _gaussian_logpdf(z, chol) - independent


def draw_dgp(
  kind: str,
  d: int,
  *,
  seed: int,
  rho: float = 0.5,
  fixed_x: Mapping[str, float] | None = None,
) -> GaussianTruth:
  """Draw the Gaussian truth; ``seed`` only perturbs ``rho`` slightly.

  The perturbation makes truths of different replicates differ, so a cell
  keyed on the wrong replicate shows.
  """
  if kind != "gauss":
    raise ValueError(f"kind must be 'gauss'; got {kind!r}")
  shift = 0.05 * math.sin(seed)
  fixed = None
  if fixed_x is not None:
    fixed = (fixed_x.get("x1", 0.5), fixed_x.get("x2", 0.5))
  return GaussianTruth(d, rho + shift, fixed)


def sobol_test_points(
  dgp: GaussianTruth, *, m: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Joint test points from a scrambled Sobol sequence, nested in ``m``.

  The first ``p`` coordinates are the covariates, the next ``d`` the
  response's normal scores, mapped through the inverse Rosenblatt map.
  """
  engine = torch.quasirandom.SobolEngine(
    dgp.p + dgp.d, scramble=True, seed=seed
  )
  q = engine.draw(m, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
  x = q[:, : dgp.p]
  z = math.sqrt(2.0) * torch.erfinv(2.0 * q[:, dgp.p :] - 1.0)
  return x, dgp.from_normal_scores(z, x)
