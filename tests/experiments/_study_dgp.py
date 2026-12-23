"""A Gaussian truth with exact densities, standing in for the study's DGPs.

It satisfies the runner's ``ConditionalDGP`` protocol: ``Y | x`` is normal
with every pair at correlation ``rho(x1) = rho + 0.3 (x1 - 1/2)`` and every
mean at ``x2 - 1/2``. With ``fixed_x1`` it draws no covariates and is the
law at ``x1 = fixed_x1``, ``x2 = 1/2``.
"""

from __future__ import annotations

import math

import torch

_NORMAL = torch.distributions.Normal(
  torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
)


class GaussianTruth:
  """An equicorrelated Gaussian law whose correlation moves with ``x1``."""

  name = "gauss"

  def __init__(self, d: int, rho: float, fixed_x1: float | None) -> None:
    self.d = d
    self.rho = rho
    self.fixed_x1 = fixed_x1
    self.p = 0 if fixed_x1 is not None else 2

  def _full(self, x: torch.Tensor) -> torch.Tensor:
    if self.p:
      return x
    row = torch.tensor([self.fixed_x1, 0.5], dtype=torch.float64)
    return row.expand(x.shape[0], 2)

  def _law(self, x: torch.Tensor) -> torch.distributions.MultivariateNormal:
    full = self._full(x)
    r = (self.rho + 0.3 * (full[:, 0] - 0.5)).reshape(-1, 1, 1)
    eye = torch.eye(self.d, dtype=torch.float64)
    corr = (1.0 - r) * eye + r
    mean = (full[:, 1:2] - 0.5).expand(-1, self.d)
    return torch.distributions.MultivariateNormal(mean, corr)

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(n, self.p, generator=generator, dtype=torch.float64)

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    law = self._law(x)
    z = torch.randn(x.shape[0], self.d, 1, generator=generator, dtype=x.dtype)
    return law.loc + (law.scale_tril @ z).squeeze(-1)

  def logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return self._law(x).log_prob(y)

  def margin_cdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _NORMAL.cdf(y - self._law(x).loc)

  def copula_logpdf(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    z = _NORMAL.icdf(u)
    law = self._law(x)
    centered = torch.distributions.MultivariateNormal(
      torch.zeros_like(law.loc), scale_tril=law.scale_tril
    )
    return centered.log_prob(z) - _NORMAL.log_prob(z).sum(dim=1)


def draw_dgp(
  kind: str,
  d: int,
  *,
  seed: int,
  rho: float = 0.5,
  fixed_x1: float | None = None,
) -> GaussianTruth:
  """Draw the Gaussian truth; ``seed`` only perturbs ``rho`` slightly.

  The perturbation makes truths of different replicates differ, so a cell
  keyed on the wrong replicate shows.
  """
  if kind != "gauss":
    raise ValueError(f"kind must be 'gauss'; got {kind!r}")
  shift = 0.05 * math.sin(seed)
  return GaussianTruth(d, rho + shift, fixed_x1)
