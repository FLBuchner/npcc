"""A Gaussian truth with exact densities, standing in for the study's DGPs.

It satisfies the runner's ``ConditionalDGP`` protocol: ``Y | x`` is normal
with every pair at correlation ``rho(x1) = rho + 0.3 (x1 - 1/2)`` and every
mean at ``x2 - 1/2``. With ``fixed_x`` it draws no covariates and is the
law at that covariate value, a covariate left out sitting at ``1/2``.

:class:`ARSeriesTruth` is the forecasting counterpart: independent Gaussian
AR(1) series sharing one known covariate, the law
:class:`~tests.conftest.ARForecaster` forecasts, so a study fitted with it
is correctly specified at every level.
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
    self.n_uniforms = d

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

  def to_dict(self) -> dict[str, object]:
    return {"d": self.d, "rho": self.rho, "fixed_x": self.fixed_x}

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(n, self.p, generator=generator, dtype=torch.float64)

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    z = torch.randn(x.shape[0], self.d, generator=generator, dtype=x.dtype)
    return self.from_normal_scores(z, x)

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    w = w.clamp(1e-12, 1.0 - 1e-12)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * w - 1.0)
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

  def margin_logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    mean, _ = self._law(x)
    return -0.5 * ((y - mean).square() + _LOG_2PI)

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


class ARSeriesLaw:
  """The one-step laws of :class:`ARSeriesTruth`: normal, independent."""

  def __init__(self, mean: torch.Tensor, sd: float) -> None:
    self.mean = mean
    self.sd = sd

  def margin_cdf(self, y: torch.Tensor) -> torch.Tensor:
    return _std_normal_cdf((y - self.mean) / self.sd)

  def margin_logpdf(self, y: torch.Tensor) -> torch.Tensor:
    z = (y - self.mean) / self.sd
    return -0.5 * (z.square() + _LOG_2PI) - math.log(self.sd)

  def logpdf(self, y: torch.Tensor) -> torch.Tensor:
    return self.margin_logpdf(y).sum(dim=1)

  def copula_logpdf(self, u: torch.Tensor) -> torch.Tensor:
    return torch.zeros(u.shape[0], dtype=u.dtype)


class ARSeriesTruth:
  """``y_{t,j} = phi y_{t-1,j} + beta x_t + sigma e_{t,j}``, ``y_{-1} = 0``.

  The noises are independent across ``j``, so the copula of every one-step
  law is the independence copula. ``x_t`` is standard normal and known one
  step ahead.
  """

  def __init__(self, d: int, phi: float, beta: float, sigma: float) -> None:
    self.d = d
    self.p = 1
    self.phi, self.beta, self.sigma = phi, beta, sigma

  def to_dict(self) -> dict[str, object]:
    return {
      "d": self.d,
      "phi": self.phi,
      "beta": self.beta,
      "sigma": self.sigma,
    }

  def simulate(
    self, n_days: int, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n_days, 1, generator=generator, dtype=torch.float64)
    e = torch.randn(n_days, self.d, generator=generator, dtype=torch.float64)
    y = torch.empty(n_days, self.d, dtype=torch.float64)
    prev = torch.zeros(self.d, dtype=torch.float64)
    for t in range(n_days):
      prev = self.phi * prev + self.beta * x[t, 0] + self.sigma * e[t]
      y[t] = prev
    return y, x

  def one_step_law(self, y: torch.Tensor, x: torch.Tensor) -> ARSeriesLaw:
    previous = torch.cat([torch.zeros(1, self.d, dtype=y.dtype), y[:-1]])
    return ARSeriesLaw(self.phi * previous + self.beta * x[:, :1], self.sigma)


def draw_series(
  kind: str,
  d: int,
  *,
  seed: int,
  phi: float = 0.6,
  beta: float = 0.5,
  sigma: float = 1.0,
) -> ARSeriesTruth:
  """Draw the AR truth; ``seed`` is unused, as the law has no draw."""
  del seed
  if kind != "ar":
    raise ValueError(f"kind must be 'ar'; got {kind!r}")
  return ARSeriesTruth(d, phi, beta, sigma)
