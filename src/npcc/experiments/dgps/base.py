"""The DGP interface, its Sklar composition, and the fixed-covariate variant.

A :class:`ConditionalDGP` is one drawn truth: the joint law of ``Y`` (``d``
variables) given ``X`` (``p`` covariates), with an exact density. Every
tensor crossing it is float64 on the CPU, and ``x`` has shape ``(n, p)``
even when ``p = 0``. A truth is also a map from ``n_uniforms`` independent
uniforms to a draw of ``Y | X = x`` (:meth:`ConditionalDGP.from_uniforms`):
the inverse Rosenblatt transform of the copula, followed by the margins'
quantiles, plus a coordinate that picks a mixture's component. Feeding it
quasi-random points gives the test design of
:func:`~npcc.experiments.dgps.sobol_test_points`.

:class:`CopulaDGP` builds one from :class:`~.margins.LocationScaleMargins`
and a conditional copula by Sklar's theorem,
``f(y | x) = c(F_1(y_1 | x), ..., F_d(y_d | x) | x) prod_j f_j(y_j | x)``.
Its covariates are ``X ~ Unif[0, 1]^p``, ``p = 4`` by default: ``x1`` moves
the margins only, ``x2`` the dependence only, ``x3`` both (the margins'
scale and the dependence), and ``x4`` nothing. The dependence reads the
index ``s_x = (x2 + x3) / 2``.
"""

from __future__ import annotations

import abc
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from npcc.experiments.dgps.margins import (
  LocationScaleMargins,
  as_numpy,
  clip_open,
)

#: The covariates a :class:`CopulaDGP` reads: ``x1``, ``x2`` and ``x3``.
MIN_COVARIATES: int = 3

#: The default covariate dimension: ``x4`` has no effect.
N_COVARIATES: int = 4


@runtime_checkable
class ConditionalDGP(Protocol):
  """One drawn truth: a joint conditional law of ``Y`` given ``X``."""

  name: str
  d: int
  p: int
  n_uniforms: int

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    """Draw ``n`` covariate rows, ``(n, p)``."""
    ...

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw one ``Y`` per row of ``x`` from ``Y | X = x``, ``(n, d)``."""
    ...

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Map uniforms ``(n, n_uniforms)`` to draws of ``Y | X = x``, ``(n, d)``."""
    ...

  def logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact joint log density ``log f(y | x)``, ``(n,)``."""
    ...

  def margin_cdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """True PITs ``F_j(y_j | x)``, ``(n, d)``."""
    ...

  def margin_logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact marginal log densities ``log f_j(y_j | x)``, ``(n, d)``."""
    ...

  def copula_logpdf(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact copula log density ``log c(u | x)``, ``(n,)``."""
    ...

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of every parameter of the truth."""
    ...


def _check(name: str, t: torch.Tensor, cols: int, owner: str) -> np.ndarray:
  if t.ndim != 2 or t.shape[1] != cols:
    raise ValueError(
      f"{owner}: {name} must have shape (n, {cols}); got {tuple(t.shape)}"
    )
  return as_numpy(t)


class CopulaDGP(abc.ABC):
  """Margins and a conditional copula, composed by Sklar's theorem.

  Parameters
  ----------
  name : str
      The truth's label.
  margins : LocationScaleMargins
      The ``d`` true margins.
  p : int, default N_COVARIATES
      The covariate dimension, at least :data:`MIN_COVARIATES`.
  extra_uniforms : int, default 0
      Uniforms per draw beyond the copula's ``d``: 1 for a mixture's
      component pick.
  """

  def __init__(
    self,
    name: str,
    margins: LocationScaleMargins,
    p: int = N_COVARIATES,
    extra_uniforms: int = 0,
  ) -> None:
    if p < MIN_COVARIATES:
      raise ValueError(
        f"{type(self).__name__} reads x1, x2 and x3, so p must be >= "
        f"{MIN_COVARIATES}; got {p}"
      )
    self.name = name
    self.margins = margins
    self.d = margins.d
    self.p = p
    self.n_uniforms: int = self.d + extra_uniforms

  @abc.abstractmethod
  def _copula_logpdf(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``log c(u | x)``, ``(n,)``, for ``u`` in the open unit cube."""

  @abc.abstractmethod
  def _copula_from_uniforms(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Copula-scale draws from uniforms ``w``, ``(n, n_uniforms)``."""

  @abc.abstractmethod
  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of every parameter of the truth."""

  def _uniforms(self, n: int, generator: torch.Generator) -> np.ndarray:
    w = torch.rand(
      (n, self.n_uniforms), generator=generator, dtype=torch.float64
    )
    # torch.rand is in [0, 1); 0 would be an infinite quantile.
    return clip_open(w.numpy())

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    """Draw ``n`` covariate rows, ``X ~ Unif[0, 1]^p``.

    Parameters
    ----------
    n : int
        The number of rows.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    torch.Tensor
        ``(n, p)``.
    """
    return torch.rand((n, self.p), generator=generator, dtype=torch.float64)

  def copula_sample(
    self, x: torch.Tensor, generator: torch.Generator
  ) -> torch.Tensor:
    """Draw one copula-scale ``U`` per row of ``x`` from ``C(. | x)``.

    Parameters
    ----------
    x : torch.Tensor
        Covariates, ``(n, p)``.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    torch.Tensor
        ``(n, d)``, in the open unit cube.
    """
    xn = _check("x", x, self.p, type(self).__name__)
    w = self._uniforms(xn.shape[0], generator)
    return torch.from_numpy(clip_open(self._copula_from_uniforms(w, xn)))

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Map independent uniforms to draws of ``Y | X = x``.

    Columns ``0..d-1`` of ``w`` go through the copula's inverse Rosenblatt
    transform and then the margins' quantiles; a mixture reads its component
    from the remaining column.

    Parameters
    ----------
    w : torch.Tensor
        Uniforms, ``(n, n_uniforms)``; clipped into the open unit interval.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    owner = type(self).__name__
    wn = clip_open(_check("w", w, self.n_uniforms, owner))
    xn = _check("x", x, self.p, owner)
    u = clip_open(self._copula_from_uniforms(wn, xn))
    return torch.from_numpy(self.margins.ppf(u, xn))

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw one ``Y`` per row of ``x`` from ``Y | X = x``.

    Parameters
    ----------
    x : torch.Tensor
        Covariates, ``(n, p)``.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    xn = _check("x", x, self.p, type(self).__name__)
    w = self._uniforms(xn.shape[0], generator)
    u = clip_open(self._copula_from_uniforms(w, xn))
    return torch.from_numpy(self.margins.ppf(u, xn))

  def margin_cdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """True PITs ``F_j(y_j | x)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``, in the open unit cube.
    """
    owner = type(self).__name__
    yn = _check("y", y, self.d, owner)
    xn = _check("x", x, self.p, owner)
    return torch.from_numpy(self.margins.cdf(yn, xn))

  def margin_logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact marginal log densities ``log f_j(y_j | x)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    owner = type(self).__name__
    yn = _check("y", y, self.d, owner)
    xn = _check("x", x, self.p, owner)
    return torch.from_numpy(self.margins.logpdf(yn, xn))

  def copula_logpdf(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact copula log density ``log c(u | x)``.

    Parameters
    ----------
    u : torch.Tensor
        Copula-scale points, ``(n, d)``, in the open unit cube.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n,)``.
    """
    owner = type(self).__name__
    un = _check("u", u, self.d, owner)
    xn = _check("x", x, self.p, owner)
    if un.size and (float(un.min()) <= 0.0 or float(un.max()) >= 1.0):
      raise ValueError(
        f"{owner}: u must lie in the open unit cube; got the range "
        f"[{float(un.min())}, {float(un.max())}]"
      )
    return torch.from_numpy(self._copula_logpdf(un, xn))

  def logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact joint log density ``log f(y | x)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n,)``.
    """
    owner = type(self).__name__
    yn = _check("y", y, self.d, owner)
    xn = _check("x", x, self.p, owner)
    u = self.margins.cdf(yn, xn)
    marg = self.margins.logpdf(yn, xn).sum(axis=1)
    return torch.from_numpy(self._copula_logpdf(u, xn) + marg)


class FixedCovariateDGP:
  """A :class:`CopulaDGP` at one fixed covariate value: ``p = 0``.

  This is the unconditional setting: ``Y`` has the law ``Y | X = x0`` and
  carries no covariate, so every ``x`` argument has shape ``(n, 0)``.

  Parameters
  ----------
  base : CopulaDGP
      The conditional truth.
  x0 : tuple of float
      The fixed covariate value, ``base.p`` entries.
  """

  def __init__(self, base: CopulaDGP, x0: tuple[float, ...]) -> None:
    if len(x0) != base.p:
      raise ValueError(
        f"FixedCovariateDGP: x0 must have {base.p} entries; got {len(x0)}"
      )
    self.base = base
    self.x0 = x0
    self.name = base.name
    self.d = base.d
    self.p = 0
    self.n_uniforms: int = base.n_uniforms

  def _expand(self, x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or x.shape[1] != 0:
      raise ValueError(
        f"FixedCovariateDGP: x must have shape (n, 0); got {tuple(x.shape)}"
      )
    row = torch.tensor(self.x0, dtype=torch.float64)
    return row.expand(x.shape[0], -1).contiguous()

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of the truth.

    Returns
    -------
    dict
        The conditional truth's record and the fixed covariate value.
    """
    return {"base": self.base.to_dict(), "x0": list(self.x0)}

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    """An empty ``(n, 0)`` covariate matrix.

    Parameters
    ----------
    n : int
        The number of rows.
    generator : torch.Generator
        Unused: there is nothing to draw.

    Returns
    -------
    torch.Tensor
        ``(n, 0)``.
    """
    return torch.empty((n, 0), dtype=torch.float64)

  def sample(self, x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw one ``Y`` per row of ``x`` from ``Y | X = x0``.

    Parameters
    ----------
    x : torch.Tensor
        ``(n, 0)``.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    return self.base.sample(self._expand(x), generator)

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Map independent uniforms to draws of ``Y | X = x0``.

    Parameters
    ----------
    w : torch.Tensor
        Uniforms, ``(n, n_uniforms)``.
    x : torch.Tensor
        ``(n, 0)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    return self.base.from_uniforms(w, self._expand(x))

  def copula_sample(
    self, x: torch.Tensor, generator: torch.Generator
  ) -> torch.Tensor:
    """Draw one copula-scale ``U`` per row of ``x`` from ``C(. | x0)``.

    Parameters
    ----------
    x : torch.Tensor
        ``(n, 0)``.
    generator : torch.Generator
        The source of randomness.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    return self.base.copula_sample(self._expand(x), generator)

  def logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact log density ``log f(y | x0)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        ``(n, 0)``.

    Returns
    -------
    torch.Tensor
        ``(n,)``.
    """
    return self.base.logpdf(y, self._expand(x))

  def margin_cdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """True PITs ``F_j(y_j | x0)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        ``(n, 0)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    return self.base.margin_cdf(y, self._expand(x))

  def margin_logpdf(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact marginal log densities ``log f_j(y_j | x0)``.

    Parameters
    ----------
    y : torch.Tensor
        Observations, ``(n, d)``.
    x : torch.Tensor
        ``(n, 0)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``.
    """
    return self.base.margin_logpdf(y, self._expand(x))

  def copula_logpdf(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact copula log density ``log c(u | x0)``.

    Parameters
    ----------
    u : torch.Tensor
        Copula-scale points, ``(n, d)``.
    x : torch.Tensor
        ``(n, 0)``.

    Returns
    -------
    torch.Tensor
        ``(n,)``.
    """
    return self.base.copula_logpdf(u, self._expand(x))
