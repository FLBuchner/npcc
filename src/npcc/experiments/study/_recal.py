"""Independence on recalibrated margins: the study's ``recal`` arm.

**Approach.** The copula is the product of ``d`` factors, factor ``j`` the
density of ``U_j`` given the covariates alone::

    c(u | x) = prod_{j=1..d} f_j(u_j | x).

Each factor is a chain factor -- the same backend, response transform,
read-out and settings -- with no copula scores among its features, so the
arm is the independence copula after each margin's transform has been
regressed once more on the covariates. It is one member, fitted on the
transforms the other arms receive; as with a chain, nothing is fitted on its
factors' transforms, so none is cross-fitted.

A chain has no factor for its first variable, which is uniform on the copula
scale; here every variable has one, so the class reuses a chain's surface
and adds the first factor.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import torch
from pyvinecopulib.core import ControlsLike

from npcc.core import RosenblattChaincop
from npcc.core._trim import spread_gaps

__all__ = ["RecalibratedIndependence"]


class RecalibratedIndependence(RosenblattChaincop):
  """``d`` independent factors, each of one copula score on the covariates.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  device : str, torch.device, or None, optional
      Device it evaluates on until it is fitted.

  Notes
  -----
  Its ``order`` is ``1, ..., d`` and has no meaning: no factor conditions
  on another variable.
  """

  def __init__(
    self, d: int, *, device: str | torch.device | None = None
  ) -> None:
    super().__init__(list(range(1, d + 1)), device=device)

  @property
  def is_fitted(self) -> bool:
    """Whether every one of the ``d`` factors has been fitted."""
    return len(self.factors_) == self.d

  def _features(self, u: torch.Tensor, k: int, x: torch.Tensor) -> torch.Tensor:
    """The covariates alone, whatever the factor."""
    return x

  def fit(
    self,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Fit the ``d`` factors, one regression each, on ``x`` alone.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Copula-scale observations, column ``j`` holding variable ``j + 1``.
    controls : ControlsLike, or None, optional
        A chain's controls; see :meth:`RosenblattChaincop.fit`.
    x : array, shape (n, p), or None, optional
        Covariates every factor conditions on.

    Returns
    -------
    RecalibratedIndependence
        ``self``, so the call chains.
    """
    # The chain's fit narrows the controls and fits factors 2, ..., d on x
    # alone; the first variable's factor is added in front.
    super().fit(u, controls, x=x)
    u_t, x_t = self._inputs(u, x)
    u_t = spread_gaps(u_t)
    first = self._new_factor()
    first.fit(u_t[:, self._column(0)], x=x_t)
    self.factors_ = [first, *self.factors_]
    return self

  def factor_pdfs(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Each factor's density at ``u``, for ``j = 1, ..., d``.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points, column ``j`` holding variable ``j + 1``.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (d, n)
        Row ``j`` is ``f_j(u_j | x)`` on the copula scale.
    """
    self._check_fitted()
    u_t, x_t = self._inputs(u, x)
    return torch.stack(
      [factor.pdf(u_t[:, j], x=x_t) for j, factor in enumerate(self.factors_)]
    )

  def rosenblatt(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Each score's factor CDF, the Rosenblatt transform of this copula.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Column ``j`` is ``F_j(u_j | x)``.
    """
    self._check_fitted()
    u_t, x_t = self._inputs(u, x)
    return torch.stack(
      [factor.cdf(u_t[:, j], x=x_t) for j, factor in enumerate(self.factors_)],
      dim=1,
    )

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Each level's factor quantile, kept ``eps`` inside the unit interval.

    Parameters
    ----------
    w : torch.Tensor, shape (n, d)
        Levels in ``(0, 1)``.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Copula-scale points.

    Raises
    ------
    ValueError
        If a factor's quantile is not finite or not in ``[0, 1]``.
    """
    self._check_fitted()
    w_t, x_t = self._inputs(w, x, "w")
    eps = self.controls.eps
    columns: list[torch.Tensor] = []
    for j, factor in enumerate(self.factors_):
      out = factor.icdf(w_t[:, j], x=x_t)
      if not torch.isfinite(out).all() or torch.any((out < 0) | (out > 1)):
        raise ValueError(
          f"factor {j + 1} must return finite quantiles in [0, 1]; got "
          "others. Its transform must map the unit interval."
        )
      columns.append(torch.clamp(out, eps, 1.0 - eps))
    return torch.stack(columns, dim=1)
