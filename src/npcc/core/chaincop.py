"""The chain-rule decomposition of a conditional copula density.

**Approach.** The conditional backend behind one Rosenblatt direction of a
pair copula can condition on several scores at once, so a copula density can
be written down by the chain rule along any variable order ``pi``::

    c(u | x) = prod_{k=2..d} f(u_pi(k) | u_pi(1), ..., u_pi(k-1), x).

There is no factor for ``pi(1)``: on the copula scale ``U_pi(1) | x`` is
uniform, so its density is 1. An order needs ``d - 1`` regressions and no
structure. It is the vine's competitor: both decompose the same conditional
copula, one by conditioning on every earlier score at once, the other pair by
pair along a vine structure.

**One factor is one Rosenblatt direction.** Factor ``k`` is the estimator
:class:`~npcc.core.bicop.RosenblattBicop` builds for a direction: a
:class:`~npcc.core.margin.ConditionalMargin` from
:func:`~npcc.core.registry.create_backend` on the controls' backend, response
transform, quantile-table read-out, ``eps``, device, batch size and backend
settings. Only its features differ, ``[g(u_pi(1)), ..., g(u_pi(k-1)), x]``
rather than ``[g(u), x]``. Every copula argument is prepared as the pair
copula prepares its own: refused at or outside ``{0, 1}`` and clamped ``eps``
inside it, after which the conditioning scores pass through the controls'
``feature_transform`` ``g``. A factor's density is the margin's ``pdf`` on the
copula scale, the response transform's Jacobian included, which is how a
direction is evaluated.

**Pseudo-observations.** A chain is fitted on the margins' probability
integral transforms alone: every factor's response and features are columns
of ``u``, so unlike a vine it computes no pseudo-observation of its own, and
the out-of-fold transforms a distribution fits it on are all it needs.

**Sampling.** An order's density is exact for its own inverse Rosenblatt
transform: :meth:`RosenblattChaincop.inverse_rosenblatt` keeps ``u_pi(1)`` at
its uniform level and reads every later score from its factor's quantile
table, the table its density comes from, given the scores already drawn and
``x``. :meth:`RosenblattChaincop.rosenblatt` is its inverse, each factor's CDF
at the point.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch
from pyvinecopulib.core import ControlsLike
from pyvinecopulib.core.extend import prepare_covariates

from npcc.core._placement import TensorPlacement
from npcc.core._transform import TRANSFORMS
from npcc.core._trim import check_open_unit, spread_gaps
from npcc.core.bicop import _bicop_controls
from npcc.core.controls import FitControlsRosenblattBicop
from npcc.core.margin import ConditionalMargin, QuantileTableConfig
from npcc.core.registry import create_backend

__all__ = ["RosenblattChaincop", "draw_orders"]


def draw_orders(d: int, seeds: Sequence[int]) -> list[list[int]]:
  """Distinct variable orders drawn uniformly, ``min(len(seeds), d!)`` of them.

  Order ``j`` is a uniform permutation drawn from the NumPy generator seeded
  by ``seeds[j - 1]``; where that draw repeats an earlier order, the same
  generator draws again until the order is new. A set of seeds whose first
  draws are already distinct gives exactly those first draws, and every order
  is a function of its own seed and the orders before it. Once all ``d!``
  orders are drawn, the remaining seeds are not used.

  Distinct, because an order drawn twice would weigh twice in an equal-weight
  mixture: at ``d = 3``, five draws from the six orders repeat one with
  probability 0.91.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seeds : sequence of int
      One seed per order wanted.

  Returns
  -------
  list of list of int
      ``min(len(seeds), d!)`` distinct permutations of ``1, ..., d``, as
      1-based variable labels.

  Raises
  ------
  ValueError
      If ``d`` is below 2.
  """
  if d < 2:
    raise ValueError(f"d must be at least 2; got {d}")
  available = math.factorial(d)
  orders: list[list[int]] = []
  taken: set[tuple[int, ...]] = set()
  for seed in seeds[:available]:
    rng = np.random.default_rng(seed)
    order = tuple(int(v) + 1 for v in rng.permutation(d))
    while order in taken:
      order = tuple(int(v) + 1 for v in rng.permutation(d))
    taken.add(order)
    orders.append(list(order))
  return orders


def _chain_controls(
  controls: ControlsLike | None,
) -> FitControlsRosenblattBicop:
  """Narrow the caller's controls, refusing what a chain cannot honor.

  The pair copula's controls are the chain's, read the way the pair copula
  reads them; weights and a Sinkhorn projection are refused rather than
  dropped.
  """
  if getattr(controls, "weights", None) is not None:
    raise TypeError(
      "RosenblattChaincop honors no observation weights, and will not drop "
      "them silently: its factors' backends take none. Drop `weights` from "
      "the controls."
    )
  narrowed = _bicop_controls(controls)
  if narrowed.sinkhorn_iters is not None:
    raise ValueError(
      "RosenblattChaincop must be fitted with sinkhorn_iters=None; got "
      f"{narrowed.sinkhorn_iters}. The Sinkhorn projection corrects a pair "
      "copula's two averaged directions, and a chain factor is one direction."
    )
  return narrowed


class RosenblattChaincop(TensorPlacement):
  """The chain-rule copula density along one variable order.

  The chain-rule counterpart of :class:`~npcc.core.vinecop.RosenblattVinecop`,
  with the same surface: fitted by :meth:`fit` on copula-scale data and
  optional covariates, then evaluated by :meth:`pdf`, :meth:`logpdf`,
  :meth:`loglik`, :meth:`cdf`, :meth:`rosenblatt`,
  :meth:`inverse_rosenblatt` and :meth:`sample`. A
  :class:`~npcc.core.dist.RosenblattDist` hosts either.

  Parameters
  ----------
  order : sequence of int
      The order ``pi``, as 1-based variable labels, the convention of
      pyvinecopulib's orders: ``(1, 2)`` models ``U_2`` given ``U_1``.
  device : str, torch.device, or None, optional
      Device this chain evaluates on until it is fitted. A fit moves it to
      the device its controls name, when they name one.

  Raises
  ------
  ValueError
      If ``order`` is not a permutation of ``1, ..., d`` with ``d >= 2``.

  Notes
  -----
  Public numerical methods accept and return torch tensors.
  """

  supports_covariates: bool = True
  supports_weights: bool = False

  def __init__(
    self,
    order: Sequence[int],
    *,
    device: str | torch.device | None = None,
  ) -> None:
    labels = [int(v) for v in order]
    if len(labels) < 2 or sorted(labels) != list(range(1, len(labels) + 1)):
      raise ValueError(
        f"order must be a permutation of 1, ..., d with d >= 2; got {labels}"
      )
    self._order = labels
    self._set_placement(device)
    self.controls = FitControlsRosenblattBicop(device=self._device)
    self.factors_: list[ConditionalMargin] = []

  @property
  def order(self) -> list[int]:
    """The order ``pi``, as 1-based variable labels."""
    return list(self._order)

  @property
  def d(self) -> int:
    """The number of variables."""
    return len(self._order)

  @property
  def dim(self) -> int:
    """The number of variables, under pyvinecopulib's name."""
    return self.d

  @property
  def var_types(self) -> list[str]:
    """One ``"c"`` per variable: a chain models continuous variables only."""
    return ["c"] * self.d

  @property
  def is_fitted(self) -> bool:
    """Whether every factor has been fitted."""
    return len(self.factors_) == self.d - 1

  def _new_factor(self) -> ConditionalMargin:
    """One unfitted factor, built as a pair copula builds a direction."""
    c = self.controls
    return create_backend(
      c.backend,
      transform=c.transform,
      quantile_table_config=c.quantile_table_config or QuantileTableConfig(),
      eps=c.eps,
      device=self._device,
      batch_size=c.batch_size,
      backend_kwargs=dict(c.backend_kwargs or {}),
      pit_folds=c.pit_folds,
    )

  def _inputs(
    self, u: object, x: object, name: str = "u"
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Place ``u`` and ``x``, check their layouts, and bring ``u`` inside.

    ``u`` takes a pair copula's domain step, :func:`check_open_unit` at the
    controls' ``eps``; ``x`` is placed and checked but never clamped, being
    arbitrary reals. An absent ``x`` becomes the ``(n, 0)`` block the
    features concatenate against.
    """
    u_t = self._prep(u)
    if u_t.ndim != 2 or u_t.shape[1] != self.d:
      raise ValueError(
        f"{name} must have shape (n, {self.d}), one column per variable of "
        f"the order {self._order}; got {tuple(u_t.shape)}"
      )
    u_t = check_open_unit(u_t, self.controls.eps, name)
    n = u_t.shape[0]
    if x is None:
      return u_t, torch.empty((n, 0), dtype=torch.float64, device=self._device)
    x_t = self._prep(x)
    # For the layout and row-alignment check and its message; it returns the
    # placed `x_t` itself.
    prepare_covariates(self, x_t, n)
    return u_t, x_t

  def _column(self, k: int) -> int:
    """The column of ``u`` holding ``u_pi(k + 1)``, ``k`` 0-based."""
    return self._order[k] - 1

  def _features(self, u: torch.Tensor, k: int, x: torch.Tensor) -> torch.Tensor:
    """Factor ``k + 1``'s features, ``[g(u_pi(1)), ..., g(u_pi(k)), x]``.

    ``u`` has already been clamped at ``eps``, so the identity hands the
    regressor the clamped scores themselves, as a pair copula does.
    """
    given = u[:, [self._column(j) for j in range(k)]]
    if self.controls.feature_transform != "identity":
      given = TRANSFORMS[self.controls.feature_transform].forward(given)
    return torch.cat([given, x], dim=1)

  def _check_fitted(self) -> None:
    if not self.is_fitted:
      raise RuntimeError(
        "RosenblattChaincop must be fitted before it is evaluated; call fit."
      )

  def fit(
    self,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Fit the ``d - 1`` factors, one regression each.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Copula-scale observations, column ``j`` holding variable ``j + 1``.
    controls : ControlsLike, or None, optional
        The pair copulas' controls, which configure every factor as they
        configure one Rosenblatt direction; see
        :class:`~npcc.core.controls.FitControlsRosenblattBicop`. ``None``
        uses their defaults on this chain's device.
    x : array, shape (n, p), or None, optional
        Covariates every factor conditions on.

    Returns
    -------
    RosenblattChaincop
        ``self``, so the call chains.

    Raises
    ------
    TypeError
        If ``controls`` carries observation weights, or is not a
        ``ControlsLike``.
    ValueError
        If the controls ask for a Sinkhorn projection or carry a setting a
        pair copula cannot honor, or ``u`` or ``x`` has the wrong layout.

    Notes
    -----
    A row of ``u`` with a missing value is a gap row in every factor: a step
    of a chronological series, which a time-series backend keeps in its
    history and a tabular one refuses.
    """
    narrowed = (
      FitControlsRosenblattBicop(device=self._device)
      if controls is None
      else _chain_controls(controls)
    )
    if narrowed.device is not None:
      self._set_placement(narrowed.device)
    self.controls = narrowed
    u_t, x_t = self._inputs(u, x)
    u_t = spread_gaps(u_t)
    factors: list[ConditionalMargin] = []
    for k in range(1, self.d):
      factor = self._new_factor()
      factor.fit(u_t[:, self._column(k)], x=self._features(u_t, k, x_t))
      factors.append(factor)
    self.factors_ = factors
    return self

  def fitted_logpdf(self) -> torch.Tensor:
    """The copula log-density at each fitted row, out of fold.

    The sum of the factors'
    :meth:`~npcc.core.margin.ConditionalMargin.fitted_logpdf`: each factor's
    density at its own response, read off a backend that did not have it in
    its context. For a chronological backend this is the one-step-ahead log
    density of the copula, every factor's forecast issued from the rows
    before.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` at a gap or warm-up row of
        any factor.

    Raises
    ------
    RuntimeError
        If the chain has not been fitted.
    """
    self._check_fitted()
    return torch.stack([f.fitted_logpdf() for f in self.factors_]).sum(dim=0)

  def factor_pdfs(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Each factor's density at ``u``, for ``k = 2, ..., d``.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points, column ``j`` holding variable ``j + 1``.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (d - 1, n)
        Row ``k - 2`` is ``f(u_pi(k) | u_pi(1), ..., u_pi(k - 1), x)`` on the
        copula scale.

    Raises
    ------
    RuntimeError
        If the chain has not been fitted.
    """
    self._check_fitted()
    u_t, x_t = self._inputs(u, x)
    return torch.stack(
      [
        factor.pdf(u_t[:, self._column(k)], x=self._features(u_t, k, x_t))
        for k, factor in enumerate(self.factors_, start=1)
      ]
    )

  def pdf(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """The copula density, the product of the factors' densities.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n,)
        Density values.
    """
    return self.factor_pdfs(u, x=x).prod(dim=0)

  def logpdf(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """The copula log-density, the sum of the factors' log-densities.

    Summed in log space, as a vine's is, so a density whose product
    underflows still has its logarithm; a factor density of zero gives
    ``-inf``.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n,)
        Log-density values.
    """
    return torch.log(self.factor_pdfs(u, x=x)).sum(dim=0)

  def loglik(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Total log-likelihood ``sum(log c(u | x))`` at ``u``.

    An observation whose log-density is ``nan`` is left out, as a vine's
    ``loglik`` leaves it out.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape ()
        The log-likelihood.
    """
    return torch.nansum(self.logpdf(u, x=x))

  def rosenblatt(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """The order's Rosenblatt transform of ``u`` to independent uniforms.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points, column ``j`` holding variable ``j + 1``.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Column ``pi(1) - 1`` is ``u_pi(1)`` itself; column ``pi(k) - 1`` is
        ``F(u_pi(k) | u_pi(1), ..., u_pi(k - 1), x)``, factor ``k``'s CDF. So
        each column belongs to the variable it transforms, as a vine's does.

    Raises
    ------
    RuntimeError
        If the chain has not been fitted.
    """
    self._check_fitted()
    u_t, x_t = self._inputs(u, x)
    w = torch.empty_like(u_t)
    w[:, self._column(0)] = u_t[:, self._column(0)]
    for k, factor in enumerate(self.factors_, start=1):
      col = self._column(k)
      w[:, col] = factor.cdf(u_t[:, col], x=self._features(u_t, k, x_t))
    return w

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Map independent uniforms to the copula scale along the order.

    The inverse of :meth:`rosenblatt`: ``u_pi(1)`` is its own level, and each
    later score is its factor's conditional quantile at its level, given the
    scores before it and ``x``, kept ``eps`` inside the unit interval, as a
    pair copula keeps an inverse h-function's.

    Parameters
    ----------
    w : torch.Tensor, shape (n, d)
        Levels in ``(0, 1)``, column ``j`` for variable ``j + 1``; prepared as
        a copula argument is.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Copula-scale points, column ``j`` holding variable ``j + 1``.

    Raises
    ------
    RuntimeError
        If the chain has not been fitted.
    ValueError
        If a factor's quantile is not finite or not in ``[0, 1]``.
    """
    self._check_fitted()
    w_t, x_t = self._inputs(w, x, "w")
    eps = self.controls.eps
    u = torch.empty_like(w_t)
    u[:, self._column(0)] = w_t[:, self._column(0)]
    for k, factor in enumerate(self.factors_, start=1):
      col = self._column(k)
      out = factor.icdf(w_t[:, col], x=self._features(u, k, x_t))
      if not torch.isfinite(out).all():
        raise ValueError(
          f"factor {k + 1} of the order {self._order} must return finite "
          f"quantiles; got non-finite values"
        )
      if torch.any((out < 0) | (out > 1)):
        raise ValueError(
          f"factor {k + 1} of the order {self._order} must return quantiles "
          f"in [0, 1]; got others. Its transform must map the unit interval."
        )
      u[:, col] = torch.clamp(out, eps, 1.0 - eps)
    return u

  def sample(
    self,
    n: int,
    *,
    x: torch.Tensor | None = None,
    qrng: bool = False,
    seeds: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """Draw ``n`` points from the order's copula.

    Parameters
    ----------
    n : int
        The number of draws.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per draw.
    qrng : bool, default=False
        Draw quasi-random base uniforms instead of pseudo-random ones.
    seeds : sequence of int, or None, optional
        Seeds of the base uniforms; ``None`` for an unseeded draw.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Copula-scale draws, column ``j`` holding variable ``j + 1``.
    """
    eps = self.controls.eps
    w = self._draw_uniform((n, self.d), qrng=qrng, seeds=seeds or ())
    return self.inverse_rosenblatt(torch.clamp(w, eps, 1.0 - eps), x=x)

  def cdf(
    self,
    u: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
    N: int = 10000,
    qrng: bool = True,
    seeds: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """The copula's distribution function, by Monte Carlo.

    The share of ``N`` draws from :meth:`sample` that ``u`` dominates, as a
    vine's ``cdf`` estimates it.

    Parameters
    ----------
    u : torch.Tensor, shape (m, d)
        Query points.
    x : None, optional
        Must be ``None``: one Monte-Carlo sample cannot serve query rows that
        each condition on a covariate of their own.
    N : int, default=10000
        Number of Monte-Carlo draws.
    qrng : bool, default=True
        Draw them quasi-randomly.
    seeds : sequence of int, or None, optional
        Seeds of the draws.

    Returns
    -------
    torch.Tensor, shape (m,)
        Distribution values in ``[0, 1]``.

    Raises
    ------
    NotImplementedError
        If ``x`` is given.
    """
    if x is not None:
      raise NotImplementedError(
        "RosenblattChaincop.cdf must be called with x=None: the Monte-Carlo "
        "estimate would need a sample per covariate row."
      )
    u_t, _ = self._inputs(u, None)
    draws = self.sample(N, qrng=qrng, seeds=seeds)
    dominated = torch.all(draws[None, :, :] <= u_t[:, None, :], dim=-1)
    return dominated.to(u_t.dtype).mean(dim=1)
