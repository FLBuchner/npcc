"""Conditional margins read off predicted quantile tables.

A conditional margin represents the distribution of a univariate response
``Y`` given an optional feature matrix ``X``. It implements pyvinecopulib's
:class:`MarginBase` contract and adds the Cartesian-grid evaluation methods
NPCC pair copulas use.

By default, backends describe ``Y | X`` through the
conditional quantiles

    Q(alpha_k | x),   alpha_k = Phi(t_k),   t_k equally spaced on [-L, L],

of the modeled response. A fixed-grid backend supplies its own probability
levels. The margin -- density, distribution function and
quantile function -- is read off that table. How it is read, and how its tails
are closed, is described in :mod:`npcc.core._quantile_table`.

Concrete backends implement two hooks: ``_fit_model``, to train on the
transformed targets, and ``_predict_quantiles``, to predict the table for a
chunk of conditioning rows. Table prediction is chunked over conditioning rows,
and grid evaluation predicts at most once per conditioning row.

All public numerical inputs and outputs are torch tensors.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import pairwise
from typing import NoReturn, Self, TypedDict, cast

import numpy as np
import torch
from pyvinecopulib.core import MarginBase
from pyvinecopulib.core.extend import prepare_covariates

from npcc.core._crossfit import PIT_FOLDS, check_pit_folds, fold_assignment
from npcc.core._placement import TensorPlacement, default_batch_size
from npcc.core._quantile_table import QuantileTable, normal_scores
from npcc.core._transform import Transform, normal_cdf, resolve_transform

#: Number of points the auxiliary feature of an unconditional fit is averaged
#: over at prediction; see :class:`ConditionalMargin`.
AUXILIARY_NODES = 5


def auxiliary_nodes(
  *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
  """The points the auxiliary feature is averaged over at prediction.

  The ``K`` quantiles ``Phi^{-1}((k - 1/2) / K)`` of ``N(0, 1)``, the
  auxiliary feature's law, with ``K`` = :data:`AUXILIARY_NODES`: an
  equal-weight quadrature of that law, symmetric about its median.

  Parameters
  ----------
  dtype : torch.dtype
      Floating dtype of the result.
  device : torch.device
      Device of the result.

  Returns
  -------
  torch.Tensor
      The nodes, ascending, shape ``(AUXILIARY_NODES,)``.
  """
  levels = (
    torch.arange(AUXILIARY_NODES, dtype=torch.float64) + 0.5
  ) / AUXILIARY_NODES
  nodes = cast("torch.Tensor", torch.special.ndtri(levels))
  return nodes.to(dtype=dtype, device=device)


#: How far a requested native level may lie from the native level it keeps.
#: The native grids in use are 0.01 or more apart, so none is ambiguous.
NATIVE_LEVEL_TOLERANCE: float = 1e-6


@dataclass(frozen=True)
class QuantileTableConfig:
  """Configuration for the quantile-table reconstruction.

  Attributes
  ----------
  n_quantiles
    Number of probability levels. They are ``Phi(t)`` for ``t`` equally spaced
    on ``[-normal_limit, normal_limit]``, so they crowd into the tails.
  normal_limit
    Outermost normal score of the levels; ``Phi(-normal_limit)`` of mass lies
    beyond the table on each side. The default is pyvinecopulib's normal-grid
    limit.
  smoothing
    Bandwidth, in normal-score units at the median, of the smoother the
    predicted table is fitted with (see :mod:`npcc.core._quantile_table`);
    ``0`` turns smoothing off. The default suits every backend: it removes
    most of the level-to-level noise of a per-level model and barely changes
    a joint model's table.
  min_slope
    Floor on every quantile slope, as a fraction of the row's mean slope. It
    bounds the density a crossed or tied pair of quantiles can produce.
  native_levels
    The probability levels to keep from a backend's native quantile grid --
    the fixed levels of a forecaster's quantile head, such as TimesFM's nine
    (0.1 to 0.9), Timestral's 21 or TS-ICL's 99 (0.01 to 0.99). The model is
    still called once on its whole grid, and the table is read from the kept
    columns alone, so backends with different heads can be compared on one
    grid. Each level must equal a native level to within ``1e-6``; there are
    at least two, strictly increasing inside ``(0, 1)``. ``None`` keeps every
    native level. A backend without a native head -- TabPFN, TabICL, Nori --
    refuses any other value: its levels are the normal grid set by
    ``n_quantiles`` and ``normal_limit``.
  """

  n_quantiles: int = 21
  normal_limit: float = 3.25
  smoothing: float = 0.65
  min_slope: float = 0.2
  native_levels: tuple[float, ...] | None = None

  def __post_init__(self) -> None:
    """Validate the quantile-table configuration."""
    if self.native_levels is not None:
      levels = tuple(float(level) for level in self.native_levels)
      # Stored as a tuple of floats, so the caches keyed on this
      # configuration compare a subset by value whatever sequence it came in.
      object.__setattr__(self, "native_levels", levels)
      if len(levels) < 2:
        raise ValueError(
          f"native_levels must hold at least two levels; got {levels}"
        )
      if not all(0.0 < level < 1.0 for level in levels) or any(
        upper <= lower for lower, upper in pairwise(levels)
      ):
        raise ValueError(
          "native_levels must be strictly increasing inside (0, 1); "
          f"got {levels}"
        )

    if self.n_quantiles < 5:
      raise ValueError(
        f"n_quantiles must be at least 5; got {self.n_quantiles}"
      )

    # Beyond about 8, 1 - Phi(normal_limit) rounds to 0 in float64 and the
    # outermost level becomes 1.
    if not 0.0 < self.normal_limit <= 6.0:
      raise ValueError(
        f"normal_limit must lie in (0, 6]; got {self.normal_limit}"
      )

    # A bool is an int and would read as a bandwidth of 0 or 1; None or a
    # string would fail inside the comparison with a TypeError that names
    # neither the setting nor the fix. An infinite bandwidth would multiply
    # the penalty's zeros into NaNs.
    if (
      isinstance(self.smoothing, bool)
      or not isinstance(self.smoothing, (int, float))
      or not 0.0 <= self.smoothing < math.inf
    ):
      raise ValueError(
        "smoothing must be a finite nonnegative number; "
        f"got {self.smoothing!r}. "
        "Every backend reads its table with the same smoother: leave it at "
        "its default or pass a bandwidth in normal-score units."
      )

    if not 0.0 <= self.min_slope < 1.0:
      raise ValueError(f"min_slope must lie in [0, 1); got {self.min_slope}")

  def normal_scores(
    self,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
  ) -> torch.Tensor:
    """Return the normal scores ``t`` of the probability levels.

    Parameters
    ----------
    device : str or torch.device, optional
        Device of the result.
    dtype : torch.dtype, default=torch.float64
        Dtype of the result.

    Returns
    -------
    torch.Tensor
        Equally spaced scores on ``[-normal_limit, normal_limit]``, shape
        ``(n_quantiles,)``.
    """
    return normal_scores(
      self.n_quantiles, self.normal_limit, device=device, dtype=dtype
    )

  def alphas(
    self,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float64,
  ) -> torch.Tensor:
    """Return the probability levels a backend predicts quantiles at.

    Parameters
    ----------
    device : str or torch.device, optional
        Device of the result.
    dtype : torch.dtype, default=torch.float64
        Dtype of the result.

    Returns
    -------
    torch.Tensor
        ``Phi`` of :meth:`normal_scores`, ascending, shape ``(n_quantiles,)``.
    """
    return normal_cdf(self.normal_scores(device=device, dtype=dtype))


class MarginOptions(TypedDict, total=False):
  """The construction arguments a backend forwards to its base class.

  A backend whose model settings are named parameters takes these as
  ``**margin: Unpack[MarginOptions]`` and passes them on untouched, so the
  defaults are :class:`ConditionalMargin`'s alone. One that forwards its model
  settings as ``**kwargs`` cannot take both, and names these instead.
  """

  transform: Transform
  quantile_table_config: QuantileTableConfig | None
  eps: float
  device: str | torch.device | None
  batch_size: int | None
  pit_folds: int
  noise_feature_seed: int | None


def _read(
  table: QuantileTable, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """The CDF and log density of one table row per response."""
  values = y.unsqueeze(1)
  return table.cdf(values).squeeze(1), table.pdf(values).squeeze(1).log()


class ConditionalMargin(TensorPlacement, MarginBase[torch.Tensor], ABC):
  """Abstract backend-powered conditional continuous margin.

  Concrete backends implement :meth:`_fit_model` and
  :meth:`_predict_quantiles`; everything else is read off the predicted table.

  Parameters
  ----------
  transform
    Transformation applied to the response before fitting. ``"identity"``
    is appropriate for original-scale margins on the real line, and ``"log"``
    for nonnegative ones. ``"logit"`` and ``"probit"`` map values from
    ``(0, 1)`` to the real line and are appropriate for copula-scale data. The
    transform fixes the margin's :attr:`support`. An unknown name is refused
    here, at construction.
  quantile_table_config
    Quantile-table reconstruction configuration. If omitted, the defaults of
    :class:`QuantileTableConfig`.
  eps
    Distance used when clipping values away from the boundaries of ``(0, 1)``
    before applying the logit or probit transform.
  device
    Device used for fitting, inference and sampling. If omitted, CUDA is
    selected when available and CPU otherwise.
  batch_size
      Default inference chunk size. If omitted, 400 is used on CPU and 2000 on
      CUDA.
  pit_folds
      Number of folds :meth:`fitted_cdf` cross-fits over. ``1`` reads every
      fitted row off the model fitted on all of them, its own response
      included. Each fold's model is fitted on about ``(pit_folds - 1) /
      pit_folds`` of the rows, which must lie in the backend's documented
      sample-size range as well as ``n`` does.
  noise_feature_seed
      Seed of the auxiliary feature an unconditional fit conditions on, or
      ``None`` for no auxiliary feature. It matters only when :meth:`fit` is
      given no ``x``, and a backend that :attr:`requires_features` refuses
      such a fit unless it is set.

  Notes
  -----
  **Unconditional margins.** A margin fitted without ``x`` estimates ``F_Y``.
  A tabular in-context learner cannot be fitted on no feature, nor on a
  constant one, which it drops, and is left with none. Such a backend
  declares :attr:`requires_features`, and is then fitted on one auxiliary
  feature: ``xi_1, ..., xi_n`` drawn independently and identically from
  ``N(0, 1)``, independently of the responses, by a CPU generator seeded with
  :attr:`noise_feature_seed`. Since ``xi`` is independent of ``Y``,
  ``F_{Y | xi} = F_Y`` for every ``xi``, so the feature leaves the estimand
  unchanged: the backend is handed an uninformative input it needs, not a
  conditioning variable. A fitted backend's answer still varies with the
  ``xi`` it is read at, so every prediction averages it out: the quantile
  function is the mean of the backend's quantile functions at the
  :data:`AUXILIARY_NODES` points ``xi_k = Phi^{-1}((k - 1/2) / K)``,
  ``k = 1, ..., K``, which is again a quantile function. Such a margin is
  evaluated without ``x``, and refuses one. The feature is a function of
  ``n`` and the seed alone, so the fit is as deterministic as the backend
  is. A backend that does not require features is fitted on a constant
  column instead, unless the seed is set.
  """

  supports_covariates: bool = True
  supports_weights: bool = False
  supports_controls: bool = False
  #: Whether a fit row may have a missing response: a gap that a chronological
  #: backend keeps in its series to preserve the spacing of its windows. It
  #: mirrors the registry's ``supports_missing_history``.
  supports_missing_history: bool = False
  #: Whether the backend needs a feature that varies across fit rows. One
  #: that does refuses an unconditional fit unless
  #: :attr:`noise_feature_seed` is set; see the class's notes.
  requires_features: bool = False
  #: Whether the last fit drew the auxiliary feature, which every prediction
  #: then averages out.
  _auxiliary: bool = False

  transform: Transform
  quantile_table_config: QuantileTableConfig
  eps: float
  batch_size: int
  pit_folds: int
  noise_feature_seed: int | None
  _device: torch.device
  _fitted: bool
  #: What the last fit saw: the conditioning rows, the responses, their
  #: transforms and the features the backend was fitted on, which
  #: :meth:`fitted_cdf` cross-fits over. The features are the conditioning
  #: rows themselves unless the fit was unconditional and drew the auxiliary
  #: feature.
  _fit_rows: (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
  ) = None
  #: :meth:`fitted_cdf`'s and :meth:`fitted_logpdf`'s answers, computed
  #: together once per fit, with the fold count, ``eps`` and configuration
  #: they were computed under.
  _fitted_values: (
    tuple[int, float, QuantileTableConfig, torch.Tensor, torch.Tensor] | None
  ) = None
  #: The last table predicted, with what it was predicted from: the rows, the
  #: chunk size, the configuration and ``eps`` it was built with, and whether
  #: inference mode was on.
  _last_table: (
    tuple[torch.Tensor, int, QuantileTableConfig, float, bool, QuantileTable]
    | None
  ) = None

  def __init__(
    self,
    *,
    transform: Transform = "logit",
    quantile_table_config: QuantileTableConfig | None = None,
    eps: float = 1e-6,
    device: str | torch.device | None = None,
    batch_size: int | None = None,
    pit_folds: int = PIT_FOLDS,
    noise_feature_seed: int | None = None,
  ) -> None:
    if not 0.0 < eps < 0.5:
      raise ValueError("eps must lie strictly between 0 and 0.5.")

    check_pit_folds(pit_folds)
    self.pit_folds = pit_folds
    if noise_feature_seed is not None and (
      type(noise_feature_seed) is not int or noise_feature_seed < 0
    ):
      raise ValueError(
        "noise_feature_seed must be a nonnegative integer or None; got "
        f"{noise_feature_seed!r}"
      )
    self.noise_feature_seed = noise_feature_seed

    self._response_transform = resolve_transform(transform)
    self.transform = transform
    self.quantile_table_config = quantile_table_config or QuantileTableConfig()
    self.eps = eps
    self._set_placement(device)

    if batch_size is not None and batch_size <= 0:
      raise ValueError("batch_size must be positive.")
    self.batch_size = batch_size or default_batch_size(self._device)

    self._fitted = False

  @property
  def is_fitted(self) -> bool:
    """Whether this margin has been fitted."""
    return self._fitted

  @property
  def support(self) -> tuple[float, float]:
    """Closed bounds of the response's support, as ``(lo, hi)``.

    The transform's: ``(0, 1)`` for logit and probit, ``(0, inf)`` for log and
    the real line for identity.

    Returns
    -------
    tuple of float
        The bounds, infinite where the support is unbounded.
    """
    return self._response_transform.support

  @property
  def family_name(self) -> str:
    """Name shown in margin summaries."""
    return type(self).__name__

  @property
  def n_parameters(self) -> float:
    """Zero -- these backends estimate no free parameters in this sense.

    A distributional-regression backend has no well-defined count of freely
    estimated parameters: a pretrained in-context learner does not estimate
    any at fit time at all, since its fit only stores the context it
    conditions on. ``MarginBase`` derives its information criteria from this
    number, so rather than let it silently stand for one, :meth:`aic`,
    :meth:`bic` and :meth:`aicc` are refused below.

    Returns
    -------
    float
        Always ``0.0``. Read as "not a parameter count", not as "unpenalized".
    """
    return 0.0

  def _refuse_criterion(self, name: str) -> NoReturn:
    """Raise, naming the criterion and why this margin has none."""
    raise NotImplementedError(
      f"{type(self).__name__} has no well-defined free-parameter count, so "
      f"{name} would penalize the fit by zero and rank every backend by "
      "log-likelihood alone. Compare backends on held-out log-likelihood "
      "instead."
    )

  def aic(self, y: torch.Tensor | None = None, /) -> float:
    """Refuse: see :attr:`n_parameters`."""
    del y
    self._refuse_criterion("aic")

  def bic(self, y: torch.Tensor | None = None, /) -> float:
    """Refuse: see :attr:`n_parameters`."""
    del y
    self._refuse_criterion("bic")

  def aicc(self, y: torch.Tensor | None = None, /) -> float:
    """Refuse: see :attr:`n_parameters`."""
    del y
    self._refuse_criterion("aicc")

  def _resolve_batch_size(self, batch_size: int | None) -> int:
    """Resolve and validate a method-level batch-size override."""
    effective = self.batch_size if batch_size is None else batch_size

    if effective <= 0:
      raise ValueError("batch_size must be positive.")

    return effective

  def _check_fitted(self) -> None:
    """Raise if the margin has not been fitted."""
    if not self._fitted:
      raise RuntimeError("The model is not fitted.")

  def _conditioning(
    self,
    values: torch.Tensor,
    x: torch.Tensor | None,
  ) -> torch.Tensor:
    """Place conditioning features and check they are row-aligned.

    An absent ``x`` becomes a single column of zeros rather than a zero-width
    one: the inner regressors are third-party estimators that require at least
    one feature. It is the row every unconditional prediction is read at:
    the constant the backend was fitted on, or, when the fit drew the
    auxiliary feature, a placeholder each prediction replaces by the nodes
    it averages over; see the class's notes.

    The layout is upstream's:
    :func:`pyvinecopulib.core.extend.prepare_covariates` performs the check
    and ``(n,)`` is refused, so every entry point on this margin agrees with
    the ones it inherits.
    """
    n = values.shape[0]

    if x is None:
      return torch.zeros(
        (n, 1),
        dtype=torch.float64,
        device=self._device,
      )

    x_t = self._prep(x)

    prepare_covariates(self, x_t, n)

    return x_t

  def _grid_covariates(self, x: torch.Tensor) -> torch.Tensor:
    """Place the conditioning rows of a Cartesian-grid query, and check them.

    The grid methods take ``(n, p)`` like every other entry point, so this
    refuses ``(n,)`` for the reason
    :func:`pyvinecopulib.core.extend.prepare_covariates` does -- it says
    nothing about which axis is which. These methods accept ``p > 1``, so the
    check here is the general one rather than anything single-covariate.

    Placement is the other half. These methods reach the backend without
    passing through ``_prep``, so before this a NumPy ``x`` raised from inside
    the alpha grid rather than at the boundary, and a float32 one drove that
    grid at float32.

    Parameters
    ----------
    x : torch.Tensor
        Conditioning rows, shape ``(n, p)``.

    Returns
    -------
    torch.Tensor
        The same rows, ``float64`` on this margin's device.

    Raises
    ------
    ValueError
        If ``x`` is not two-dimensional, or the margin was fitted without
        covariates, on the auxiliary feature.
    """
    self._refuse_unconditional_x(x)
    x_t = self._prep(x)

    if x_t.ndim != 2:
      raise ValueError(
        f"x must have shape (n, p), with one row per observation; "
        f"got {tuple(x_t.shape)}"
      )

    return x_t

  def _transform_y(self, y: torch.Tensor) -> torch.Tensor:
    """Transform responses to the backend's modeled scale."""
    g = self._response_transform
    return g.forward(g.clip(y, self.eps))

  def fit(
    self,
    y: torch.Tensor,
    /,
    controls: object | None = None,
    *,
    var_type: str | None = None,
    support: tuple[float | None, float | None] | None = None,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Fit the backend to responses and optional conditioning features.

    ``controls`` is not accepted -- this margin is configured entirely at
    construction, which is what :attr:`supports_controls` ``False`` declares.
    ``var_type`` and ``support`` are *declarations* a caller makes about the
    variable rather than configuration, and this margin honors only the
    continuous case :attr:`var_type` reports, on the support :attr:`support`
    reports -- which its transform fixes. Each is refused rather than dropped,
    so a caller who declares an atom or another bound is told instead of being
    handed a fit that quietly ignored it.

    Observation weights no longer reach a margin through this signature; they
    ride in ``controls``, and upstream refuses them against
    :attr:`supports_weights` before the call.
    """
    if controls is not None:
      raise ValueError(
        f"{type(self).__name__} declares `supports_controls = False`, so it "
        "is configured at construction and takes no `controls`; pass the "
        "backend settings to the constructor instead."
      )

    if var_type is not None and var_type != "c":
      raise ValueError(
        f"{type(self).__name__} must model continuous variables; got "
        f"var_type={var_type!r}. Its backends estimate a conditional density, "
        "not an atom's probability; use a Kde1d margin for a discrete or "
        "zero-inflated variable."
      )

    if support is not None and not self._honors(support):
      raise ValueError(
        f"{type(self).__name__} with transform={self.transform!r} must model "
        f"variables on {self.support}; got support={support!r}. The transform "
        "fixes the support: 'logit' or 'probit' for (0, 1), 'log' for "
        "(0, inf), 'identity' for the real line. Use a Kde1d margin for any "
        "other bound."
      )

    y_t = self._prep(y).reshape(-1)
    self._response_transform.check_fit(y_t, type(self).__name__)
    n_missing = int(y_t.isnan().sum())
    if n_missing and not self.supports_missing_history:
      raise ValueError(
        f"{type(self).__name__} must be fitted on observed responses; got "
        f"{n_missing} of {y_t.numel()} missing. Only a chronological backend "
        "keeps a gap row in its history; drop the row for this one."
      )

    x_t = self._conditioning(y_t, x=x)
    features = x_t if x is not None else self._unconditional_features(y_t)
    z_t = self._transform_y(y_t)
    # Checked here as well as at every read-out, so a subset this backend
    # cannot read is refused before its model is fitted.
    if self.quantile_table_config.native_levels is not None:
      self._native_subset(self._native_levels(z_t))

    self._fitted = False
    self._auxiliary = x is None and self.noise_feature_seed is not None
    self._last_table = None
    self._fit_rows = None
    self._fitted_values = None
    self._fit_model(features, z_t)
    self._nobs = y_t.shape[0]
    # Copies, so a caller who edits its tensors in place after the fit cannot
    # change what the folds are refitted on.
    self._fit_rows = (x_t.clone(), y_t.clone(), z_t, features.clone())
    self._fitted = True

    return self

  def _unconditional_features(self, y: torch.Tensor) -> torch.Tensor:
    """The features of an unconditional fit; see the class's notes.

    The auxiliary feature is drawn on the CPU and then moved, so the same seed
    gives the same column on every device.
    """
    n = y.shape[0]
    seed = self.noise_feature_seed
    if seed is None:
      if self.requires_features:
        raise ValueError(
          f"{type(self).__name__} must be fitted on a feature that varies "
          "across rows; got no x. Its backend drops a constant feature and "
          "cannot be fitted on none. Set noise_feature_seed to fit an "
          "unconditional margin on an auxiliary N(0, 1) feature drawn "
          "independently of the responses, or pass x."
        )
      return torch.zeros((n, 1), dtype=torch.float64, device=self._device)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((n, 1), generator=generator, dtype=torch.float64).to(
      self._device
    )

  def fitted_cdf(self) -> torch.Tensor:
    """The CDF of each fitted row at its own response, out of fold.

    These are the pseudo-observations of the fitted rows: the probability
    integral transforms a copula fitted on top of this margin is estimated
    from. Row ``i``'s value is ``F(y_i | x_i)`` read off a model whose context
    did not contain ``y_i``. A model that has seen a response places it
    better than it places a new one, so in-sample transforms crowd towards
    ``0.5``, and the copula would be fitted on transforms less dispersed than
    any it is evaluated on.

    **Cross-fitting.** The rows are split into :attr:`pit_folds` folds, and
    each fold is read off the backend fitted on the other folds. Each fold's
    backend is fitted on a copy of this margin, so the margin's own model, and
    every other method, is the one :meth:`fit` produced. The folds are a
    uniformly random partition into near-equal parts, drawn from a generator
    with a fixed seed, so the same rows always split the same way; rows equal
    in both features and response share a fold, since a duplicate in another
    fold would put the response in the context after all. With
    :attr:`pit_folds` ``1`` every row is read off the model fitted on all of
    them: the in-sample transforms, equal to ``cdf(y, x=x)`` at the fitted
    rows. With fewer distinct rows than :attr:`pit_folds` there is one fold
    per distinct row, and with fewer than two there is no fold to hold out,
    and the result is ``nan``.

    A fold's backend is fitted on about ``(pit_folds - 1) / pit_folds`` of the
    ``n`` rows, so that is the sample size that must lie in the backend's
    documented range: a backend documented from 300 rows needs ``n >= 375``
    at five folds.

    The result is computed once per fit, fold count, ``eps`` and
    configuration, and a copy is returned. It is not kept when computed under
    :func:`torch.inference_mode`, whose tensors autograd refuses to save.

    A backend whose context is a row's own past rather than the fitted rows
    overrides this, reading each row off its past alone.

    Returns
    -------
    torch.Tensor, shape (n,)
        One probability per fitted row, in fit order, on this margin's device
        and dtype; ``nan`` where none is available.

    Raises
    ------
    RuntimeError
        If the margin has not been fitted.
    """
    return self._out_of_fold()[0].clone()

  def fitted_logpdf(self) -> torch.Tensor:
    """The log density of each fitted row at its own response, out of fold.

    Read off the same tables as :meth:`fitted_cdf`, so each value comes from
    a model whose context did not contain that row's response: the held-out
    log score of the fitted rows, which needs no second fit. It is on the
    response scale, as :meth:`pdf` is.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row, in fit order; ``nan`` where
        :meth:`fitted_cdf` is.

    Raises
    ------
    RuntimeError
        If the margin has not been fitted.
    """
    return self._out_of_fold()[1].clone()

  def _out_of_fold(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Both out-of-fold readings of the fitted rows, computed once per fit."""
    self._check_fitted()
    check_pit_folds(self.pit_folds)
    key = (self.pit_folds, self.eps, self.quantile_table_config)
    cached = self._fitted_values
    if cached is not None and cached[:3] == key:
      return cached[3], cached[4]
    cdf, logpdf = self._cross_fitted()
    if torch.is_inference_mode_enabled():
      self._fitted_values = None
    else:
      self._fitted_values = (*key, cdf, logpdf)
    return cdf, logpdf

  def _fold_copy(self) -> Self:
    """A copy of this margin to fit one fold's backend on.

    A shallow copy, with the caches that belong to this margin's own model
    dropped. :meth:`_fit_model` binds the fold's fitted state to the copy, so
    the margin's model is never touched -- which is why that hook must bind
    new objects rather than mutate ones the margin already holds.
    """
    fold = copy.copy(self)
    fold._last_table = None
    fold._fit_rows = None
    fold._fitted_values = None
    return fold

  def _cross_fitted(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Read each fold off a copy of the backend fitted without it."""
    if self._fit_rows is None:
      raise RuntimeError("The model is not fitted.")
    x, y, z, features = self._fit_rows
    n = y.shape[0]

    if self.pit_folds == 1:
      return _read(self._predict_quantile_table(x), y)

    cdf = torch.full_like(y, math.nan)
    logpdf = torch.full_like(y, math.nan)
    if n < 2:
      return cdf, logpdf

    folds = fold_assignment(
      torch.cat([x, y.unsqueeze(1)], dim=1), self.pit_folds
    ).to(y.device)
    n_folds = int(folds.max()) + 1
    if n_folds < 2:
      return cdf, logpdf
    for fold in range(n_folds):
      held = folds == fold
      model = self._fold_copy()
      model._fit_model(features[~held], z[~held])
      table = model._predict_quantile_table(x[held])
      cdf[held], logpdf[held] = _read(table, y[held])
      del model, table
    return cdf, logpdf

  def _honors(self, support: tuple[float | None, float | None]) -> bool:
    """Whether a declared support is the one this margin's transform fixes."""
    declared = (
      -math.inf if support[0] is None else float(support[0]),
      math.inf if support[1] is None else float(support[1]),
    )
    return declared == self.support

  @abstractmethod
  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    """Train the backend using tensors on the configured device.

    A third-party backend that requires host-side inputs is responsible for
    detaching and moving these tensors to CPU within its own adapter.

    The fitted state must be bound to fresh objects -- a new model assigned
    to ``self.model_``, say -- rather than written into an object the margin
    already holds: :meth:`fitted_cdf` fits each fold on a
    shallow copy of the margin, which shares those objects with it.
    """

  @abstractmethod
  def _predict_quantiles(
    self,
    x: torch.Tensor,
    alphas: torch.Tensor,
  ) -> torch.Tensor:
    """Predict conditional quantiles for one chunk of conditioning rows.

    Parameters
    ----------
    x
      Conditioning matrix with shape ``(n_chunk, n_features)`` on the
      configured device.
    alphas
      Ascending probability levels with shape ``(n_alphas,)``.

    Returns
    -------
    torch.Tensor
      Predicted quantiles with shape ``(n_chunk, n_alphas)`` on the configured
      device. Rows need not be monotone because the table sorts them.
    """

  @staticmethod
  def _quantile_rows(
    predicted: object,
    x: torch.Tensor,
    *,
    levels_first: bool,
  ) -> torch.Tensor:
    """Read a third-party model's quantiles as one row per conditioning row.

    The orientation is the library's to state, not this method's to infer: a
    chunk with as many rows as there are levels gives a square table, whose
    shape cannot say which axis is which. A one-dimensional result is a single
    row whichever way the library orders its axes.

    Parameters
    ----------
    predicted : array_like
        The model's output, ``(n_chunk, n_alphas)``, or ``(n_alphas,
        n_chunk)`` -- which includes a list of one array per level -- when
        ``levels_first``.
    x : torch.Tensor
        The chunk of conditioning rows, whose dtype and device the result
        takes.
    levels_first : bool
        Whether the library puts the levels on the leading axis.

    Returns
    -------
    torch.Tensor
        The quantiles, ``(n_chunk, n_alphas)`` when ``predicted`` had the
        shape the library documents.
    """
    table = torch.as_tensor(
      predicted
      if isinstance(predicted, torch.Tensor)
      else np.asarray(predicted),
      dtype=x.dtype,
      device=x.device,
    )
    if table.ndim == 1:
      return table.reshape(1, -1)
    return table.T if levels_first and table.ndim == 2 else table

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor | None:
    """Supply the fixed probability grid for a model with a quantile head."""
    return None

  def _native_subset(
    self, levels: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The native columns :attr:`QuantileTableConfig.native_levels` keeps.

    Parameters
    ----------
    levels : torch.Tensor or None
        The backend's native levels, or ``None`` for a backend without a
        native quantile head.

    Returns
    -------
    tuple of torch.Tensor or None
        The indices of the kept columns and the native levels at them, or
        ``None`` when the configuration keeps every level.

    Raises
    ------
    ValueError
        If the backend has no native head, or a requested level is not one
        of its native levels to within :data:`NATIVE_LEVEL_TOLERANCE`.
    """
    wanted = self.quantile_table_config.native_levels
    if wanted is None:
      return None
    name = type(self).__name__
    if levels is None:
      raise ValueError(
        f"{name} must have a native quantile head to keep native_levels "
        f"of; got native_levels={wanted}. Its levels are the normal grid: "
        "leave native_levels at None and set n_quantiles and normal_limit."
      )
    requested = levels.new_tensor(wanted)
    distance, index = (requested[:, None] - levels[None, :]).abs().min(dim=1)
    off = distance > NATIVE_LEVEL_TOLERANCE
    if bool(off.any()):
      raise ValueError(
        f"native_levels must be levels of {name}'s native grid, to within "
        f"{NATIVE_LEVEL_TOLERANCE:g}; got {requested[off].tolist()}, which "
        f"are not. Choose among its native levels {levels.tolist()}."
      )
    return index, levels[index]

  def _reconstruct(
    self, table: torch.Tensor, levels: torch.Tensor | None
  ) -> QuantileTable:
    """Read a predicted table as a distribution, on the response's scale.

    Every read-out passes through here -- prediction at new rows, the
    pseudo-observations of the fitted rows and, for a forecaster, the
    forecasts at fitted rows -- so this is where the configured subset of a
    native grid is kept.
    """
    cfg = self.quantile_table_config
    subset = self._native_subset(levels)
    if subset is not None:
      index, levels = subset
      table = table[:, index]
    return QuantileTable(
      table,
      limit=cfg.normal_limit,
      levels=levels,
      transform=self._response_transform,
      eps=self.eps,
      smoothing=cfg.smoothing,
      min_slope=cfg.min_slope,
    )

  def _predict_quantile_table(
    self,
    x: torch.Tensor,
    *,
    batch_size: int | None = None,
  ) -> QuantileTable:
    """Predict the quantile table of every conditioning row.

    Each distinct row reaches the backend once. A pair copula's grid repeats
    its conditioning rows -- one per point of the other axis -- and a backend
    predicts every row independently of the others in its chunk, so a repeat
    would only recompute the same quantiles.

    The last table is kept with the rows it was predicted for, and a call on
    the same rows, chunk size, configuration and ``eps`` returns it rather
    than predicting it again. A pair copula in a vine reads each direction
    twice at the same rows -- its density, then its h-function for the next
    tree -- so this halves the backend's work there and changes no value. A
    refit drops it. So does a change of inference mode: a table built under
    it holds inference tensors, which autograd refuses to save, so it is not
    handed to a call that may record a graph.
    """
    self._check_fitted()
    effective_batch_size = self._resolve_batch_size(batch_size)

    cfg = self.quantile_table_config
    inference = torch.is_inference_mode_enabled()
    last = self._last_table
    if (
      last is not None
      and last[1] == effective_batch_size
      and last[2] == cfg
      and last[3] == self.eps
      and last[4] == inference
      and last[0].shape == x.shape
      and last[0].dtype == x.dtype
      and last[0].device == x.device
      and torch.equal(last[0], x)
    ):
      return last[5]
    levels = self._native_levels(x)
    alphas = (
      cfg.alphas(device=x.device, dtype=x.dtype) if levels is None else levels
    )
    n_alphas = alphas.shape[0]
    distinct, inverse = torch.unique(x, dim=0, return_inverse=True)
    n_obs = distinct.shape[0]

    parts: list[torch.Tensor] = []

    for start in range(0, n_obs, effective_batch_size):
      end = min(start + effective_batch_size, n_obs)

      quantiles = self._predict_rows(distinct[start:end], alphas)

      expected_shape = (end - start, n_alphas)

      if quantiles.shape != expected_shape:
        raise RuntimeError(
          "_predict_quantiles must return shape (n_chunk, n_alphas); "
          f"got {tuple(quantiles.shape)}, expected {expected_shape}."
        )

      parts.append(quantiles)

    table = (
      torch.cat(parts, dim=0)[inverse]
      if parts
      else torch.empty((0, n_alphas), dtype=torch.float64, device=self._device)
    )

    out = self._reconstruct(table, levels)
    # A copy of the rows, so a caller that later edits its tensor in place
    # cannot make a stale table look current.
    self._last_table = (
      x.clone(),
      effective_batch_size,
      cfg,
      self.eps,
      inference,
      out,
    )
    return out

  def _predict_rows(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    """Predict a chunk's quantiles, averaging out the auxiliary feature.

    After an unconditional fit on the auxiliary feature, every row is the
    unconditional query, so each gets the mean of the quantile rows predicted
    at the :data:`AUXILIARY_NODES` nodes, each sorted first so the mean is a
    quantile function; see the class's notes.
    """
    if not self._auxiliary:
      return self._predict_quantiles(x, alphas)
    nodes = auxiliary_nodes(dtype=x.dtype, device=x.device).unsqueeze(1)
    quantiles = self._predict_quantiles(nodes, alphas)
    expected = (nodes.shape[0], alphas.shape[0])
    if quantiles.shape != expected:
      raise RuntimeError(
        "_predict_quantiles must return shape (n_chunk, n_alphas); "
        f"got {tuple(quantiles.shape)}, expected {expected}."
      )
    mean = quantiles.sort(dim=1).values.mean(dim=0, keepdim=True)
    return mean.expand(x.shape[0], -1)

  def _refuse_unconditional_x(self, x: torch.Tensor | None) -> None:
    """Refuse covariates at a margin fitted on the auxiliary feature."""
    if x is not None and self._auxiliary:
      raise ValueError(
        f"{type(self).__name__} fitted without x must be evaluated without "
        f"x; got x of shape {tuple(x.shape)}. It was fitted on the auxiliary "
        "feature, which every prediction averages out; refit it on the "
        "covariates to condition on them."
      )

  def _rows(
    self, values: torch.Tensor, x: torch.Tensor | None, name: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Place and flatten pointwise values and the rows they pair with.

    The values are placed as well as the rows: the table is predicted on this
    margin's device, so a response left on another one would meet it there.
    """
    self._refuse_unconditional_x(x)
    values_t = self._prep(values).reshape(-1)
    x_t = self._conditioning(values_t, x)

    if values_t.shape[0] != x_t.shape[0]:
      raise ValueError(f"x and {name} have incompatible lengths.")

    return values_t, x_t

  def pdf(
    self,
    y: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
    batch_size: int | None = None,
  ) -> torch.Tensor:
    """Evaluate ``f(y_i | x_i)`` for every observation."""
    y_t, x_t = self._rows(y, x, "y")
    table = self._predict_quantile_table(x_t, batch_size=batch_size)
    return table.pdf(y_t.unsqueeze(1)).squeeze(1)

  def cdf(
    self,
    y: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
    batch_size: int | None = None,
  ) -> torch.Tensor:
    """Evaluate ``F(y_i | x_i)`` for every observation."""
    y_t, x_t = self._rows(y, x, "y")
    table = self._predict_quantile_table(x_t, batch_size=batch_size)
    return table.cdf(y_t.unsqueeze(1)).squeeze(1)

  def icdf(
    self,
    p: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
    batch_size: int | None = None,
  ) -> torch.Tensor:
    """Evaluate ``F^-1(p_i | x_i)`` on the response scale."""
    p_t, x_t = self._rows(p, x, "p")

    if torch.any((p_t <= 0.0) | (p_t >= 1.0)):
      raise ValueError("p must lie strictly inside (0, 1).")

    table = self._predict_quantile_table(x_t, batch_size=batch_size)
    return table.icdf(p_t.unsqueeze(1)).squeeze(1)

  def _on_grid(
    self,
    y_grid: torch.Tensor,
    x: torch.Tensor,
    batch_size: int | None,
    *,
    density: bool,
  ) -> torch.Tensor:
    """Evaluate on the Cartesian product, one table per chunk of rows."""
    self._check_fitted()
    effective_batch_size = self._resolve_batch_size(batch_size)

    y_grid_t = self._prep(y_grid).reshape(-1)

    if y_grid_t.numel() == 0:
      raise ValueError("y_grid must contain at least one value.")

    x_t = self._grid_covariates(x)
    n_y = y_grid_t.shape[0]

    chunks: list[torch.Tensor] = []

    for start in range(0, x_t.shape[0], effective_batch_size):
      end = min(start + effective_batch_size, x_t.shape[0])
      table = self._predict_quantile_table(
        x_t[start:end], batch_size=effective_batch_size
      )
      values = y_grid_t.unsqueeze(0).expand(end - start, n_y)
      chunks.append(table.pdf(values) if density else table.cdf(values))

    return (
      torch.cat(chunks, dim=0)
      if chunks
      else torch.empty((0, n_y), dtype=x_t.dtype, device=x_t.device)
    )

  def pdf_grid(
    self,
    y_grid: torch.Tensor,
    /,
    *,
    x: torch.Tensor,
    batch_size: int | None = None,
  ) -> torch.Tensor:
    """Evaluate density on the Cartesian product of ``x`` and ``y_grid``."""
    return self._on_grid(y_grid, x, batch_size, density=True)

  def cdf_grid(
    self,
    y_grid: torch.Tensor,
    /,
    *,
    x: torch.Tensor,
    batch_size: int | None = None,
  ) -> torch.Tensor:
    """Evaluate CDFs on the Cartesian product of ``x`` and ``y_grid``."""
    return self._on_grid(y_grid, x, batch_size, density=False)

  def _sample_uniform(
    self,
    n: int,
    seeds: list[int],
  ) -> torch.Tensor:
    """Draw base uniforms on the configured device."""
    return self._draw_uniform((n,), seeds=seeds)
