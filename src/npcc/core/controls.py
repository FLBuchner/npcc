"""Fit controls for Rosenblatt pair copulas and vines."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

import torch

from npcc.core._crossfit import PIT_FOLDS, check_pit_folds
from npcc.core._transform import TRANSFORMS, Transform
from npcc.core.margin import QuantileTableConfig
from npcc.core.registry import validate_backend_kwargs

if TYPE_CHECKING:
  from pyvinecopulib.core import ControlsLike


@dataclass
class FitControlsRosenblattBicop:
  """Configuration for fitting a Rosenblatt pair copula.

  These controls configure the conditional-distribution backend used for both
  Rosenblatt directions. They satisfy pyvinecopulib's ``ControlsLike`` contract
  through :meth:`to_dict``.

  Attributes
  ----------
  backend
    Registered conditional-margin backend.
  quantile_table_config
    Quantile-table reconstruction configuration.
  eps
    Boundary clipping distance used throughout copula and transformed-margin
    computations.
  transform
    Transformation applied to copula-scale responses before backend fitting.
  feature_transform
    Transformation applied to the copula-scale conditioning score -- ``u``
    when the backend models ``V | U, X``, ``v`` for ``U | V, X`` -- before it
    is handed to the backend as a feature, after the clamp at ``eps`` every
    copula argument receives. ``"probit"`` hands it ``Phi^{-1}(u)``. The
    default, ``"identity"``, hands ``u`` itself. Every copula-scale score a
    backend conditions on follows it: a chain factor's earlier scores, and
    the conditioning-set values ``u_D`` a non-simplified vine passes each
    edge ahead of the covariates. The external covariates are never
    transformed.
  device
    Device used for fitting and evaluation. If omitted, CUDA is selected when
    available and CPU otherwise; input data is placed onto the resolved device
    rather than read for one.
  batch_size
    Inference batch size. If omitted, use the backend default or, when
    none is declared, 400 on CPU and 2000 on CUDA.
  backend_kwargs
    Backend-specific constructor arguments.
  sinkhorn_iters
    Number of Sinkhorn projection iterations. ``None`` disables projection.
  projection_grid_size
    Number of points per axis in the projection grid.
  cdf_n_int
    Number of trapezoid steps the per-row ``cdf`` integrates over. The
    Cartesian-grid ``cdf_grid`` keeps its own, finer default: it shares one
    grid across the whole product and can afford it.
  pit_folds
    Number of folds every conditional estimator cross-fits its fitted rows'
    probability integral transforms over (see
    :meth:`~npcc.core.margin.ConditionalMargin.fitted_cdf`). They are the
    pseudo-observations a vine's next tree is fitted on. ``1`` reads them in
    sample. Each fold's backend sees about ``(pit_folds - 1) / pit_folds`` of
    an edge's rows, and that size must lie in the backend's documented range
    (:func:`~npcc.core.registry.documented_n_range`).
  """

  backend: str = "tabpfn-quantiles"
  quantile_table_config: QuantileTableConfig | None = field(
    default_factory=QuantileTableConfig
  )
  eps: float = 1e-6
  transform: Transform = "logit"
  feature_transform: Transform = "identity"
  device: str | torch.device | None = None
  batch_size: int | None = None
  backend_kwargs: Mapping[str, object] | None = field(default_factory=dict)
  sinkhorn_iters: int | None = None
  projection_grid_size: int = 101
  cdf_n_int: int = 12
  pit_folds: int = PIT_FOLDS

  def __post_init__(self) -> None:
    """Validate and normalize the controls.

    ``None`` is accepted for the two composite settings and means "the
    default": a caller assembling controls from a table reaches for
    ``table.get(name)``, which is ``None`` for an entry with nothing to
    configure, and that is not an error.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If any setting is outside its admissible range, or if
        ``backend_kwargs`` has keys the named backend does not accept.
    """
    if self.quantile_table_config is None:
      self.quantile_table_config = QuantileTableConfig()

    if self.backend_kwargs is None:
      self.backend_kwargs = {}

    if self.transform not in TRANSFORMS:
      raise ValueError(
        f"transform must be one of {list(TRANSFORMS)}; got {self.transform!r}"
      )

    if self.feature_transform not in TRANSFORMS:
      raise ValueError(
        f"feature_transform must be one of {list(TRANSFORMS)}; got "
        f"{self.feature_transform!r}"
      )

    if not 0.0 < self.eps < 0.5:
      raise ValueError("eps must lie strictly between 0 and 0.5.")

    if self.device is not None:
      self.device = torch.device(self.device)

    if self.batch_size is not None and self.batch_size <= 0:
      raise ValueError("batch_size must be positive.")

    if self.sinkhorn_iters is not None and self.sinkhorn_iters <= 0:
      raise ValueError("sinkhorn_iters must be None or a positive integer.")

    if self.projection_grid_size < 2:
      raise ValueError("projection_grid_size must be at least 2.")

    if self.cdf_n_int < 2:
      raise ValueError("cdf_n_int must be at least 2.")

    check_pit_folds(self.pit_folds)

    self.backend_kwargs = dict(self.backend_kwargs)
    validate_backend_kwargs(self.backend, self.backend_kwargs)

  def to_dict(self) -> dict[str, object]:
    """Return the settings as a plain dictionary."""
    return {
      "backend": self.backend,
      "quantile_table_config": self.quantile_table_config,
      "eps": self.eps,
      "transform": self.transform,
      "feature_transform": self.feature_transform,
      "device": self.device,
      "batch_size": self.batch_size,
      "backend_kwargs": dict(self.backend_kwargs or {}),
      "sinkhorn_iters": self.sinkhorn_iters,
      "projection_grid_size": self.projection_grid_size,
      "cdf_n_int": self.cdf_n_int,
      "pit_folds": self.pit_folds,
    }


@dataclass
class FitControlsRosenblattVinecop(FitControlsRosenblattBicop):
  """Configuration for fitting a fixed-structure Rosenblatt vine.

  A vine's controls are also valid pair-copula controls. Consequently, the
  backend configuration is passed unchanged to every pair copula in the vine.

  The class adds no vine-specific fields: a vine is fitted along a structure
  it is given, which :func:`~npcc.core.vinecop.select_structure` and
  :func:`~npcc.core.vinecop.weighted_random_structure` choose outside it.
  """


def bicop_controls(
  controls: ControlsLike | None,
) -> FitControlsRosenblattBicop:
  """Coerce a ``ControlsLike`` into this estimator's own controls.

  What a consumer is handed is the ``ControlsLike`` contract -- an object with
  a ``to_dict`` -- so :meth:`~npcc.core.bicop.RosenblattBicop.fit` may not declare less than
  that, and this is where it narrows. A
  :class:`~npcc.core.controls.FitControlsRosenblattVinecop` passes straight
  through, a vine's controls being valid pair controls.

  Anything else is read through ``to_dict`` and rebuilt, so a foreign controls
  object carrying exactly these settings works. One carrying a setting this
  estimator can neither honor nor delegate is **refused** rather than dropped,
  which is what ``ControlsLike`` asks of a consumer.

  Parameters
  ----------
  controls : ControlsLike, or None
      The caller's fit configuration, or ``None`` for the defaults.

  Returns
  -------
  FitControlsRosenblattBicop
      Controls this estimator can read field by field.

  Raises
  ------
  TypeError
      If ``controls`` is an array -- the argument-order mistake -- or carries
      no ``to_dict``.
  ValueError
      If it carries a setting this estimator cannot honor.
  """
  if controls is None:
    return FitControlsRosenblattBicop()

  if isinstance(controls, FitControlsRosenblattBicop):
    return controls

  if hasattr(controls, "shape"):
    raise TypeError(
      "RosenblattBicop received an array where `controls` goes. The order is "
      "(observations, controls) with everything else keyword-only, so "
      "covariates are passed as `x=`: fit(u, controls, x=covariates)."
    )

  to_dict = getattr(controls, "to_dict", None)
  if to_dict is None:
    raise TypeError(
      "controls must be a FitControlsRosenblattBicop, or a ControlsLike -- an "
      f"object with `to_dict`; got {type(controls).__name__}."
    )

  settings = dict(to_dict())
  unknown = sorted(
    set(settings) - {f.name for f in fields(FitControlsRosenblattBicop)}
  )

  if unknown:
    plural = "them" if len(unknown) > 1 else "it"
    raise ValueError(
      f"RosenblattBicop cannot honor {', '.join(unknown)} from "
      f"{type(controls).__name__}, and will not drop {plural} silently; pass "
      "a FitControlsRosenblattBicop instead."
    )

  return FitControlsRosenblattBicop(**settings)
