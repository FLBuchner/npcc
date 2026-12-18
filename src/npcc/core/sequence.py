"""Ordered histories, lead-specific queries and native quantile forecasts."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from threading import RLock
from typing import cast

import torch

from npcc.core._placement import TensorPlacement
from npcc.core._quantile_table import QuantileTable
from npcc.core._transform import Transform, resolve_transform
from npcc.core._trim import check_open_unit
from npcc.core.errors import MissingBackendDependencyError, UnknownBackendError
from npcc.core.margin import QuantileTableConfig


@dataclass(frozen=True)
class SequenceContext:
  """One chronological history per forecast origin.

  A missing historical observation occupies a NaN slot on the regular grid.
  Known predictors are available at issue time. Conditioning channels contain
  PITs whose future values are arguments of the conditional distribution.
  SequenceMargin converts them to logits before handing them to the backend.

  Attributes
  ----------
  target_history : torch.Tensor
      Observations of one response, shape (batch, length).
  known_covariates : torch.Tensor or None
      Shape (batch, length + horizon, predictors).
  conditioning_history : torch.Tensor or None
      Observed historical conditioning scores, shape (batch, length, channels).
  queries : torch.Tensor or None
      Corresponding future scores, shape (batch, horizon, channels).
  """

  target_history: torch.Tensor
  known_covariates: torch.Tensor | None = None
  conditioning_history: torch.Tensor | None = None
  queries: torch.Tensor | None = None


@dataclass(frozen=True)
class NativeQuantiles:
  """Model predictions on the backend's probability grid.

  Attributes
  ----------
  values : torch.Tensor
      Modeled-scale values, shape (batch, horizon, levels).
  levels : torch.Tensor
      Strictly increasing probabilities, shape (levels,).
  """

  values: torch.Tensor
  levels: torch.Tensor


class SequenceBackend(TensorPlacement, ABC):
  """Batched model inference on the transformed scale.

  Each protected query channel must influence only its own forecast step.
  Backends that cannot enforce this must reject conditional requests.

  Parameters
  ----------
  device : str or torch.device, optional
      Inference device. Defaults to CUDA if available, otherwise CPU.
  batch_size : int, default=32
      Maximum number of whole forecast sequences per model call.
  """

  def __init__(
    self, *, device: str | torch.device | None = None, batch_size: int = 32
  ) -> None:
    if type(batch_size) is not int or batch_size < 1:
      raise ValueError(
        f"SequenceBackend batch_size must be a positive integer; got {batch_size}"
      )
    self._set_placement(device)
    self.batch_size = batch_size
    self._lock = RLock()

  @property
  def device(self) -> torch.device:
    """The device for inference and distribution reconstruction."""
    return self._device

  @property
  def identity(self) -> dict[str, object]:
    """Serializable model identification for experiment records."""
    return {"backend": type(self).__name__}

  @abstractmethod
  def _predict(self, context: SequenceContext, horizon: int) -> NativeQuantiles:
    """Predict a validated chunk, retaining every queried step."""

  def _validate(
    self, context: SequenceContext, horizon: int
  ) -> SequenceContext:
    if type(horizon) is not int or horizon < 1:
      raise ValueError(
        f"SequenceBackend horizon must be a positive integer; got {horizon}"
      )
    y = self._prep(context.target_history)
    if y.ndim != 2 or min(y.shape) == 0:
      raise ValueError(
        f"target_history must be nonempty (batch, length); got {y.shape}"
      )
    b, length = y.shape
    if y.isinf().any():
      raise ValueError(
        "target_history must contain finite values or NaN; got inf"
      )

    def channels(
      tensor: torch.Tensor | None, size: int, name: str
    ) -> torch.Tensor | None:
      if tensor is None:
        return None
      z = self._prep(tensor)
      if z.ndim != 3 or z.shape[:2] != (b, size) or z.shape[2] == 0:
        raise ValueError(
          f"{name} must have shape ({b}, {size}, channels); got {z.shape}"
        )
      if z.isinf().any():
        raise ValueError(f"{name} must contain finite values or NaN; got inf")
      return z

    x = channels(context.known_covariates, length + horizon, "known_covariates")
    past = channels(
      context.conditioning_history, length, "conditioning_history"
    )
    future = channels(context.queries, horizon, "queries")
    if x is not None and x[:, length:].isnan().any():
      raise ValueError("Future known_covariates must be finite; got NaN")
    if past is not None or future is not None:
      if past is None or future is None or past.shape[2] != future.shape[2]:
        raise ValueError(
          "conditioning_history and queries must have matching channels"
        )
      if future.isnan().any():
        raise ValueError("queries must be finite; got NaN")
      # One historical edge observation requires all its conditioning scores.
      missing = y.isnan() | past.isnan().any(-1)
      y = y.masked_fill(missing, torch.nan)
      past = past.masked_fill(missing[..., None], torch.nan)
    if y.isnan().all(dim=1).any():
      raise ValueError(
        "SequenceBackend must have observed history in every row"
      )
    return SequenceContext(y, x, past, future)

  def forecast(
    self, context: SequenceContext, *, horizon: int
  ) -> NativeQuantiles:
    """Predict all leads from transformed inputs, preserving batch order.

    Parameters
    ----------
    context : SequenceContext
        Transformed target and conditioning histories and future predictors.
    horizon : int
        Number of regularly spaced steps after the forecast origin.

    Returns
    -------
    NativeQuantiles
        Model-scale values and probabilities on the estimator device.
    """
    context = self._validate(context, horizon)
    values: list[torch.Tensor] = []
    levels: torch.Tensor | None = None
    batch = context.target_history.shape[0]
    with self._lock, torch.no_grad():
      for start in range(0, batch, self.batch_size):
        rows = slice(start, min(start + self.batch_size, batch))

        def part(
          v: torch.Tensor | None, s: slice = rows
        ) -> torch.Tensor | None:
          return None if v is None else v[s]

        chunk = SequenceContext(
          context.target_history[rows],
          part(context.known_covariates),
          part(context.conditioning_history),
          part(context.queries),
        )
        result = self._predict(chunk, horizon)
        q, p = self._prep(result.values), self._prep(result.levels)
        expected = (chunk.target_history.shape[0], horizon, p.numel())
        if q.shape != expected or not torch.isfinite(q).all():
          raise ValueError(
            f"Native quantiles must be finite with shape {expected}; got {q.shape}"
          )
        if levels is None:
          if (
            p.ndim != 1
            or len(p) < 2
            or not (p.diff() > 0).all()
            or not ((p > 0) & (p < 1)).all()
          ):
            raise ValueError(
              f"Native levels must increase inside (0, 1); got {p}"
            )
          levels = p
        elif not torch.equal(levels, p):
          raise ValueError("Native levels must agree across forecast chunks")
        values.append(q)
    assert levels is not None
    return NativeQuantiles(torch.cat(values), levels)


class ForecastDistribution(TensorPlacement):
  """A conditional distribution per origin and forecast step.

  Parameters
  ----------
  predictions : NativeQuantiles
      Modeled-scale predictions at their native probability levels.
  transform : Transform, default='identity'
      Target transformation. Output densities include the Jacobian.
  eps : float, default=1e-6
      Numerical distance from bounded support endpoints.
  smoothing : float, default=0.0
      Smoothing bandwidth on normal scores.
  min_slope : float, default=0.01
      Minimum slope as a fraction of the row mean.
  """

  def __init__(
    self,
    predictions: NativeQuantiles,
    *,
    transform: Transform = "identity",
    eps: float = 1e-6,
    smoothing: float = 0.0,
    min_slope: float = 0.01,
  ) -> None:
    self._set_placement(predictions.values.device)
    q = self._prep(predictions.values).detach().clone()
    p = self._prep(predictions.levels).detach().clone()
    if q.ndim != 3 or min(q.shape) == 0 or not q.isfinite().all():
      raise ValueError(
        "ForecastDistribution must receive finite (batch, horizon, levels) "
        f"predictions; got {q.shape}"
      )
    if not 0 < eps < 0.5:
      raise ValueError(f"eps must lie in (0, 0.5); got {eps}")
    self._native = NativeQuantiles(q, p)
    self._transform = resolve_transform(transform)
    self._shape = q.shape[:2]
    settings = QuantileTableConfig(smoothing=smoothing, min_slope=min_slope)
    self._table = QuantileTable(
      q.flatten(0, 1),
      levels=p,
      limit=settings.normal_limit,
      transform=self._transform,
      eps=eps,
      smoothing=smoothing,
      min_slope=min_slope,
    )

  @property
  def native_quantiles(self) -> NativeQuantiles:
    """A copy of the modeled-scale knots and their native levels."""
    return NativeQuantiles(
      self._native.values.clone(), self._native.levels.clone()
    )

  def _evaluate(self, values: torch.Tensor, method: str) -> torch.Tensor:
    v = self._prep(values)
    if v.ndim == 1:
      v = v.expand(*self._shape, -1)
    if (
      v.ndim not in (2, 3)
      or v.shape[:2] != self._shape
      or not v.numel()
      or not torch.isfinite(v).all()
    ):
      raise ValueError(
        "ForecastDistribution must receive a finite (points,), (batch, "
        f"horizon) or (batch, horizon, points) query; got {v.shape}"
      )
    flat = v.reshape(self._shape[0] * self._shape[1], -1)
    lo, hi = self._transform.support
    if method == "icdf":
      if ((flat <= 0) | (flat >= 1)).any():
        raise ValueError(
          "ForecastDistribution probabilities must lie inside (0, 1)"
        )
      out = self._table.icdf(flat)
    elif method == "cdf":
      out = self._table.cdf(flat)
      out = torch.where(flat <= lo, 0.0, torch.where(flat >= hi, 1.0, out))
    else:
      out = self._table.pdf(flat)
      out = torch.where((flat <= lo) | (flat >= hi), 0.0, out)
    return out.reshape(v.shape)

  def icdf(self, probabilities: torch.Tensor) -> torch.Tensor:
    """Evaluate quantiles on the original response scale.

    Parameters
    ----------
    probabilities : torch.Tensor
        Shared grid (points,) or per-lead values (batch, horizon[, points]).

    Returns
    -------
    torch.Tensor
        One quantile per origin, step and requested probability.
    """
    return self._evaluate(probabilities, "icdf")

  def cdf(self, values: torch.Tensor) -> torch.Tensor:
    """Evaluate the CDF on the original response scale.

    Parameters
    ----------
    values : torch.Tensor
        Shared grid (points,) or observations (batch, horizon[, points]).

    Returns
    -------
    torch.Tensor
        One probability per origin, step and value.
    """
    return self._evaluate(values, "cdf")

  def pdf(self, values: torch.Tensor) -> torch.Tensor:
    """Evaluate the density on the original response scale.

    Parameters
    ----------
    values : torch.Tensor
        Shared grid (points,) or observations (batch, horizon[, points]).

    Returns
    -------
    torch.Tensor
        One density per origin, step and value.
    """
    return self._evaluate(values, "pdf")

  def logpdf(self, values: torch.Tensor) -> torch.Tensor:
    """Evaluate the log density on the original response scale.

    Parameters
    ----------
    values : torch.Tensor
        Shared grid (points,) or observations (batch, horizon[, points]).

    Returns
    -------
    torch.Tensor
        One log density per origin, step and value.
    """
    return self.pdf(values).log()


class SequenceMargin(TensorPlacement):
  """Transform one response and forecast all its conditional distributions.

  Parameters
  ----------
  backend : SequenceBackend
      Shared model instance.
  transform : Transform, default='identity'
      Map from the response to the model scale.
  eps : float, default=1e-6
      Numerical distance from bounded support endpoints.
  smoothing : float, default=0.0
      Smoothing bandwidth on normal scores.
  min_slope : float, default=0.01
      Minimum slope as a fraction of the row mean.
  """

  def __init__(
    self,
    *,
    backend: SequenceBackend,
    transform: Transform = "identity",
    eps: float = 1e-6,
    smoothing: float = 0.0,
    min_slope: float = 0.01,
  ) -> None:
    if not 0 < eps < 0.5:
      raise ValueError(f"eps must lie in (0, 0.5); got {eps}")
    self._set_placement(backend.device)
    self.backend = backend
    self.transform = transform
    self._response = resolve_transform(transform)
    self.eps = eps
    self._settings = QuantileTableConfig(
      smoothing=smoothing, min_slope=min_slope
    )

  def _conditioning(self, values: torch.Tensor | None) -> torch.Tensor | None:
    if values is None:
      return None
    scores = check_open_unit(self._prep(values), self.eps, "conditioning PITs")
    return torch.logit(scores)

  def forecast(
    self, context: SequenceContext, *, horizon: int
  ) -> ForecastDistribution:
    """Forecast a regular grid of leads following the last historical slot.

    Parameters
    ----------
    context : SequenceContext
        Response history, available information and optional PIT queries.
    horizon : int
        Number of future steps.

    Returns
    -------
    ForecastDistribution
        One distribution per batch item and step, on the response scale.
    """
    y = self._prep(context.target_history)
    if y.isinf().any():
      raise ValueError("target_history must be finite or missing; got infinity")
    if self.transform in ("logit", "probit"):
      y = check_open_unit(y, self.eps, "target_history")
    self._response.check_fit(y, type(self).__name__)
    transformed = SequenceContext(
      self._response.forward(y),
      context.known_covariates,
      self._conditioning(context.conditioning_history),
      self._conditioning(context.queries),
    )
    return ForecastDistribution(
      self.backend.forecast(transformed, horizon=horizon),
      transform=self.transform,
      eps=self.eps,
      smoothing=self._settings.smoothing,
      min_slope=self._settings.min_slope,
    )


def available_sequence_backends() -> list[str]:
  """Return the sequence model names without importing optional dependencies."""
  return ["tsicl"]


def create_sequence_backend(name: str, **kwargs: object) -> SequenceBackend:
  """Construct a sequence backend only when requested.

  Parameters
  ----------
  name : str
      A name from available_sequence_backends().
  **kwargs : object
      Backend construction settings, including placement and checkpoint.

  Returns
  -------
  SequenceBackend
      The shared inference engine.
  """
  if name != "tsicl":
    raise UnknownBackendError(
      f"Sequence backend must be one of {available_sequence_backends()}; got {name!r}"
    )
  if sys.version_info < (3, 12):
    raise MissingBackendDependencyError(
      "TS-ICL requires Python >=3.12. Use Python 3.12 and pip install npcc[tsicl]."
    )
  try:
    module = import_module("npcc.core.backends.tsicl")
  except ImportError as exc:
    raise MissingBackendDependencyError(
      f"TS-ICL requires pip install npcc[tsicl]. Import failed with {exc}"
    ) from exc
  return cast("SequenceBackend", module.TSICLBackend(**kwargs))
