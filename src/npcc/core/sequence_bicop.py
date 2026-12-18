"""Directional conditional forecasts for a block of bivariate PITs."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Self

import torch
from pyvinecopulib.core import BicopBase, ControlsLike

from npcc.core._placement import TensorPlacement
from npcc.core._trim import check_open_unit
from npcc.core.sequence import (
  ForecastDistribution,
  SequenceBackend,
  SequenceContext,
  SequenceMargin,
)

__all__ = ["FitControlsSequenceBicop", "SequenceRosenblattBicop"]


@dataclass(frozen=True)
class FitControlsSequenceBicop:
  """Numerical controls shared by sequence pairs and their vine.

  Attributes
  ----------
  eps : float
      Interior clamp for validated probabilities.
  cdf_n_int : int
      Midpoints per direction for bivariate CDF integration.
  """

  eps: float = 1e-6
  cdf_n_int: int = 32

  def __post_init__(self) -> None:
    if not isinstance(self.eps, (float, int)) or not 0 < self.eps < 0.5:
      raise ValueError(f"eps must lie in (0, 0.5); got {self.eps}")
    n = self.cdf_n_int
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
      raise ValueError(f"cdf_n_int must be a positive integer; got {n}")

  def to_dict(self) -> dict[str, object]:
    """Return the settings as a dictionary."""
    return {"eps": self.eps, "cdf_n_int": self.cdf_n_int}


def _settings(controls: ControlsLike | None) -> FitControlsSequenceBicop:
  if controls is None:
    return FitControlsSequenceBicop()
  settings = controls.to_dict()
  unknown = set(settings) - {"eps", "cdf_n_int"}
  if unknown:
    raise ValueError(
      f"Sequence pairs must use eps and cdf_n_int only; got {sorted(unknown)}"
    )
  eps, n = settings.get("eps", 1e-6), settings.get("cdf_n_int", 32)
  if not isinstance(eps, (float, int)) or not isinstance(n, int):
    raise TypeError(f"eps and cdf_n_int must be numeric; got {eps}, {n}")
  return FitControlsSequenceBicop(eps, n)


def _pits(u: torch.Tensor, eps: float) -> torch.Tensor:
  if not torch.isfinite(u).all():
    raise ValueError("PITs must be finite; got NaN or infinity")
  return check_open_unit(u, eps, "PITs")


class _BlockModel(TensorPlacement):
  """Flatten complete scenarios for the continuous upstream cascade."""

  _b: int
  _h: int
  _d: int
  _backend: SequenceBackend
  _controls: FitControlsSequenceBicop

  def _check_fitted(self) -> None:
    if not hasattr(self, "_backend"):
      raise RuntimeError(f"{type(self).__name__} must be fitted first")

  def _uniforms(self, n: int, seeds: Sequence[int]) -> torch.Tensor:
    self._check_fitted()
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
      raise ValueError(f"n must be a positive integer; got {n}")
    if len(seeds) > 1:
      raise ValueError(
        f"sample must receive at most one seed; got {len(seeds)}"
      )
    u = self._draw_uniform((self._b, n, self._h, self._d), seeds=seeds)
    return u.clamp(self._controls.eps, 1 - self._controls.eps)

  def _inputs(self, u: torch.Tensor) -> torch.Tensor:
    self._check_fitted()
    values = self._prep(u)
    if (
      values.ndim != 4
      or values.shape[1] < 1
      or values.shape != (self._b, values.shape[1], self._h, self._d)
    ):
      raise ValueError(
        f"PITs must have shape ({self._b}, S, {self._h}, {self._d}); "
        f"got {tuple(values.shape)}"
      )
    return _pits(values, self._controls.eps)

  def _chunks_for(
    self, batch: int, scenarios: int
  ) -> Iterator[tuple[slice, torch.Tensor]]:
    size = self._backend.batch_size
    count = batch * scenarios
    for start in range(0, count, size):
      stop = min(start + size, count)
      yield (
        slice(start, stop),
        torch.arange(start, stop, device=self._device) // scenarios,
      )


class SequenceRosenblattBicop(_BlockModel):
  """A conditional pair with one bivariate distribution per lead.

  Data at fit time are PIT histories. Forecast arguments have shape
  (origins, scenarios, horizon, 2). Each evaluation returns one scalar
  per origin, scenario and lead. The optional evaluation argument x
  holds the raw conditioning-set PITs in that order with an additional
  channel axis. Known external predictors are bound once at fit time.

  The score averages the two directional densities. The h-functions
  and their inverses use their own directional distributions. They agree
  with the derivatives of the average only for consistent directions.
  """

  def fit(
    self,
    data: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    backend: SequenceBackend,
    x: torch.Tensor | None = None,
    horizon: int | None = None,
    conditioning_history: torch.Tensor | None = None,
  ) -> Self:
    """Bind the histories to a shared frozen backend.

    Parameters
    ----------
    data : torch.Tensor
        Historical PITs, shape (B, L, 2), with NaNs for missing values.
    controls : ControlsLike, optional
        Numerical settings for both directions.
    backend : SequenceBackend
        Forecaster shared across edges and directions.
    x : torch.Tensor, optional
        Known external predictors, shape (B, L+H, K).
    horizon : int, optional
        Number of future steps, inferred from x when present.
    conditioning_history : torch.Tensor, optional
        Raw conditioning-set PITs, shape (B, L, D).

    Returns
    -------
    SequenceRosenblattBicop
        This pair.
    """
    settings = _settings(controls)
    self._set_placement(backend.device)
    hist = self._prep(data)
    if hist.ndim != 3 or hist.shape[-1] != 2 or not hist.numel():
      raise ValueError(f"data must have shape (B, L, 2); got {hist.shape}")
    b, length, _ = hist.shape
    if conditioning_history is not None:
      extra = self._prep(conditioning_history)
      if extra.ndim != 3 or extra.shape[:2] != (b, length) or not extra.numel():
        raise ValueError(
          f"conditioning_history must have shape (B, L, D); got {extra.shape}"
        )
      hist = torch.cat((hist, extra), dim=-1)
    _pits(hist[~hist.isnan()], settings.eps)
    # Both directions must use the same timestamps. Missing ranks can
    # extend further into the history than missing marginal forecasts.
    missing = hist.isnan().any(-1, keepdim=True)
    if missing.all(dim=1).any():
      raise ValueError("Each origin must have at least one complete PIT pair")
    known = None
    if x is not None:
      known = self._prep(x).detach().clone()
      if (
        known.ndim != 3
        or known.shape[0] != b
        or known.shape[1] <= length
        or known.shape[2] == 0
        or known.isinf().any()
        or known[:, length:].isnan().any()
      ):
        raise ValueError(
          f"x must be finite in the future with shape (B, L+H, K); got {known.shape}"
        )
      steps = known.shape[1] - length
      if horizon is None:
        horizon = steps
      elif horizon != steps:
        raise ValueError(
          f"horizon must match {steps} steps in x; got {horizon}"
        )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
      raise ValueError(f"horizon must be a positive integer; got {horizon}")
    self._history = hist.detach().masked_fill(missing, torch.nan)
    self._known = known
    self._b, self._h, self._d = b, horizon, 2
    self._backend, self._controls = backend, settings
    self._margin = SequenceMargin(
      backend=backend, transform="logit", eps=settings.eps
    )
    return self

  @classmethod
  def from_data(
    cls,
    data: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    backend: SequenceBackend,
    x: torch.Tensor | None = None,
    horizon: int | None = None,
    conditioning_history: torch.Tensor | None = None,
  ) -> Self:
    """Construct and bind a pair using the arguments of fit."""
    return cls().fit(
      data,
      controls,
      backend=backend,
      x=x,
      horizon=horizon,
      conditioning_history=conditioning_history,
    )

  def _eval(
    self, method: str, u: torch.Tensor, x: torch.Tensor | None
  ) -> torch.Tensor:
    values = self._inputs(u)
    shape = values.shape[:-1]
    d = self._history.shape[-1] - 2
    extra = None
    if d or x is not None:
      if x is None or x.shape != (*shape, d) or d == 0:
        raise ValueError(
          f"x must match {d} conditioning channels; got "
          f"{None if x is None else x.shape}"
        )
      extra = _pits(self._prep(x), self._controls.eps).reshape(-1, self._h, d)
    blocks = values.reshape(-1, self._h, 2)
    result = []
    for sl, origins in self._chunks_for(self._b, shape[1]):
      pair = _BoundPair(self, origins)
      context = None if extra is None else extra[sl].flatten(0, 1)
      result.append(getattr(pair, method)(blocks[sl].flatten(0, 1), x=context))
    return torch.cat(result).reshape(
      values.shape if method == "_directional_logs" else shape
    )

  def pdf_by_direction(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two unaveraged densities for checking agreement.

    Parameters
    ----------
    u : torch.Tensor
        Pair arguments of shape (B, S, H, 2).
    x : torch.Tensor, optional
        Conditioning-set PITs of shape (B, S, H, D).

    Returns
    -------
    v_given_u : torch.Tensor
        Second-coordinate density given the first, shape (B, S, H).
    u_given_v : torch.Tensor
        First-coordinate density given the second, shape (B, S, H).
    """
    densities = self._eval("_directional_logs", u, x).exp()
    return densities[..., 0], densities[..., 1]

  def sample(
    self, n: int, *, x: torch.Tensor | None = None, seeds: Sequence[int] = ()
  ) -> torch.Tensor:
    """Draw the second coordinate conditional on a uniform first one.

    Parameters
    ----------
    n : int
        Number of draws per origin and lead.
    x : torch.Tensor, optional
        Conditioning-set PITs of shape (B, n, H, D).
    seeds : sequence of int, optional
        One seed for the entire block.

    Returns
    -------
    torch.Tensor
        Draws of shape (B, n, H, 2).
    """
    u = self._uniforms(n, seeds)
    return torch.stack((u[..., 0], self.hinv1(u, x=x)), -1)

  def logpdf(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Return log densities of the arithmetic average."""
    return self._eval("_log_density", u, x)

  def pdf(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Return arithmetic means of the directional densities."""
    return self._eval("pdf", u, x)

  def cdf(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Integrate both conditional distributions over the rectangle."""
    return self._eval("cdf", u, x)

  def hfunc1(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Evaluate the second conditional rank given the first coordinate."""
    return self._eval("hfunc1", u, x)

  def hfunc2(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Evaluate the first conditional rank given the second coordinate."""
    return self._eval("hfunc2", u, x)

  def hinv1(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Invert the second coordinate given the first coordinate."""
    return self._eval("hinv1", u, x)

  def hinv2(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Invert the first coordinate given the second coordinate."""
    return self._eval("hinv2", u, x)


class _BoundPair(TensorPlacement, BicopBase[torch.Tensor]):
  """A single continuous cascade chunk with one table per direction."""

  supports_covariates = True
  supports_weights = False

  def __init__(
    self, pair: SequenceRosenblattBicop, origins: torch.Tensor
  ) -> None:
    self._set_placement(pair._device)
    self._pair = pair
    self._origins = origins
    self._tables: dict[int, tuple[torch.Tensor, ForecastDistribution]] = {}

  def _direction(
    self, u: torch.Tensor, x: torch.Tensor | None, given: int, method: str
  ) -> torch.Tensor:
    pair = self._pair
    hist = pair._history
    n, h = self._origins.numel(), pair._h
    if u.shape != (n * h, 2):
      raise RuntimeError(
        "The pair cascade must preserve complete forecast blocks"
      )
    if (0 if x is None else x.shape[-1]) != hist.shape[-1] - 2:
      raise RuntimeError("The pair cascade must preserve the conditioning set")
    queries = u[:, given : given + 1]
    if x is not None:
      queries = torch.cat([queries, x], dim=1)
    queries = queries.reshape(n, h, -1)
    cached = self._tables.get(given)
    if cached is None or not torch.equal(cached[0], queries):
      past = hist.index_select(0, self._origins)
      known = pair._known
      context = SequenceContext(
        target_history=past[:, :, 1 - given],
        known_covariates=None
        if known is None
        else known.index_select(0, self._origins),
        conditioning_history=torch.cat(
          [past[:, :, given : given + 1], past[:, :, 2:]], dim=-1
        ),
        queries=queries,
      )
      dist = pair._margin.forecast(context, horizon=h)
      self._tables[given] = (queries.clone(), dist)
    else:
      dist = cached[1]
    value = u[:, 1 - given].reshape(n, h)
    result: torch.Tensor = getattr(dist, method)(value)
    if method != "logpdf":
      eps = pair._controls.eps
      if (
        not torch.isfinite(result).all() or ((result < 0) | (result > 1)).any()
      ):
        raise ValueError("Conditional probabilities must lie in [0, 1]")
      result = result.clamp(eps, 1 - eps)
    return result.flatten()

  def _directional_logs(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return torch.stack(
      [self._direction(u, x, given, "logpdf") for given in (0, 1)], -1
    )

  def _log_density(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    logs = self._directional_logs(u, x=x)
    return torch.logaddexp(logs[:, 0], logs[:, 1]) - math.log(2.0)

  def _pdf_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return self._log_density(u, x=x).exp()

  def _hfunc1_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return self._direction(u, x, 0, "cdf")

  def _hfunc2_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return self._direction(u, x, 1, "cdf")

  def _hinv1_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return self._direction(u, x, 0, "icdf")

  def _hinv2_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    return self._direction(u, x, 1, "icdf")

  def _cdf_raw(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    count = self._pair._controls.cdf_n_int
    t = (torch.arange(count, dtype=u.dtype, device=u.device) + 0.5) / count
    out = torch.zeros_like(u[:, 0])
    h = self._pair._h
    for given in (0, 1):
      # Each quadrature point defines a separate multihorizon query.
      points = u.reshape(-1, 1, h, 2).expand(-1, count, -1, -1).clone()
      points[..., given] *= t[:, None]
      extra = (
        None
        if x is None
        else x.reshape(-1, 1, h, x.shape[-1]).expand(-1, count, -1, -1)
      )
      ranks = []
      for sl, ids in self._pair._chunks_for(self._origins.numel(), count):
        pair = _BoundPair(self._pair, self._origins[ids])
        cond = None if extra is None else extra.flatten(0, 1)[sl].flatten(0, 1)
        ranks.append(
          pair._direction(
            points.flatten(0, 1)[sl].flatten(0, 1), cond, given, "cdf"
          )
        )
      out += (
        u[:, given] * torch.cat(ranks).reshape(-1, count, h).mean(1).flatten()
      )
    return out / 2
