"""A conditional distribution read off a table of predicted quantiles.

A quantile backend predicts, for every conditioning row, the quantiles
``q_k = Q(alpha_k)`` of the modeled response ``z`` at fixed levels. This is
where such a table becomes a distribution -- a density, a distribution function
and a quantile function that agree with one another -- in three steps.

**The default levels are a normal grid.** ``alpha_k = Phi(t_k)`` with ``t_k`` equally
spaced on ``[-L, L]``. This is pyvinecopulib's grid for nonparametric pair
copulas, laid on the probability axis instead of the unit square: the levels
crowd into the tails, where a quantile function bends, and thin out in the
middle, where it does not. ``Q`` is interpolated linearly in ``t`` rather than
in ``alpha``, so between knots

    F(z) = Phi(t(z)),   f(z) = phi(t(z)) / Q'(t),   F^{-1}(p) = Q(Phi^{-1}(p))

hold exactly and in closed form: the density is the derivative of the
distribution function, the quantile function is its inverse, and a normal
distribution on the modeled scale -- a straight line in ``t`` -- is reproduced
exactly. Explicit native levels instead use their actual normal scores,
including unequal spacing; their endpoint probabilities determine each tail
mass separately. No native prediction is relabeled as a normal-grid level.

**The table is smoothed.** A fitted table is noisy across levels, the more so
when each level is a separate model, and the density -- ``phi(t)`` over the
slope between adjacent knots -- turns that noise into spikes and holes; sorting
a row whose quantiles crossed leaves cells of near-zero width and near-infinite
density. The sorted row is therefore fitted by penalized least squares: a
penalty on its second differences, and weights proportional to the precision
of a sample quantile, ``phi(t)^2 / (Phi(t) (1 - Phi(t)))``. The bandwidth is
``smoothing`` at the median and about three times that at the outermost
levels, which a per-level model estimates from a handful of observations; a
table from one joint model has little noise to remove and is barely changed.
A straight line in ``t`` -- a normal distribution on the modeled scale -- is
left exactly as it is. The smoothed slopes are floored at ``min_slope`` times
the row's mean slope and integrated back into a table anchored at its median.

**The tails carry exactly the mass the table leaves out.** The table spans the
levels ``[Phi(-L), Phi(L)]``, so ``Phi(-L)`` of mass lies beyond it on each
side, and it is placed according to the response's support:

- toward a *finite* end, uniformly on the response scale between that end and
  the outermost knot. This is the device pyvinecopulib's normal grid uses: the
  boundary takes the value at the last knot, so nothing is extrapolated;
- toward an *infinite* end, exponentially on the modeled scale. Its rate
  matches the density the outer few cells imply at the outermost knot, and is
  floored: those cells are the least reliable part of a fitted table, so the
  rate is read from several of them rather than from the last alone, and the
  density is continuous there only when they agree.

Every query lands in a cell or a tail, so the density is positive across the
whole support and no log-likelihood is ``-inf``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import cast

import torch

from npcc.core._transform import ResponseTransform, normal_cdf, normal_pdf

__all__ = ["QuantileTable", "normal_scores", "smoother"]

#: How many outer cells an exponential tail reads its rate from.
TAIL_CELLS: int = 3
#: The floor on that tail's slope, as a fraction of the row's mean slope.
TAIL_MIN_SLOPE: float = 0.25


def normal_scores(
  n: int,
  limit: float,
  *,
  device: str | torch.device | None = None,
  dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
  """Return ``n`` normal scores equally spaced on ``[-limit, limit]``.

  Parameters
  ----------
  n : int
      Number of scores.
  limit : float
      The outermost score.
  device : str or torch.device, optional
      Device of the result.
  dtype : torch.dtype, default=torch.float64
      Dtype of the result.

  Returns
  -------
  torch.Tensor
      The scores, shape ``(n,)``.
  """
  return torch.linspace(-limit, limit, n, dtype=dtype, device=device)


@lru_cache(maxsize=64)
def smoother(m: int, limit: float, bandwidth: float) -> torch.Tensor:
  """Return the smoothing matrix ``S``; ``q @ S.T`` smooths a table.

  ``S = (W + lam D'D)^-1 W``, where ``D`` takes second differences along the
  levels, ``W`` holds the weights ``phi(t)^2 / (Phi(t) (1 - Phi(t)))`` scaled
  to 1 at the median, and ``lam = (bandwidth / step)^4``, the penalty whose
  equivalent kernel is about ``bandwidth`` normal-score units wide where the
  weight is 1. ``D`` annihilates a straight line, so ``S`` reproduces one.

  Parameters
  ----------
  m : int
      Number of levels.
  limit : float
      The outermost normal score of the levels.
  bandwidth : float
      The smoother's bandwidth at the median, in normal-score units.

  Returns
  -------
  torch.Tensor
      ``S``, shape ``(m, m)``, ``float64`` on the CPU; cached, so callers
      copy it to their device rather than modify it.
  """
  t = normal_scores(m, limit)
  alpha = normal_cdf(t)
  weight = normal_pdf(t).square() / (alpha * (1.0 - alpha))
  w = torch.diag(weight / weight.max())
  step = 2.0 * limit / (m - 1)
  second = torch.diff(torch.eye(m, dtype=torch.float64), n=2, dim=0)
  penalty = (bandwidth / step) ** 4 * second.T @ second
  # torch's stubs leave linalg.solve's return untyped.
  return cast("torch.Tensor", torch.linalg.solve(w + penalty, w))


def native_smoother(
  levels: torch.Tensor, scores: torch.Tensor, bandwidth: float
) -> torch.Tensor:
  """Build the divided-difference smoother for an irregular grid.

  Parameters
  ----------
  levels : torch.Tensor
      Native probabilities.
  scores : torch.Tensor
      Normal scores of the probabilities.
  bandwidth : float
      Bandwidth in normal-score units.

  Returns
  -------
  torch.Tensor
      Square smoothing matrix on the grid's device.
  """
  weight = normal_pdf(scores).square() / (levels * (1.0 - levels))
  w = torch.diag(weight / weight.max())
  eye = torch.eye(len(levels), dtype=levels.dtype, device=levels.device)
  first = torch.diff(eye, dim=0) / torch.diff(scores).unsqueeze(1)
  widths = (scores[2:] - scores[:-2]) / 2.0
  second = torch.diff(first, dim=0) / widths.unsqueeze(1)
  penalty = bandwidth**4 * second.T @ second
  return cast("torch.Tensor", torch.linalg.solve(w + penalty, w))


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def cached_native_smoother(
  levels: tuple[float, ...],
  bandwidth: float,
  dtype: torch.dtype,
  device: torch.device,
) -> torch.Tensor:
  """Reuse the matrix across forecasts with the same native probabilities.

  Even when first requested under inference mode, the matrix must be a
  regular tensor so autograd can save it for differentiating quantiles.

  Parameters
  ----------
  levels : tuple of float
      Native probabilities in increasing order.
  bandwidth : float
      Bandwidth in normal-score units.
  dtype : torch.dtype
      Working precision of the quantile table.
  device : torch.device
      Placement of the quantile table.

  Returns
  -------
  torch.Tensor
      Shared smoothing matrix.
  """
  grid = torch.tensor(levels, dtype=dtype, device=device)
  scores = cast("torch.Tensor", torch.special.ndtri(grid))
  return native_smoother(grid, scores, bandwidth)


class QuantileTable:
  """A distribution per row, from quantiles at declared probability levels.

  Parameters
  ----------
  quantiles : torch.Tensor
      Predicted quantiles of the modeled response, shape ``(n, m)``, at the
      levels ``Phi(normal_scores(m, limit))``. Rows need not be sorted.
  limit : float
      The outermost normal score of the levels.
  transform : ResponseTransform
      The map from the response to the modeled scale.
  eps : float
      Distance the transform keeps from a finite end of the support.
  smoothing : float
      The smoother's bandwidth at the median, in normal-score units; ``0`` is
      none.
  min_slope : float
      Floor on every slope, as a fraction of the row's mean slope.
  levels : torch.Tensor, optional
      Actual strictly increasing probability levels, shape ``(m,)``, inside
      ``(0, 1)``. If omitted, use the normal grid described by ``limit``.
      Native levels use a divided-difference smoothing penalty, which leaves
      straight lines in normal scores unchanged.
  """

  def __init__(
    self,
    quantiles: torch.Tensor,
    *,
    limit: float,
    transform: ResponseTransform,
    eps: float,
    smoothing: float,
    min_slope: float,
    levels: torch.Tensor | None = None,
  ) -> None:
    q = torch.sort(quantiles, dim=1).values
    n_rows, m = q.shape
    if levels is None:
      scores = normal_scores(m, limit, device=q.device, dtype=q.dtype)
      step: float | torch.Tensor = 2.0 * limit / (m - 1)
      span: float | torch.Tensor = 2.0 * limit
      lower_mass = upper_mass = 0.5 * math.erfc(limit / math.sqrt(2.0))
    else:
      levels = levels.to(q)
      if (
        levels.ndim != 1
        or levels.numel() != m
        or m < 2
        or not bool(torch.isfinite(levels).all())
        or not bool(((levels > 0) & (levels < 1)).all())
        or not bool((torch.diff(levels) > 0).all())
      ):
        raise ValueError(
          "QuantileTable levels must be a strictly increasing vector in "
          f"(0, 1) with {m} entries; got {levels}"
        )
      scores = cast("torch.Tensor", torch.special.ndtri(levels))
      step = torch.diff(scores)
      span = scores[-1] - scores[0]
      lower_mass, upper_mass = levels[0].clone(), 1.0 - levels[-1]
    mid = m // 2

    fitted = q
    if smoothing > 0.0:
      if levels is None:
        fitted = q @ smoother(m, limit, smoothing).to(q).T
      else:
        # Differentiable grids need a fresh graph. Keep unusually large
        # matrices out of the cache so it holds at most 8 MiB in float64.
        if levels.requires_grad or m > 256:
          matrix = native_smoother(levels, scores, smoothing)
        else:
          matrix = cached_native_smoother(
            tuple(levels.tolist()), smoothing, q.dtype, q.device
          )
        fitted = q @ matrix.T

    slope = (fitted[:, 1:] - fitted[:, :-1]) / step
    mean_slope = (q[:, -1:] - q[:, :1]) / span
    # The last line of defense against a row with no spread at all, which a
    # relative floor cannot lift: below this a slope is rounding noise.
    resolution = torch.finfo(q.dtype).eps * (1.0 + q[:, mid : mid + 1].abs())

    slope = torch.maximum(
      slope, torch.maximum(min_slope * mean_slope, resolution)
    )

    knots = torch.cat(
      [torch.zeros_like(q[:, :1]), (slope * step).cumsum(dim=1)], dim=1
    )
    knots = knots - knots[:, mid : mid + 1] + fitted[:, mid : mid + 1]

    self._transform = transform
    self._eps = eps
    self._limit = limit
    self._uniform = levels is None
    self._step = 2.0 * limit / (m - 1)
    self._scores = scores
    self._knots = knots.contiguous()
    self._slope = slope
    self._n_rows = n_rows
    self._lower_mass = lower_mass
    self._upper_mass = upper_mass

    lo, hi = transform.support
    cells = min(TAIL_CELLS, m - 1)
    tail_floor = torch.maximum(TAIL_MIN_SLOPE * mean_slope, resolution)
    if levels is None:
      lower_density = upper_density = math.exp(
        -0.5 * limit * limit
      ) / math.sqrt(2.0 * math.pi)
    else:
      lower_density = normal_pdf(scores[0])
      upper_density = normal_pdf(scores[-1])
    tiny = torch.finfo(q.dtype).tiny

    self._lower_finite = math.isfinite(lo)
    if self._lower_finite:
      y_first = transform.inverse(knots[:, :1])
      self._lower_width = (y_first - lo).clamp_min(tiny)
    else:
      lower_slope = (knots[:, cells : cells + 1] - knots[:, :1]) / (
        cells * step if levels is None else scores[cells] - scores[0]
      )
      lower_slope = torch.maximum(lower_slope, tail_floor)
      self._lower_rate = lower_density / (lower_slope * lower_mass)

    self._upper_finite = math.isfinite(hi)
    if self._upper_finite:
      y_last = transform.inverse(knots[:, -1:])
      self._upper_width = (hi - y_last).clamp_min(tiny)
    else:
      upper_slope = (knots[:, -1:] - knots[:, -1 - cells : m - cells]) / (
        cells * step if levels is None else scores[-1] - scores[-1 - cells]
      )
      upper_slope = torch.maximum(upper_slope, tail_floor)
      self._upper_rate = upper_density / (upper_slope * upper_mass)

  @property
  def knots(self) -> torch.Tensor:
    """The regularized, strictly increasing table, shape ``(n, m)``."""
    return self._knots

  def _check_rows(self, values: torch.Tensor) -> None:
    if values.ndim != 2 or values.shape[0] != self._n_rows:
      raise ValueError(
        f"values must have shape ({self._n_rows}, k), one row per table row; "
        f"got {tuple(values.shape)}"
      )

  def _modeled(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip responses and map them to the modeled scale."""
    y_clip = self._transform.clip(y, self._eps)
    return y_clip, self._transform.forward(y_clip)

  def _interior(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal score and slope of the cell holding each ``z``."""
    m = self._knots.shape[1]
    index = torch.searchsorted(self._knots, z.contiguous())
    cell = (index - 1).clamp(0, m - 2)
    slope = self._slope.gather(1, cell)
    score = self._scores[cell] + (z - self._knots.gather(1, cell)) / slope
    return score, slope

  def cdf(self, y: torch.Tensor) -> torch.Tensor:
    """Evaluate the distribution function at responses ``y``.

    Parameters
    ----------
    y : torch.Tensor
        Responses, shape ``(n, k)``: row ``i`` is evaluated under table row
        ``i``.

    Returns
    -------
    torch.Tensor
        Probabilities, shape ``(n, k)``.
    """
    self._check_rows(y)
    _, z = self._modeled(y)
    score, _ = self._interior(z)
    out = normal_cdf(score)

    # A tail toward a finite end is linear on the response scale, so it reads
    # the response itself rather than its clipped stand-in: the clip exists
    # only to keep the map to the modeled scale finite.
    lo, hi = self._transform.support
    y_in = y.clamp(lo, hi)
    first, last = self._knots[:, :1], self._knots[:, -1:]
    lower_mass, upper_mass = self._lower_mass, self._upper_mass
    if self._lower_finite:
      lower = lower_mass * (y_in - lo) / self._lower_width
    else:
      lower = lower_mass * torch.exp(self._lower_rate * (z - first))
    if self._upper_finite:
      upper = 1.0 - upper_mass * (hi - y_in) / self._upper_width
    else:
      upper = 1.0 - upper_mass * torch.exp(-self._upper_rate * (z - last))

    out = torch.where(z < first, lower, out)
    return torch.where(z > last, upper, out)

  def pdf(self, y: torch.Tensor) -> torch.Tensor:
    """Evaluate the density at responses ``y``, on the response scale.

    Parameters
    ----------
    y : torch.Tensor
        Responses, shape ``(n, k)``: row ``i`` is evaluated under table row
        ``i``.

    Returns
    -------
    torch.Tensor
        Densities, shape ``(n, k)``.
    """
    self._check_rows(y)
    y_clip, z = self._modeled(y)
    score, slope = self._interior(z)
    jacobian = self._transform.jacobian(y_clip)
    out = normal_pdf(score) / slope * jacobian

    first, last = self._knots[:, :1], self._knots[:, -1:]
    lower_mass, upper_mass = self._lower_mass, self._upper_mass
    if self._lower_finite:
      lower = (lower_mass / self._lower_width).expand_as(out)
    else:
      rate = self._lower_rate
      lower = lower_mass * rate * torch.exp(rate * (z - first)) * jacobian
    if self._upper_finite:
      upper = (upper_mass / self._upper_width).expand_as(out)
    else:
      rate = self._upper_rate
      upper = upper_mass * rate * torch.exp(-rate * (z - last)) * jacobian

    out = torch.where(z < first, lower, out)
    out = torch.where(z > last, upper, out)
    lo, hi = self._transform.support
    return torch.where((y < lo) | (y > hi), torch.zeros_like(out), out)

  def icdf(self, p: torch.Tensor) -> torch.Tensor:
    """Evaluate the quantile function at levels ``p``, on the response scale.

    Parameters
    ----------
    p : torch.Tensor
        Levels strictly inside ``(0, 1)``, shape ``(n, k)``: row ``i`` is
        evaluated under table row ``i``.

    Returns
    -------
    torch.Tensor
        Responses, shape ``(n, k)``.
    """
    self._check_rows(p)
    m = self._knots.shape[1]
    score = torch.special.ndtri(p)
    if self._uniform:
      cell = torch.floor((score + self._limit) / self._step).long()
    else:
      cell = torch.searchsorted(self._scores, score.contiguous()) - 1
    cell = cell.clamp(0, m - 2)
    z = self._knots.gather(1, cell) + self._slope.gather(1, cell) * (
      score - self._scores[cell]
    )
    out = self._transform.inverse(z)

    lower_mass, upper_mass = self._lower_mass, self._upper_mass
    if self._lower_finite:
      lo = self._transform.support[0]
      lower = lo + p / lower_mass * self._lower_width
    else:
      lower = self._transform.inverse(
        self._knots[:, :1] + torch.log(p / lower_mass) / self._lower_rate
      )
    if self._upper_finite:
      hi = self._transform.support[1]
      upper = hi - (1.0 - p) / upper_mass * self._upper_width
    else:
      upper = self._transform.inverse(
        self._knots[:, -1:]
        - torch.log((1.0 - p) / upper_mass) / self._upper_rate
      )

    out = torch.where(score < self._scores[0], lower, out)
    return torch.where(score > self._scores[-1], upper, out)
