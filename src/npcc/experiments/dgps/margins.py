"""Location-scale conditional margins with exact cdf, log density and quantile.

Variable ``j`` given ``X = x`` is ``Y_j = mu_j(x) + sigma_j(x) eps_j`` with

* ``mu_j(x) = a_j (x1 - 1/2)``, ``a_j ~ Unif[-a_max, a_max]``;
* ``sigma_j(x) = exp(b_j (x3 - 1/2))``, ``b_j ~ Unif[-b_max, b_max]``;
* ``eps_j`` standardized (mean 0, variance 1) and cycling over
  :data:`NOISES`: a standard normal, a Student t with 5 degrees of freedom
  scaled by ``sqrt(3/5)``, and a skew-normal with shape ``alpha = 4``
  centered and scaled by its mean ``delta sqrt(2/pi)`` and standard deviation
  ``sqrt(1 - 2 delta^2/pi)``, ``delta = alpha / sqrt(1 + alpha^2)``.

**Skew-normal cdf.** ``F(z) = Phi(z) - 2 T(z, alpha)`` with Owen's ``T``
loses all relative accuracy in the light left tail, where both terms are
close to ``Phi(z)`` and their difference is many orders smaller. Below
``z = -0.5`` the log cdf is instead ``log(2 phi(z) Phi(alpha z))`` plus
the log of an adaptive quadrature of the density ratio over ``(-inf, z]``,
which never forms that difference. The survival function
``Phi(-z) + 2 T(z, alpha)`` is a sum of positive terms and is accurate
everywhere. The quantile solves ``log F = log u`` (``u < 1/2``) or
``log S = log(1 - u)`` by Newton's method inside a bisection bracket.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import integrate, special

#: The standardized error laws, in the order margin ``j`` cycles through.
NOISES: tuple[str, ...] = ("normal", "student5", "skewnormal4")

_T_DF: float = 5.0
_T_SCALE: float = math.sqrt((_T_DF - 2.0) / _T_DF)
_SN_ALPHA: float = 4.0
_SN_DELTA: float = _SN_ALPHA / math.sqrt(1.0 + _SN_ALPHA**2)
_SN_MEAN: float = _SN_DELTA * math.sqrt(2.0 / math.pi)
_SN_SD: float = math.sqrt(1.0 - 2.0 * _SN_DELTA**2 / math.pi)
# Below this the Owen's T difference is replaced by quadrature. Owen's T is
# accurate to ~1e-17 absolute, and F(-0.5) is about 1e-3 at alpha = 4, so the
# difference keeps a relative error near 1e-13 wherever it is used.
_SN_SPLIT: float = -0.5
_LOG2: float = math.log(2.0)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)


def _log_phi(z: np.ndarray) -> np.ndarray:
  return -0.5 * z * z - _HALF_LOG_2PI


def _sn_log_density(z: np.ndarray) -> np.ndarray:
  """Log density of the unit skew-normal with shape ``_SN_ALPHA``."""
  return _LOG2 + _log_phi(z) + special.log_ndtr(_SN_ALPHA * z)


def _sn_left_tail_logcdf(z: float) -> float:
  """``log F(z)`` by quadrature of ``f(t) / f(z)`` over ``t <= z``."""
  ref = float(_sn_log_density(np.array(z)))

  def ratio(s: float) -> float:
    t = np.array(z - s)
    return float(np.exp(_sn_log_density(t) - ref))

  # The ratio decays at least like exp(-(1 + alpha^2) |z| s), so a scale of
  # 1 / ((1 + alpha^2) max(|z|, 1)) is where its mass sits.
  scale = 1.0 / ((1.0 + _SN_ALPHA**2) * max(abs(z), 1.0))
  head, _ = integrate.quad(ratio, 0.0, 50.0 * scale, epsabs=0.0, epsrel=1e-13)
  tail, _ = integrate.quad(
    ratio, 50.0 * scale, np.inf, epsabs=0.0, epsrel=1e-10
  )
  return ref + math.log(head + tail)


def sn_logcdf(z: np.ndarray) -> np.ndarray:
  """Log cdf of the unit (unstandardized) skew-normal with shape 4.

  Parameters
  ----------
  z : numpy.ndarray
      Points, any shape.

  Returns
  -------
  numpy.ndarray
      ``log F(z)``, the shape of ``z``.
  """
  z = np.asarray(z, dtype=np.float64)
  out = np.empty_like(z)
  right = z >= _SN_SPLIT
  zr = z[right]
  out[right] = np.log(special.ndtr(zr) - 2.0 * special.owens_t(zr, _SN_ALPHA))
  out[~right] = [_sn_left_tail_logcdf(float(v)) for v in z[~right]]
  return out


def sn_logsf(z: np.ndarray) -> np.ndarray:
  """Log survival function of the unit skew-normal with shape 4.

  Parameters
  ----------
  z : numpy.ndarray
      Points, any shape.

  Returns
  -------
  numpy.ndarray
      ``log(1 - F(z))``, the shape of ``z``.
  """
  z = np.asarray(z, dtype=np.float64)
  return np.log(special.ndtr(-z) + 2.0 * special.owens_t(z, _SN_ALPHA))


def sn_ppf(u: np.ndarray) -> np.ndarray:
  """Quantile function of the unit skew-normal with shape 4.

  Parameters
  ----------
  u : numpy.ndarray
      Probabilities in ``(0, 1)``, any shape.

  Returns
  -------
  numpy.ndarray
      ``F^{-1}(u)``, the shape of ``u``, solved to an absolute error of
      ``1e-12`` in the log probability, or to a relative step of ``1e-14``.
  """
  u = np.asarray(u, dtype=np.float64)
  shape = u.shape
  u = u.ravel()
  lower = u < 0.5
  target = np.where(lower, np.log(u), np.log1p(-u))
  lo = np.full_like(u, -40.0)
  hi = np.full_like(u, 40.0)
  # A normal start, shifted to the skew-normal's mean and scale.
  z = _SN_MEAN + _SN_SD * special.ndtri(u)
  active = np.arange(u.size)
  for _ in range(200):
    if active.size == 0:
      break
    za, low, tgt = z[active], lower[active], target[active]
    logp = np.empty_like(za)
    logp[low] = sn_logcdf(za[low])
    logp[~low] = sn_logsf(za[~low])
    g = logp - tgt
    # g increases in z on the lower branch and decreases on the upper one.
    above = np.where(low, g > 0.0, g < 0.0)
    hi[active] = np.where(above, np.minimum(hi[active], za), hi[active])
    lo[active] = np.where(above, lo[active], np.maximum(lo[active], za))
    # d/dz log F = f / F and d/dz log S = -f / S.
    rate = np.exp(_sn_log_density(za) - logp)
    slope = np.where(low, rate, -rate)
    with np.errstate(divide="ignore", invalid="ignore"):
      newton = za - g / slope
    la, ha = lo[active], hi[active]
    inside = np.isfinite(newton) & (newton > la) & (newton < ha)
    # The log probability itself carries an error near 1e-13, so a Newton
    # step of a few float64 spacings of z also ends the search.
    step = np.abs(newton - za)
    tiny_step = inside & (step <= 1e-14 * np.maximum(1.0, np.abs(za)))
    done = (np.abs(g) <= 1e-12) | tiny_step
    z[active] = np.where(done, za, np.where(inside, newton, 0.5 * (la + ha)))
    active = active[~done]
  return z.reshape(shape)


def _noise_logpdf(kind: str, e: np.ndarray) -> np.ndarray:
  match kind:
    case "normal":
      return _log_phi(e)
    case "student5":
      t = e / _T_SCALE
      logc = (
        special.gammaln(0.5 * (_T_DF + 1.0))
        - special.gammaln(0.5 * _T_DF)
        - 0.5 * math.log(_T_DF * math.pi)
      )
      return (
        logc
        - 0.5 * (_T_DF + 1.0) * np.log1p(t * t / _T_DF)
        - math.log(_T_SCALE)
      )
    case "skewnormal4":
      return _sn_log_density(_SN_MEAN + _SN_SD * e) + math.log(_SN_SD)
    case _:
      raise ValueError(f"noise must be one of {NOISES}; got {kind!r}")


def _noise_cdf(kind: str, e: np.ndarray) -> np.ndarray:
  match kind:
    case "normal":
      return special.ndtr(e)
    case "student5":
      return special.stdtr(_T_DF, e / _T_SCALE)
    case "skewnormal4":
      z = _SN_MEAN + _SN_SD * e
      lower = sn_logcdf(np.minimum(z, 0.0))
      upper = sn_logsf(np.maximum(z, 0.0))
      return np.where(z < 0.0, np.exp(lower), -np.expm1(upper))
    case _:
      raise ValueError(f"noise must be one of {NOISES}; got {kind!r}")


def _noise_ppf(kind: str, u: np.ndarray) -> np.ndarray:
  match kind:
    case "normal":
      return special.ndtri(u)
    case "student5":
      return _T_SCALE * special.stdtrit(_T_DF, u)
    case "skewnormal4":
      return (sn_ppf(u) - _SN_MEAN) / _SN_SD
    case _:
      raise ValueError(f"noise must be one of {NOISES}; got {kind!r}")


#: Upper end of the open unit interval in float64: ``1 - 2^-53``.
_U_HI: float = 1.0 - 2.0**-53
_U_LO: float = float(np.finfo(np.float64).tiny)


def clip_open(u: np.ndarray) -> np.ndarray:
  """Clip probabilities into the open unit interval representable in float64.

  Parameters
  ----------
  u : numpy.ndarray
      Probabilities in ``[0, 1]``.

  Returns
  -------
  numpy.ndarray
      ``u`` clipped to ``[tiny, 1 - 2^-53]``.
  """
  return np.clip(u, _U_LO, _U_HI)


@dataclass(frozen=True)
class LocationScaleMargins:
  """The ``d`` true margins of one truth.

  Attributes
  ----------
  location_slopes : tuple of float
      ``a_j``, one per variable.
  log_scale_slopes : tuple of float
      ``b_j``, one per variable.
  noises : tuple of str
      Each variable's error law, from :data:`NOISES`.
  """

  location_slopes: tuple[float, ...]
  log_scale_slopes: tuple[float, ...]
  noises: tuple[str, ...]

  @property
  def d(self) -> int:
    """The number of variables."""
    return len(self.noises)

  def _location_scale(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(self.location_slopes)
    b = np.asarray(self.log_scale_slopes)
    mu = (x[:, :1] - 0.5) * a
    sigma = np.exp((x[:, 2:3] - 0.5) * b)
    return mu, sigma

  def cdf(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """True PITs ``F_j(y_j | x)``, clipped into the open unit interval.

    Parameters
    ----------
    y : numpy.ndarray
        Observations, ``(n, d)``.
    x : numpy.ndarray
        Covariates, ``(n, p)`` with ``p >= 3``: ``x1`` moves the location
        and ``x3`` the scale.

    Returns
    -------
    numpy.ndarray
        ``(n, d)``.
    """
    mu, sigma = self._location_scale(x)
    e = (y - mu) / sigma
    out = np.empty_like(e)
    for j, kind in enumerate(self.noises):
      out[:, j] = _noise_cdf(kind, e[:, j])
    return clip_open(out)

  def logpdf(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per-variable log densities ``log f_j(y_j | x)``.

    Parameters
    ----------
    y : numpy.ndarray
        Observations, ``(n, d)``.
    x : numpy.ndarray
        Covariates, ``(n, p)`` with ``p >= 3``.

    Returns
    -------
    numpy.ndarray
        ``(n, d)``.
    """
    mu, sigma = self._location_scale(x)
    e = (y - mu) / sigma
    out = np.empty_like(e)
    for j, kind in enumerate(self.noises):
      out[:, j] = _noise_logpdf(kind, e[:, j])
    return out - np.log(sigma)

  def ppf(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Data-scale quantiles ``F_j^{-1}(u_j | x)``.

    Parameters
    ----------
    u : numpy.ndarray
        Probabilities, ``(n, d)``, in the open unit interval.
    x : numpy.ndarray
        Covariates, ``(n, p)`` with ``p >= 3``.

    Returns
    -------
    numpy.ndarray
        ``(n, d)``.
    """
    mu, sigma = self._location_scale(x)
    e = np.empty_like(u)
    for j, kind in enumerate(self.noises):
      e[:, j] = _noise_ppf(kind, u[:, j])
    return mu + sigma * e


def draw_margins(
  d: int,
  rng: np.random.Generator,
  *,
  location_slope_max: float = 2.0,
  log_scale_slope_max: float = 1.0,
  noises: tuple[str, ...] = NOISES,
) -> LocationScaleMargins:
  """Draw the margin slopes of one truth.

  Parameters
  ----------
  d : int
      The number of variables.
  rng : numpy.random.Generator
      The truth's generator; ``d`` location slopes are drawn first, then
      ``d`` log-scale slopes.
  location_slope_max : float, default 2.0
      ``a_j ~ Unif[-location_slope_max, location_slope_max]``.
  log_scale_slope_max : float, default 1.0
      ``b_j ~ Unif[-log_scale_slope_max, log_scale_slope_max]``.
  noises : tuple of str, default NOISES
      The error laws variable ``j`` cycles through, ``noises[j % len]``.

  Returns
  -------
  LocationScaleMargins
      The margins.
  """
  for kind in noises:
    if kind not in NOISES:
      raise ValueError(f"noises must be drawn from {NOISES}; got {kind!r}")
  a = rng.uniform(-location_slope_max, location_slope_max, size=d)
  b = rng.uniform(-log_scale_slope_max, log_scale_slope_max, size=d)
  return LocationScaleMargins(
    location_slopes=tuple(float(v) for v in a),
    log_scale_slopes=tuple(float(v) for v in b),
    noises=tuple(noises[j % len(noises)] for j in range(d)),
  )


def as_numpy(t: torch.Tensor) -> np.ndarray:
  """A float64 NumPy view of a CPU tensor, detached.

  Parameters
  ----------
  t : torch.Tensor
      The tensor.

  Returns
  -------
  numpy.ndarray
      Its values in float64.
  """
  return t.detach().to(device="cpu", dtype=torch.float64).numpy()
