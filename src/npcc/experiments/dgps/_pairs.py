"""Kendall's tau to parameter maps for the five one-parameter pair families.

Every pair copula a truth uses is one of :data:`FAMILIES` in one of
:data:`ROTATIONS`, with a parameter that varies from row to row. The
parameter is a function of ``|tau|``; the sign of the dependence comes from
the rotation alone, so 90 and 270 degrees give negative dependence and 0 and
180 positive. Frank and the Gaussian are radially symmetric, so 180 degrees
is the identity for them and 90 or 270 degrees is a negated parameter, which
is how :func:`bicop_and_sign` hands them to pyvinecopulib (it refuses to
rotate a rotationless family).

Clayton, Gumbel and Gaussian invert in closed form. Frank and Joe do not:
their map is pyvinecopulib's own ``parameters_to_tau`` tabulated on a fine
parameter grid and inverted by monotone cubic interpolation. A truth is
defined by its parameters, so its density and sampler agree exactly whatever
the interpolation error; that error only moves the realized tau, by less
than ``1e-8``.
"""

from __future__ import annotations

import functools

import numpy as np
import pyvinecopulib as pv
from scipy.interpolate import PchipInterpolator

#: The pair families, in the order a truth draws them by index; the order is
#: part of every truth's seed.
FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "frank", "gaussian", "joe")

#: The rotations, in degrees, in the order a truth draws them by index.
ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)

#: The smallest ``|tau|`` the maps accept; the truths stay at 0.05 or above.
TABLE_TAU_MIN: float = 1e-4

#: The largest ``|tau|`` the maps accept; the truths stay at 0.70 or below.
TABLE_TAU_MAX: float = 0.85

_PV_FAMILY: dict[str, pv.BicopFamily] = {
  "clayton": pv.BicopFamily.clayton,
  "gumbel": pv.BicopFamily.gumbel,
  "frank": pv.BicopFamily.frank,
  "gaussian": pv.BicopFamily.gaussian,
  "joe": pv.BicopFamily.joe,
}

_ROTATIONLESS: frozenset[str] = frozenset({"frank", "gaussian"})


@functools.cache
def _tabulated(family: str) -> PchipInterpolator:
  """``|tau| -> parameter`` for ``family``, from pyvinecopulib's forward map."""
  match family:
    case "frank":
      grid = np.geomspace(5e-4, 60.0, 6000)
    case "joe":
      grid = 1.0 + np.geomspace(1e-5, 60.0, 6000)
    case _:
      raise ValueError(f"family must be 'frank' or 'joe'; got {family!r}")
  cop = pv.Bicop(_PV_FAMILY[family])
  tau = np.array([float(cop.parameters_to_tau(np.array([[t]]))) for t in grid])
  return PchipInterpolator(tau, grid)


def tau_to_parameter(family: str, tau: np.ndarray) -> np.ndarray:
  """The non-negative-dependence parameter of ``family`` at ``|tau|``.

  Parameters
  ----------
  family : str
      One of :data:`FAMILIES`.
  tau : numpy.ndarray
      Kendall's tau magnitudes in ``[TABLE_TAU_MIN, TABLE_TAU_MAX]``, any shape.

  Returns
  -------
  numpy.ndarray
      The parameters, the shape of ``tau``.
  """
  tau = np.asarray(tau, dtype=np.float64)
  lo, hi = (
    float(tau.min(initial=TABLE_TAU_MIN)),
    float(tau.max(initial=TABLE_TAU_MIN)),
  )
  if lo < TABLE_TAU_MIN or hi > TABLE_TAU_MAX:
    raise ValueError(
      f"tau must lie in [{TABLE_TAU_MIN}, {TABLE_TAU_MAX}]; got the range [{lo}, {hi}]"
    )
  match family:
    case "clayton":
      return 2.0 * tau / (1.0 - tau)
    case "gumbel":
      return 1.0 / (1.0 - tau)
    case "gaussian":
      return np.sin(0.5 * np.pi * tau)
    case "frank" | "joe":
      return np.asarray(_tabulated(family)(tau), dtype=np.float64)
    case _:
      raise ValueError(f"family must be one of {FAMILIES}; got {family!r}")


def bicop_and_sign(family: str, rotation: int) -> tuple[pv.Bicop, float]:
  """The pyvinecopulib carrier of one pair, and the sign of its parameter.

  Parameters
  ----------
  family : str
      One of :data:`FAMILIES`.
  rotation : int
      One of :data:`ROTATIONS`.

  Returns
  -------
  tuple of (pyvinecopulib.Bicop, float)
      A ``Bicop`` of the right family and rotation, to be evaluated with
      per-row ``parameters``, and the factor (``1.0`` or ``-1.0``) those
      parameters carry: ``-1.0`` only for a rotationless family at 90 or 270
      degrees.
  """
  if rotation not in ROTATIONS:
    raise ValueError(f"rotation must be one of {ROTATIONS}; got {rotation}")
  if family in _ROTATIONLESS:
    sign = -1.0 if rotation in (90, 270) else 1.0
    return pv.Bicop(_PV_FAMILY[family]), sign
  return pv.Bicop(_PV_FAMILY[family], rotation=rotation), 1.0
