"""The BB families' densities and h-functions in 300-digit arithmetic.

pyvinecopulib 1.0.0's BB1, BB6, BB7 and BB8 return NaN, a density at the
floor of ``float64`` or a saturated h-function at arguments inside
``[1e-6, 1 - 1e-6]`` (``reproducer.py``). This module gives the exact
values there, for the screen's "with the BB families" arms
(``screen_corrected.py``) and for the reproducer.

Each copula is Archimedean with generator ``phi`` and inverse ``psi``,
``C(u, v) = psi(phi(u) + phi(v))``, written in pyvinecopulib's
parametrization (after Experiments' ``library-densities/acc.py`` and
``exact.py``, 2026-12-25). The density is the mixed central difference of
``C`` and an h-function its one-sided central difference, both with steps
of ``1e-40`` relative to the distance to the boundary, in 300-digit
arithmetic, so that the error of either is far below ``float64``'s.

A rotation follows pyvinecopulib's convention, checked by
:func:`check_rotation` against the library at an interior point: by 90
degrees, ``c(1 - u, v)``; by 180, ``c(1 - u, 1 - v)``; by 270,
``c(u, 1 - v)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np
import pyvinecopulib as pv

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

mp.mp.dps = 300
BB = ("bb1", "bb6", "bb7", "bb8")


def _generator(
  family: str, params: Sequence[float]
) -> tuple[Callable[[mp.mpf], mp.mpf], Callable[[mp.mpf], mp.mpf]]:
  """The generator and its inverse of a BB family."""
  t, d = (mp.mpf(float(p)) for p in params)
  if family == "bb1":
    return (lambda s: (s**-t - 1) ** d), (
      lambda y: (1 + y ** (1 / d)) ** (-1 / t)
    )
  if family == "bb6":
    return (lambda s: (-mp.log(1 - (1 - s) ** t)) ** d), (
      lambda y: 1 - (1 - mp.exp(-(y ** (1 / d)))) ** (1 / t)
    )
  if family == "bb7":
    return (lambda s: (1 - (1 - s) ** t) ** -d - 1), (
      lambda y: 1 - (1 - (1 + y) ** (-1 / d)) ** (1 / t)
    )
  if family == "bb8":
    k = 1 - (1 - d) ** t
    return (lambda s: -mp.log((1 - (1 - d * s) ** t) / k)), (
      lambda y: (1 - (1 - k * mp.exp(-y)) ** (1 / t)) / d
    )
  raise ValueError(f"family must be one of {BB}; got {family!r}")


def _cdf(family: str, params: Sequence[float]) -> Callable[..., mp.mpf]:
  phi, psi = _generator(family, params)
  return lambda a, b: psi(phi(a) + phi(b))


def _step(x: mp.mpf) -> mp.mpf:
  return min(x, 1 - x) * mp.mpf(10) ** -40


def _unrotated(rotation: int, u: float, v: float) -> tuple[mp.mpf, mp.mpf]:
  a, b = mp.mpf(float(u)), mp.mpf(float(v))
  return {0: (a, b), 90: (1 - a, b), 180: (1 - a, 1 - b), 270: (a, 1 - b)}[
    int(rotation)
  ]


def log_density(
  family: str, rotation: int, params: Sequence[float], u: float, v: float
) -> float:
  """The exact log density of a rotated BB copula at ``(u, v)``.

  Parameters
  ----------
  family : str
      ``"bb1"``, ``"bb6"``, ``"bb7"`` or ``"bb8"``.
  rotation : int
      0, 90, 180 or 270.
  params : sequence of float
      The two parameters, in pyvinecopulib's order.
  u, v : float
      The point.

  Returns
  -------
  float
      ``log c(u, v)``.
  """
  c = _cdf(family, params)
  a, b = _unrotated(rotation, u, v)
  h, k = _step(a), _step(b)
  mixed = (
    c(a + h, b + k) - c(a + h, b - k) - c(a - h, b + k) + c(a - h, b - k)
  ) / (4 * h * k)
  return float(mp.log(mp.re(mixed)))


def hfunc(
  family: str,
  rotation: int,
  params: Sequence[float],
  u: float,
  v: float,
  which: int,
) -> float:
  """The exact h-function of a rotated BB copula at ``(u, v)``.

  Parameters
  ----------
  family : str
      ``"bb1"``, ``"bb6"``, ``"bb7"`` or ``"bb8"``.
  rotation : int
      0, 90, 180 or 270.
  params : sequence of float
      The two parameters, in pyvinecopulib's order.
  u, v : float
      The point.
  which : int
      1 for ``hfunc1``, ``P(V <= v | U = u)``; 2 for ``hfunc2``,
      ``P(U <= u | V = v)``, as pyvinecopulib names them.

  Returns
  -------
  float
      The h-function's value.
  """
  c = _cdf(family, params)
  a, b = _unrotated(rotation, u, v)
  if which == 1:
    h = _step(a)
    value = (c(a + h, b) - c(a - h, b)) / (2 * h)
    flip = rotation in (180, 270)
  else:
    k = _step(b)
    value = (c(a, b + k) - c(a, b - k)) / (2 * k)
    flip = rotation in (90, 180)
  return float(1 - value if flip else value)


def check_rotation(
  family: str, rotation: int, params: Sequence[float]
) -> float:
  """The largest gap from pyvinecopulib at two interior points.

  Parameters
  ----------
  family : str
      A BB family.
  rotation : int
      0, 90, 180 or 270.
  params : sequence of float
      The two parameters.

  Returns
  -------
  float
      The largest absolute gap in log density and in either h-function.
  """
  bicop = pv.Bicop(
    family=getattr(pv.BicopFamily, family),
    rotation=int(rotation),
    parameters=np.asarray(params, dtype=np.float64).reshape(-1, 1),
  )
  gaps = []
  for u, v in ((0.3, 0.62), (0.81, 0.37)):
    x = np.array([[u, v]])
    gaps.append(
      abs(
        float(np.log(bicop.pdf(x))[0])
        - log_density(family, rotation, params, u, v)
      )
    )
    gaps.append(
      abs(
        float(bicop.hfunc1(x)[0]) - hfunc(family, rotation, params, u, v, 1)
      )
    )
    gaps.append(
      abs(
        float(bicop.hfunc2(x)[0]) - hfunc(family, rotation, params, u, v, 2)
      )
    )
  return max(gaps)
