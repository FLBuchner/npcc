"""pyvinecopulib 1.0.0's BB families inside [1e-6, 1 - 1e-6]: a reproducer.

Usage::

    python reproducer.py

prints, per case, the family, rotation, parameters, point, pyvinecopulib's
value and the exact one (``exact_bb.py``, 300-digit arithmetic; for BB1 at
``theta = 0``, its limit, Gumbel's copula, in closed form). Every point
lies inside ``[1e-6, 1 - 1e-6]``, where npcc's pair copulas clamp their
arguments, so clamping does not remove any of these values. The cases:

- BB1 at ``theta = 0``, the lower bound of its first parameter, where it
  is Gumbel's copula: NaN everywhere, (0.5, 0.5) included, while its
  h-functions return the independence copula's.
- BB1 at ``theta = 1e-12``, rotated by 270 degrees, as selected in S1 cell
  ``iid__mixture-4db11428.6b53d86b__d10__n1000__tabpfn-quantiles__pf5__r5``
  (theta printed as 0.0): NaN near the edges, at that cell's points; at
  ``theta = 1e-8`` finite, but still about ``1e-4`` off in log density.
- BB1, BB6 and BB7 at stronger dependence, found by Experiments
  (``library-densities/``, 2026-12-25): NaN, a density at the floor of
  ``float64`` (log about -708) where the exact one is moderate, and a
  finite density with the wrong value.
- BB8 at ``delta = 1``, where it is Joe's copula: ``hfunc1`` returns 1
  where Joe's returns ``1e-5``.

``Bicop.select`` and ``Bicop.loglik`` skip a point whose density is NaN,
so a broken family can win a selection; npcc leaves the four BB families
out of every constant vine's candidates
(:data:`npcc.experiments.constant.EXCLUDED_FAMILIES`).
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pyvinecopulib as pv

from exact_bb import check_rotation, hfunc, log_density

F = pv.BicopFamily
S1_POINTS = (
  (0.682903281581087, 1.607130157832426e-05),
  (0.9999407189645597, 3.598521535919108e-05),
  (0.056710536175222745, 5.793382167984579e-05),
)


def gumbel_log_density(theta: float, u: float, v: float) -> float:
  """Gumbel's log copula density in closed form, 50 digits."""
  with mp.workdps(50):
    t, a, b = mp.mpf(theta), mp.mpf(u), mp.mpf(v)
    x, y = -mp.log(a), -mp.log(b)
    big = x**t + y**t
    return float(
      -(big ** (1 / t))
      - mp.log(a * b)
      + (t - 1) * mp.log(x * y)
      + (2 / t - 2) * mp.log(big)
      + mp.log(1 + (t - 1) * big ** (-1 / t))
    )


def bicop(family: str, rotation: int, params: tuple[float, ...]) -> pv.Bicop:
  """pyvinecopulib's copula."""
  return pv.Bicop(
    family=getattr(F, family),
    rotation=rotation,
    parameters=np.asarray(params, dtype=np.float64).reshape(-1, 1),
  )


def row(
  family: str,
  rotation: int,
  params: tuple[float, ...],
  point: tuple[float, float],
  what: str,
  library: float,
  exact: float,
) -> None:
  """Print one case."""
  print(
    f"{family:5s} rot {rotation:3d} params {params!s:22s} "
    f"at ({point[0]:.16g}, {point[1]:.16g}) {what:13s} "
    f"library {library:.10g}  exact {exact:.10g}"
  )


def main() -> None:
  """Print every case."""
  print("pyvinecopulib", pv.__version__)
  for family, rotation, params in (
    ("bb1", 270, (1e-8, 1.0766)),
    ("bb6", 0, (2.87, 1.46)),
    ("bb7", 0, (4.05, 3.0)),
    ("bb8", 0, (6.0, 1.0)),
  ):
    gap = check_rotation(family, rotation, params)
    print(f"check: {family} rot {rotation} {params} agrees to {gap:.1e}")
  delta = 1.0766
  for point in ((0.5, 0.5), (0.3, 0.62)):
    x = np.array([point])
    zero = bicop("bb1", 0, (0.0, delta))
    row(
      "bb1",
      0,
      (0.0, delta),
      point,
      "log density",
      float(np.log(zero.pdf(x))[0]),
      gumbel_log_density(delta, *point),
    )
    row(
      "bb1",
      0,
      (0.0, delta),
      point,
      "hfunc1",
      float(zero.hfunc1(x)[0]),
      float(bicop("gumbel", 0, (delta,)).hfunc1(x)[0]),
    )
  for theta in (1e-12, 1e-8):
    params = (theta, delta)
    for point in S1_POINTS:
      row(
        "bb1",
        270,
        params,
        point,
        "log density",
        float(np.log(bicop("bb1", 270, params).pdf(np.array([point])))[0]),
        log_density("bb1", 270, params, *point),
      )
  for family, params, point in (
    ("bb1", (6.84, 6.77), (1e-6, 1e-6)),
    ("bb7", (3.0, 4.0), (1 - 1e-6, 1 - 1e-6)),
    ("bb7", (4.05, 3.0), (0.9999, 0.9999)),
    ("bb6", (2.87, 1.46), (1e-6, 1 - 1e-6)),
  ):
    with np.errstate(divide="ignore", invalid="ignore"):
      library = float(np.log(bicop(family, 0, params).pdf(np.array([point])))[0])
    row(
      family,
      0,
      params,
      point,
      "log density",
      library,
      log_density(family, 0, params, *point),
    )
  point = (0.9999, 0.999)
  row(
    "bb8",
    0,
    (6.0, 1.0),
    point,
    "hfunc1",
    float(bicop("bb8", 0, (6.0, 1.0)).hfunc1(np.array([point]))[0]),
    hfunc("bb8", 0, (6.0, 1.0), *point, 1),
  )
  joe = float(bicop("joe", 0, (6.0,)).hfunc1(np.array([point]))[0])
  print(f"joe   rot   0 params (6.0,) hfunc1 there: library {joe:.10g}")


if __name__ == "__main__":
  main()
