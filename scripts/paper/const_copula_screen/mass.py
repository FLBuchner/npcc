"""The constant copulas' mass over the unit cube, on grids at d = 3.

Usage::

    CUDA_VISIBLE_DEVICES="" python mass.py OUT.txt

fits the constant copulas of :mod:`npcc.experiments.constant` -- the vine
mixture under each criterion, the TLL vine and the Gaussian copula -- on
the screen's first d = 3 series truth (its training steps 64 to 1459,
seeds as in ``screen_criteria.py``), on the three vines, and integrates
each density over the unit cube twice: by Gauss-Hermite in normal scores
(``N`` nodes per axis), which reaches the corners, and by the midpoint rule
in the cube (``M`` points per axis). Every mass is printed with the
families of the mixture's pairs, the TLL pairs counted, and written to
``OUT.txt``. Nothing is fitted to a study's data.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pyvinecopulib as pv
import torch
from scipy import special

from npcc.experiments.constant import (
  CRITERIA,
  EPS,
  VINE,
  TreeVine,
  fit_constant,
)
from npcc.experiments.dgps import draw_series_dgp

N = 60
M = 100


def training() -> np.ndarray:
  """The screen's series truth at d = 3, rep 0: its training PITs."""
  g = torch.Generator().manual_seed(88_000_000 + 3)
  series = draw_series_dgp(3, seed=880_000_000 + 3)
  y, x = series.simulate(1825, g)
  u = series.one_step_law(y, x).margin_cdf(y)
  u = u if isinstance(u, np.ndarray) else u.numpy()
  return np.asarray(u[64:1460], dtype=np.float64)


def grids() -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Each grid's points in the cube and weights summing to one."""
  nodes, weights = np.polynomial.hermite_e.hermegauss(N)
  z = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1)
  w = np.einsum("i,j,k->ijk", weights, weights, weights).reshape(-1)
  mid = (np.arange(M) + 0.5) / M
  cube = np.stack(np.meshgrid(mid, mid, mid, indexing="ij"), -1)
  return {
    f"gauss-hermite {N}^3": (special.ndtr(z.reshape(-1, 3)), w / w.sum()),
    f"midpoint {M}^3": (cube.reshape(-1, 3), np.full(M**3, 1.0 / M**3)),
  }


def families(vines: tuple[TreeVine, ...]) -> str:
  """The pair families of every member, counted."""
  counts = Counter(
    str(pair.family).split(".")[-1]
    for v in vines
    for tree in v.pair_copulas
    for pair in tree
  )
  return ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))


def main() -> None:
  """Fit, integrate, print and write."""
  u = training()
  structures = [
    pv.RVineStructure.from_order(order)
    for order in ([1, 2, 3], [2, 1, 3], [1, 3, 2])
  ]
  lines = [
    f"training rows {len(u)}; structures: the three vines at d = 3; "
    f"clip {EPS:g}"
  ]
  points = grids()
  for criterion in CRITERIA:
    fitted = fit_constant(u, structures, criterion=criterion)
    lines.append(
      f"criterion {criterion}: vine pair families {families(fitted.members)}"
    )
    for grid, (at, w) in points.items():
      logs = fitted.logpdf(at)
      for arm, values in logs.items():
        if criterion != CRITERIA[0] and arm != VINE:
          continue
        mass = float(np.exp(values) @ w)
        lines.append(f"  {grid:<20} {arm:<10} mass {mass:.6f}")
  text = "\n".join(lines)
  print(text)
  with open(sys.argv[1], "w", encoding="utf-8") as out:
    out.write(text + "\n")


if __name__ == "__main__":
  main()
