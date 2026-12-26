"""Effect shapes, the dependence index, and the per-tree Kendall's tau bands.

Every effect on the dependence enters through an index ``s`` in ``[0, 1]``
and a shape ``r`` drawn from :data:`SHAPES`:

* linear, ``r(s) = s``;
* sinusoidal, ``r(s) = (1 + sin 2 pi s) / 2``;
* quadratic, ``r(s) = (2 s - 1)^2``;
* constant, ``r(s) = 1/2``.

Each maps ``[0, 1]`` into ``[0, 1]``, so a quantity
``lo + (hi - lo) r(s)`` never leaves ``[lo, hi]``. A Kendall's tau in tree
``l`` (1-indexed) is ``|tau| = TAU_MIN + (tau_max(l) - TAU_MIN) r(s)`` with
``tau_max(l) = max(TAU_MIN, TAU_MAX ** l)``. The covariates' index is
``s_x = (x2 + x3) / 2``.
"""

from __future__ import annotations

import math

import numpy as np

#: The shapes an edge or a parameter draws from, in the order it draws them
#: by index; the order is part of every truth's seed.
SHAPES: tuple[str, ...] = ("linear", "sinusoidal", "quadratic", "constant")

#: The lower end of every Kendall's tau band.
TAU_MIN: float = 0.05

#: The upper end of tree 1's band. Above it the h-function cascade saturates
#: near tau = 0.9 and exact densities underflow.
TAU_MAX: float = 0.70


def shape(name: str, s: np.ndarray) -> np.ndarray:
  """``r(s)`` for the shape ``name``.

  Parameters
  ----------
  name : str
      One of :data:`SHAPES`.
  s : numpy.ndarray
      The index, in ``[0, 1]``.

  Returns
  -------
  numpy.ndarray
      Values in ``[0, 1]``, the shape of ``s``.
  """
  s = np.asarray(s, dtype=np.float64)
  match name:
    case "linear":
      r = s
    case "sinusoidal":
      r = 0.5 * (1.0 + np.sin(2.0 * math.pi * s))
    case "quadratic":
      r = (2.0 * s - 1.0) ** 2
    case "constant":
      r = np.full_like(s, 0.5)
    case _:
      raise ValueError(f"shape must be one of {SHAPES}; got {name!r}")
  return np.clip(r, 0.0, 1.0)


def tau_max(tree: int) -> float:
  """Upper end of tree ``tree``'s band, ``max(TAU_MIN, TAU_MAX ** tree)``.

  Parameters
  ----------
  tree : int
      The 1-indexed tree.

  Returns
  -------
  float
      The upper end.
  """
  if tree < 1:
    raise ValueError(f"tree must be >= 1 (1-indexed); got {tree}")
  return max(TAU_MIN, float(TAU_MAX**tree))


def in_range(lo: float, hi: float, name: str, s: np.ndarray) -> np.ndarray:
  """``lo + (hi - lo) r(s)``: a shape mapped onto ``[lo, hi]``.

  Parameters
  ----------
  lo, hi : float
      The range.
  name : str
      One of :data:`SHAPES`.
  s : numpy.ndarray
      The index, in ``[0, 1]``.

  Returns
  -------
  numpy.ndarray
      The shape of ``s``.
  """
  return lo + (hi - lo) * shape(name, s)


def covariate_index(x: np.ndarray) -> np.ndarray:
  """``s_x = (x2 + x3) / 2``, the index the dependence moves with.

  Parameters
  ----------
  x : numpy.ndarray
      Covariates, ``(n, p)`` with ``p >= 3``.

  Returns
  -------
  numpy.ndarray
      ``(n,)``.
  """
  return 0.5 * (x[:, 1] + x[:, 2])
