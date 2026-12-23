"""Vine structures in R's VineCopula convention, and their edges.

A vine fitted in R through VineCopula or gamCopula is exchanged as an R-vine
matrix in that package's convention. pyvinecopulib writes the matrix with its
natural order on the antidiagonal, tree ``t`` in row ``t`` from the top;
VineCopula writes it lower triangular, its order on the diagonal, tree ``t``
in row ``t`` from the bottom. Each is the other turned upside down. Two
matrices can encode one vine, so structures are compared by :func:`edges`.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pyvinecopulib as pv

#: An edge of a vine: its conditioned pair and its conditioning set.
Edge = tuple[frozenset[int], frozenset[int]]


def to_vinecopula(structure: pv.RVineStructure) -> np.ndarray:
  """``structure``'s R-vine matrix in VineCopula's convention.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure
      The structure.

  Returns
  -------
  numpy.ndarray
      The ``(d, d)`` lower-triangular integer matrix.
  """
  return np.asarray(structure.matrix, dtype=np.int64)[::-1].copy()


def from_vinecopula(matrix: np.ndarray) -> pv.RVineStructure:
  """The structure an R-vine matrix in VineCopula's convention encodes.

  Parameters
  ----------
  matrix : numpy.ndarray
      A ``(d, d)`` lower-triangular R-vine matrix.

  Returns
  -------
  pyvinecopulib.RVineStructure
      The structure, which pyvinecopulib validates.
  """
  flipped = np.asarray(matrix, dtype=np.uint64)[::-1]
  return pv.RVineStructure.from_matrix(np.asfortranarray(flipped))


def edges(structure: pv.RVineStructure) -> set[Edge]:
  """A vine's edges, each as (conditioned pair, conditioning set).

  Two R-vine matrices can encode one vine, so structures are compared by
  their edges.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure
      The structure.

  Returns
  -------
  set of tuple
      One ``(frozenset, frozenset)`` per edge, over every tree.
  """
  # pyvinecopulib's compiled `get_trees` is untyped here.
  trees = cast("list[list[tuple[int, int, list[int]]]]", structure.get_trees())
  return {
    (frozenset((a, b)), frozenset(conditioning))
    for tree in trees
    for a, b, conditioning in tree
  }
