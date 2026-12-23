"""Vine structures as R's VineCopula encodes them, and back."""

from __future__ import annotations

import numpy as np
import pytest
import pyvinecopulib as pv

from npcc.experiments import _external_vine


def _vinecopula_edges(matrix: np.ndarray) -> set[_external_vine.Edge]:
  """A matrix's edges as VineCopula reads it: column i, row k > i."""
  d = matrix.shape[0]
  return {
    (
      frozenset((int(matrix[i, i]), int(matrix[k, i]))),
      frozenset(int(v) for v in matrix[k + 1 :, i]),
    )
    for i in range(d - 1)
    for k in range(i + 1, d)
  }


@pytest.mark.parametrize("d", [3, 4, 5, 10])
def test_a_structure_has_its_edges_in_both_conventions(d: int) -> None:
  """R must be handed the vine it is meant to fit, not another one.

  Both packages encode a vine in a triangular matrix, but each reads its
  trees from the opposite end, so a matrix passed unconverted encodes a
  different vine on the same variables.
  """
  for seed in range(5):
    structure = pv.RVineStructure.sample(d, seeds=[seed + 1])
    matrix = _external_vine.to_vinecopula(structure)
    assert np.array_equal(matrix, np.tril(matrix))
    assert _vinecopula_edges(matrix) == _external_vine.edges(structure)
    back = _external_vine.from_vinecopula(matrix)
    assert np.array_equal(np.asarray(back.matrix), np.asarray(structure.matrix))
