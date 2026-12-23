"""The fold partition out-of-fold pseudo-observations are read through.

A copula is estimated from the probability integral transforms of the fitted
rows, and a backend that has a row's response in its context places that
response better than it places a new one. So each row's transform is read off
the backend fitted without it: the rows are split into folds, and each fold is
predicted by the backend fitted on the others.
"""

from __future__ import annotations

import torch

__all__ = ["PIT_FOLD_SEED", "check_pit_folds", "fold_assignment"]

#: Seed of the generator the fold partition is drawn from, so the same rows
#: always split the same way, whatever the global generators hold.
PIT_FOLD_SEED = 0


def check_pit_folds(pit_folds: int) -> None:
  """Refuse a fold count that is not a positive integer.

  Parameters
  ----------
  pit_folds : int
      Number of folds; ``1`` means no cross-fitting.

  Returns
  -------
  None

  Raises
  ------
  ValueError
      If ``pit_folds`` is not an integer of at least 1.
  """
  if type(pit_folds) is not int or pit_folds < 1:
    raise ValueError(
      f"pit_folds must be a positive integer; got {pit_folds!r}. Use 1 to "
      "read the fitted rows in sample."
    )


def fold_assignment(n: int, k: int) -> torch.Tensor:
  """Assign ``n`` rows to ``k`` folds of near-equal size, at random.

  A permutation drawn from a CPU generator seeded with
  :data:`PIT_FOLD_SEED` deals the rows to the folds in turn, so fold sizes
  differ by at most one and the partition depends on ``n`` and ``k`` alone.

  Parameters
  ----------
  n : int
      Number of rows.
  k : int
      Number of folds, between 1 and ``n``.

  Returns
  -------
  torch.Tensor, shape (n,)
      The fold of each row, as integers in ``0, ..., k - 1``, on the CPU.
  """
  generator = torch.Generator().manual_seed(PIT_FOLD_SEED)
  perm = torch.randperm(n, generator=generator)
  folds = torch.empty(n, dtype=torch.long)
  folds[perm] = torch.arange(n) % k
  return folds
