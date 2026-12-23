"""The fold partition out-of-fold pseudo-observations are read through.

A copula is estimated from the probability integral transforms of the fitted
rows, and a backend that has a row's response in its context places that
response better than it places a new one. So each row's transform is read off
the backend fitted without it: the rows are split into folds, and each fold is
predicted by the backend fitted on the others.
"""

from __future__ import annotations

import torch

__all__ = ["PIT_FOLDS", "PIT_FOLD_SEED", "check_pit_folds", "fold_assignment"]

#: Default number of folds the fitted rows' transforms are cross-fitted over,
#: wherever a fold count is a setting.
PIT_FOLDS = 5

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


def fold_assignment(rows: torch.Tensor, k: int) -> torch.Tensor:
  """Assign rows to at most ``k`` folds, identical rows to the same fold.

  Rows that are equal in every column form a group, and the folds are drawn
  over groups: a row whose exact duplicate sat in another fold would be
  predicted by a model with its own response in the context. Groups are
  numbered by their first row, and a permutation drawn from a CPU generator
  seeded with :data:`PIT_FOLD_SEED` deals them to the folds in turn, so the
  number of groups per fold differs by at most one, and the partition
  depends on the rows' values and ``k`` alone. Without duplicates, each row
  is its own group, numbered by its position.

  With fewer groups than ``k``, there is one fold per group.

  Parameters
  ----------
  rows : torch.Tensor, shape (n, p)
      The fitted rows, conditioning features and response side by side.
  k : int
      Number of folds wanted, at least 1.

  Returns
  -------
  torch.Tensor, shape (n,)
      The fold of each row, as integers in ``0, ..., min(k, g) - 1`` for
      ``g`` groups, on the CPU.
  """
  n = rows.shape[0]
  _, sorted_group = torch.unique(rows.cpu(), dim=0, return_inverse=True)
  n_groups = int(sorted_group.max()) + 1 if n else 0
  first = torch.full((n_groups,), n, dtype=torch.long).scatter_reduce(
    0, sorted_group, torch.arange(n), reduce="amin"
  )
  rank = torch.empty(n_groups, dtype=torch.long)
  rank[first.argsort()] = torch.arange(n_groups)
  generator = torch.Generator().manual_seed(PIT_FOLD_SEED)
  perm = torch.randperm(n_groups, generator=generator)
  folds = torch.empty(n_groups, dtype=torch.long)
  folds[perm] = torch.arange(n_groups) % max(1, min(k, n_groups))
  return folds[rank[sorted_group]]
