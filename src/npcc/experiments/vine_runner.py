"""The chain arm's seeding: its variable orders and its factors' seeds.

What is left of the pre-framing vine study, kept for the application's chain
arm, which draws its orders and seeds its factors as that study did so that
its stored results keep their seeds.
"""

from __future__ import annotations

from npcc.core import draw_orders
from npcc.experiments._study import derive_seed

__all__ = ["chain_factor_seeds", "chain_orders"]


def chain_orders(base_seed: int, d: int, rep: int, k: int) -> list[list[int]]:
  """The ``chain`` arm's ``min(k, d!)`` distinct variable orders in ``rep``.

  Keyed on ``(d, rep)`` alone, as the truth and the test points are, so every
  sample size in a repetition mixes the same orders. They are distinct, as
  the mixture's structures are: an order drawn twice would weigh twice in an
  equal-weight mixture, which at d = 3 is likely (five draws from six
  orders repeat one with probability 0.91).

  Parameters
  ----------
  base_seed : int
      The run's base seed.
  d : int
      The dimension.
  rep : int
      The repetition.
  k : int
      How many orders wanted.

  Returns
  -------
  list of list of int
      ``min(k, d!)`` distinct orders by
      :func:`~npcc.core.chaincop.draw_orders`, order ``j`` (1-based)
      from the seed ``derive_seed(base_seed, "chain", d, rep, j)``: where no
      draw repeats, exactly the orders each seed's first draw gives.
  """
  return draw_orders(
    d, [derive_seed(base_seed, "chain", d, rep, j) for j in range(1, k + 1)]
  )


def chain_factor_seeds(
  cell_seed: int, estimator_id: str, j: int, d: int
) -> list[int]:
  """The torch seeds of order ``j``'s factors, one per factor ``2, ..., d``.

  Parameters
  ----------
  cell_seed : int
      The cell's seed.
  estimator_id : str
      The estimator's id, so two estimators' factors draw differently.
  j : int
      The order, 1-based.
  d : int
      The dimension.

  Returns
  -------
  list of int
      ``derive_seed(cell_seed, "chain", estimator_id, j, f)`` for factor
      ``f = 2, ..., d``.
  """
  return [
    derive_seed(cell_seed, "chain", estimator_id, j, f) for f in range(2, d + 1)
  ]
