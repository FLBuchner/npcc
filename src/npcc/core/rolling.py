"""Fit three rooted vines from verified historical ranks at one origin."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import torch
from pyvinecopulib import CVineStructure

from npcc.core.bicop import RosenblattBicop, _bicop_controls
from npcc.core.registry import backend_spec
from npcc.core.vinecop import RosenblattVinecop

if TYPE_CHECKING:
  from pyvinecopulib.core import ControlsLike


def _leaves(root: int) -> list[int]:
  return [j for j in range(3) if j != root]


@dataclass(frozen=True)
class RollingVines:
  """Three-dimensional C-vines at one forecast origin, indexed by root.

  The first tree is sufficient to replay historical conditional ranks.
  With verified conditional histories, vines also contains three full
  non-simplified C-vines. Treat the fitted pairs as shared across vines.
  """

  _pairs: dict[tuple[int, int], RosenblattBicop]
  vines: tuple[RosenblattVinecop, ...]

  def conditional_pits(
    self, u: torch.Tensor, *, x: torch.Tensor
  ) -> torch.Tensor:
    """Evaluate the six first-tree h-functions at the forecast origin.

    Parameters
    ----------
    u : torch.Tensor
        Marginal PITs of shape (m, 3).
    x : torch.Tensor
        Features of the same scenarios, with historical-only slots zeroed.

    Returns
    -------
    torch.Tensor
        Shape (m, 3, 2). Within each root, the two conditional PITs
        follow ascending variable order with the root omitted.
    """
    if u.ndim != 2 or u.shape[1] != 3 or not u.isfinite().all():
      raise ValueError(f"u must contain finite (m, 3) scores; got {u.shape}")
    rows = []
    for root in range(3):
      values = [
        self._pairs[j, root].hfunc2(u[:, [j, root]], x=x) for j in _leaves(root)
      ]
      rows.append(torch.stack(values, dim=-1))
    return torch.stack(rows, dim=1)


def _missing(values: torch.Tensor, name: str) -> torch.Tensor:
  missing = values.flatten(1).isnan()
  absent = missing.all(1)
  if absent.all() or (missing.any(1) != absent).any():
    raise ValueError(
      f"{name} must have complete rows or whole missing rows with at least "
      "one complete row"
    )
  return absent


def fit_rolling_vines(
  u: torch.Tensor,
  controls: ControlsLike,
  *,
  x: torch.Tensor,
  conditional_history: torch.Tensor | None = None,
) -> RollingVines:
  """Fit the three possible rooted C-vines for exactly three variables.

  At a single forecast origin, all three choices of root share first-tree
  estimates. The second tree requires verified conditional ranks.

  Parameters
  ----------
  u : torch.Tensor
      Chronological marginal PIT history of shape (n, 3). With TS-ICL or TimesFM
      retain unverified days as all-NaN rows on a regular clock.
  controls : ControlsLike
      Fit settings shared by every directional estimator.
  x : torch.Tensor
      Historical covariates of shape (n, p). Include past-only features
      in the final columns as required by the backend.
  conditional_history : torch.Tensor, optional
      Shape (n, 3, 2), in the order of RollingVines.conditional_pits.
      Supply verified historical forecasts from their own issue dates.
      Use all-NaN rows for warm-up. Omit for first-tree replay alone.

  Returns
  -------
  RollingVines
      Shared pairs and, when conditional histories are given, the three
      full vines in ascending root order.
  """
  if u.ndim != 2 or u.shape[1] != 3 or not len(u):
    raise ValueError(f"u must have nonempty shape (n, 3); got {u.shape}")
  if x.ndim != 2 or len(x) != len(u):
    raise ValueError(f"x must have shape ({len(u)}, p); got {x.shape}")
  gaps = _missing(u, "u")
  settings = _bicop_controls(controls)
  keep_gaps = backend_spec(settings.backend).supports_missing_history
  if gaps.any() and not keep_gaps:
    raise ValueError("u must be complete for backends without missing slots")
  start = 0
  if conditional_history is not None:
    if conditional_history.shape != (len(u), 3, 2):
      raise ValueError(
        f"conditional_history must have shape ({len(u)}, 3, 2); "
        f"got {conditional_history.shape}"
      )
    missing = _missing(conditional_history, "conditional_history")
    if (gaps & ~missing.to(gaps.device)).any():
      raise ValueError("Conditional ranks must have verified marginal PITs")
    start = int((~missing).nonzero()[0, 0])
    if not keep_gaps and missing[start:].any():
      raise ValueError("Missing conditional ranks must precede complete rows")

  pairs = {}
  for i, j in combinations(range(3), 2):
    pair = RosenblattBicop(settings).fit(u[:, [i, j]], x=x)
    pairs[i, j] = pair
    pairs[j, i] = pair._reversed()

  vines = []
  if conditional_history is not None:
    for root in range(3):
      i, j = _leaves(root)
      # NonSimplifiedContext prepends the raw root PIT to the external
      # covariates during evaluation. Replay exactly that order here.
      features = torch.column_stack((u[start:, root].to(x.device), x[start:]))
      edge = RosenblattBicop(settings).fit(
        conditional_history[start:, root], x=features
      )
      vines.append(
        RosenblattVinecop(
          [[pairs[i, root], pairs[j, root]], [edge]],
          CVineStructure([i + 1, j + 1, root + 1]),
        )
      )
  return RollingVines(pairs, tuple(vines))
