"""Schedule independent one-step forecasts on the station's verification clock."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc.core._trim import check_open_unit
from npcc.core.backends._history import OneStepMargin

if TYPE_CHECKING:
  from collections.abc import Iterator

  from npcc import ConditionalMargin, RosenblattBicop
  from npcc.core._quantile_table import QuantileTable
  from npcc.experiments.application.rolling_data import DailyCases


def chunks(rows: np.ndarray, size: int) -> Iterator[np.ndarray]:
  for start in range(0, len(rows), size):
    yield rows[start : start + size]


@dataclass
class Histories:
  """One station's modeled targets and covariates indexed by date and task.

  The task axis selects a variable or a directed pair. Only gather the
  overlapping historical windows for the current model call.
  """

  cases: DailyCases
  targets: torch.Tensor
  features: torch.Tensor
  trim_start: bool = False

  @cached_property
  def _valid(self) -> np.ndarray:
    # All tasks at an issue share the same verification schedule.
    return to_numpy(self.targets[:, 0].isfinite())

  def batches(
    self, dates: np.ndarray
  ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Group by observed slots before expanding dates into forecast tasks."""
    lengths = self.cases.lengths[dates]
    for length in np.unique(lengths):
      for same in chunks(dates[lengths == length], self.cases.cfg.batch_size):
        slots = self.cases.indices(same)
        observed = (slots >= 0) & self._valid[slots]
        # TS-ICL prepares missing targets jointly within each inference call.
        # Keep both the clock and the observed slots identical within a group.
        _, labels = np.unique(
          np.packbits(observed, axis=1), axis=0, return_inverse=True
        )
        for label in np.unique(labels):
          take = np.flatnonzero(labels == label)
          # Match fit_rolling_vines, which drops the second tree's warm-up.
          start = int(observed[take[0]].argmax()) if self.trim_start else 0
          yield same[take], slots[take, start:]

  def predict(
    self,
    model: ConditionalMargin,
    slots: np.ndarray,
    offsets: np.ndarray,
    tasks: np.ndarray,
    queries: torch.Tensor,
  ) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
    """Gather each target and its own features, masking unverified dates."""
    if not isinstance(model, OneStepMargin):
      raise TypeError("Rolling forecasts require a OneStepMargin backend")
    device = self.targets.device
    windows = torch.as_tensor(slots, device=device)
    for rows in chunks(np.arange(len(tasks)), model.batch_size):
      indices = windows[torch.as_tensor(offsets[rows], device=device)]
      task = torch.as_tensor(tasks[rows, None], device=device)
      missing = indices < 0
      y = self.targets[indices, task].masked_fill_(missing, torch.nan)
      x = self.features[indices, task].masked_fill_(
        missing[..., None], torch.nan
      )
      yield rows, model.forecast_windows(y, x, queries[rows])


# First-tree tasks are ordered by root, then leaf. The second tree uses the
# same target slots, conditioning on the opposite leaf within that root.
ROOT = np.repeat(np.arange(3), 2)
LEAF = np.array([1, 2, 0, 2, 0, 1])
SLOT = np.full((3, 3), -1, dtype=int)
SLOT[ROOT, LEAF] = np.arange(6)


class Tree:
  """Evaluate both directions of all three edges with shared model weights."""

  def __init__(
    self,
    cases: DailyCases,
    pair: RosenblattBicop,
    pits: np.ndarray,
    ranks: np.ndarray | None = None,
  ) -> None:
    self.pair = pair
    self.model = pair.v_given_ux_
    self.upper = ranks is not None
    self.temporal = isinstance(self.model, OneStepMargin)
    # A2 compares the pair alone, the three past PITs with predictors,
    # and the full history. Tabular fits cannot use past-only channels.
    self.history_columns = (
      self.model.history_columns if isinstance(self.model, OneStepMargin) else 0
    )
    if self.history_columns not in (0, 3, 6):
      raise ValueError("A2 pair histories require 0, 3 or 6 past-only columns")
    history = np.column_stack([cases.y[:, :3], pits])[
      :, 6 - self.history_columns :
    ]
    self.x = pair._prep(np.column_stack([cases.x, np.zeros_like(history)]))
    external = pair._prep(np.column_stack([cases.x, history]))
    u = check_open_unit(pair._prep(pits), pair.eps, "pits")
    common = external[:, None].expand(-1, 6, -1)
    if ranks is None:
      self.values, given = u[:, LEAF], u[:, ROOT]
    else:
      self.values = check_open_unit(
        pair._prep(ranks), pair.eps, "ranks"
      ).reshape(-1, 6)
      given = self.values[:, np.arange(6) ^ 1]
      common = torch.cat((u[:, ROOT, None], common), dim=2)
    features = pair._features(given.flatten(), common.flatten(0, 1)).reshape(
      len(pits), 6, -1
    )
    self.histories = Histories(
      cases,
      self.model._transform_y(self.values) if self.temporal else self.values,
      features,
      self.upper,
    )
    self.levels = self.model._native_levels(self.x)

  def _tables(
    self,
    slots: np.ndarray,
    offsets: np.ndarray,
    tasks: np.ndarray,
    queries: torch.Tensor,
  ) -> Iterator[tuple[np.ndarray, QuantileTable, torch.Tensor | None]]:
    """Tabular pairs fit each verified window once for all its scenarios."""
    if self.temporal:
      for rows, q in self.histories.predict(
        self.model, slots, offsets, tasks, queries
      ):
        yield rows, self.model._reconstruct(q, self.levels), q
      return
    for offset, task in np.unique(np.column_stack([offsets, tasks]), axis=0):
      rows = np.flatnonzero((offsets == offset) & (tasks == task))
      indices = slots[offset]
      past = indices[(indices >= 0) & self.histories._valid[indices]]
      self.model.fit(
        self.values[past, task], x=self.histories.features[past, task]
      )
      yield rows, self.model._predict_quantile_table(queries[rows]), None

  def replay(
    self, dates: np.ndarray, *, native: np.ndarray | None = None
  ) -> tuple[np.ndarray, torch.Tensor]:
    """Read each observed conditional rank and density from one forecast."""
    ranks = (
      torch.full_like(self.values, torch.nan) if not self.upper else self.values
    )
    pdf = torch.full_like(self.values, torch.nan)
    for days, slots in self.histories.batches(dates):
      offsets, tasks = np.indices((len(days), 6)).reshape(2, -1)
      queries = self.histories.features[days].flatten(0, 1)
      if self.history_columns:
        queries[:, -self.history_columns :] = 0
      for rows, table, q in self._tables(slots, offsets, tasks, queries):
        index = (days[offsets[rows]], tasks[rows])
        if native is not None:
          if q is None:
            raise ValueError("Native quantiles require a temporal backend")
          native[index] = to_numpy(q)
        obs = self.values[index][:, None]
        pdf[index] = table.pdf(obs).flatten()
        if not self.upper:
          ranks[index] = (
            table.cdf(obs).flatten().clamp(self.pair.eps, 1 - self.pair.eps)
          )
    reverse = np.arange(6) ^ 1 if self.upper else SLOT[LEAF, ROOT]
    density = self.pair._mean_density(pdf, pdf[:, reverse])
    return to_numpy(ranks.reshape(-1, 3, 2)), density.reshape(-1, 3, 2)

  def inverse(
    self,
    dates: np.ndarray,
    directions: np.ndarray,
    given: np.ndarray,
    probabilities: np.ndarray,
    roots: np.ndarray | None,
  ) -> np.ndarray:
    """Invert independent edges in batches, restoring scenario order."""
    days, offsets = np.unique(dates, return_inverse=True)
    tasks = SLOT[directions[:, -1], directions[:, 0]]
    args = self.pair._prep_args(
      torch.from_numpy(np.column_stack((given, probabilities)))
    )
    result = torch.empty_like(args[:, 0])
    for group, slots in self.histories.batches(days):
      positions = np.full(len(days), -1)
      positions[days.searchsorted(group)] = np.arange(len(group))
      local = positions[offsets]
      selected = np.flatnonzero(local >= 0)
      x = self.x[dates[selected]]
      if roots is not None:
        x = torch.column_stack((self.pair._prep(roots[selected]), x))
      queries = self.pair._features(args[selected, 0], x)
      for rows, table, _ in self._tables(
        slots, local[selected], tasks[selected], queries
      ):
        index = selected[rows]
        result[index] = self.pair._checked_inverse(
          table.icdf(args[index, 1:]).flatten()
        )
    return to_numpy(result)
