"""One-step TimesFM 3 forecasts using the native covariate inputs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Unpack

import numpy as np
import torch
from pyvinecopulib.core.extend import to_numpy
from timesfm3 import TimesFM3Forecaster

from npcc.core.backends._history import OneStepMargin
from npcc.core.margin import MarginOptions

_LOCK = Lock()


# TimesFM3Torch's default levels, which apply when config.json names none.
_DEFAULT_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# One entry per device a process alternates between. The inference batch size
# is set at each call, so margins and pairs with different settings share the
# loaded weights.
@lru_cache(maxsize=2)
def _load(
  path: Path, modified_ns: tuple[int, int], device: torch.device
) -> TimesFM3Forecaster:
  with torch.random.fork_rng(devices=[]):
    return TimesFM3Forecaster.from_pretrained(
      str(path), device=str(device), local_files_only=True
    )


@lru_cache(maxsize=2)
def _read_levels(path: Path, modified_ns: int) -> tuple[float, ...]:
  config = json.loads((path / "config.json").read_text())
  levels = config.get("quantiles") if isinstance(config, dict) else None
  return _DEFAULT_LEVELS if levels is None else tuple(map(float, levels))


class TimesFMBackend(OneStepMargin):
  """Forecast one step ahead with TimesFM 3.

  Fit rows are time steps from oldest to newest, as :class:`OneStepMargin`
  describes: query rows are scenarios at the step after the last one, and
  :meth:`fitted_cdf` gives the prequential PITs of the fitted rows. Only
  verified observations belong to the history; leave missing slots as NaN.
  TimesFM interpolates gaps in the target history and NPCC interpolates
  historical covariates separately before attaching the query.

  Parameters
  ----------
  model_path : str or pathlib.Path, optional
      Local checkpoint directory with config.json and model.safetensors.
      Defaults to ~/.cache/npcc/timesfm-3.0-pytorch.
  context_length : int
      Maximum number of past rows in one forecast's context, required.
      TimesFM 3 accepts up to its ``global_context``, 15360 rows with the
      published weights, and refuses a longer window rather than truncate it.
  history_columns : int, default=0
      Trailing past-only features. Use zero placeholders for them in queries.
  pending_rows, min_history : int
      As in :class:`~npcc.core.backends._history.OneStepMargin`.
  **margin : MarginOptions
      Common margin settings. Leave the probability grid at its defaults.
  """

  def __init__(
    self,
    *,
    model_path: str | Path = "~/.cache/npcc/timesfm-3.0-pytorch",
    context_length: int,
    history_columns: int = 0,
    pending_rows: int = 0,
    min_history: int = 2,
    **margin: Unpack[MarginOptions],
  ) -> None:
    super().__init__(
      model_path=model_path,
      context_length=context_length,
      history_columns=history_columns,
      pending_rows=pending_rows,
      min_history=min_history,
      **margin,
    )

  def _model(self) -> TimesFM3Forecaster:
    path = self.model_path
    modified = (
      (path / "config.json").stat().st_mtime_ns,
      (path / "model.safetensors").stat().st_mtime_ns,
    )
    return _load(path, modified, self._device)

  def _levels(self) -> tuple[float, ...]:
    path = self.model_path
    return _read_levels(path, (path / "config.json").stat().st_mtime_ns)

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    self._check_grid()
    return x.new_tensor(self._levels())

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    future = to_numpy(queries.float())
    # Shared-history scenarios need one interpolation and one host transfer.
    shared = features.stride(0) == 0
    history = (
      to_numpy(features[:1] if shared else features).transpose(0, 2, 1).copy()
    )
    # Fill only the historical rows. Including the query could change
    # yesterday's PIT based on the scenario being evaluated today.
    missing = np.isnan(history)
    for i, j in zip(*np.nonzero(missing.any(axis=2)), strict=True):
      channel = history[i, j]
      gaps = missing[i, j]
      channel[gaps] = np.interp(
        np.flatnonzero(gaps), np.flatnonzero(~gaps), channel[~gaps]
      )
    if shared:
      history = np.broadcast_to(history, (len(queries), *history.shape[1:]))
    k = history.shape[1] - self.history_columns
    historical = [row[k:] if self.history_columns else None for row in history]
    known = [
      np.column_stack((past[:k], row[:k])) if k else None
      for past, row in zip(history, future, strict=True)
    ]
    levels = self._levels()
    with _LOCK:
      model = self._model()
      if tuple(model.config.quantiles) != levels:
        raise RuntimeError(
          f"TimesFM must predict the levels its config.json names; got {model.config.quantiles}, expected {list(levels)}"
        )
      # predict_batch splits its input by this setting; one call is one chunk.
      model.config.per_core_batch_size = len(queries)
      if targets.shape[1] > model.global_context:
        raise ValueError(
          f"TimesFMBackend must use at most {model.global_context} history rows; got {targets.shape[1]}"
        )
      results = list(
        model.predict_batch(
          contexts=list(to_numpy(targets)),
          horizon=1,
          past_only_covariates=historical,
          past_future_covariates=known,
          return_quantiles=True,
        )
      )
    if len(results) != len(queries) or any(
      output.quantiles is None or output.quantiles.shape != (1, len(levels))
      for output in results
    ):
      raise RuntimeError("TimesFM must return one quantile row per scenario")
    q = np.concatenate([output.quantiles for output in results])
    if not np.isfinite(q).all():
      raise RuntimeError("TimesFM must return finite quantiles")
    return self._quantile_rows(q, queries, levels_first=False)
