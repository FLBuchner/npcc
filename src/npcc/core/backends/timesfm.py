"""One-step TimesFM 3 forecasts using the native covariate inputs."""

from __future__ import annotations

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


@lru_cache(maxsize=1)
def _load(
  path: Path,
  modified_ns: tuple[int, int],
  device: torch.device,
  batch_size: int,
) -> TimesFM3Forecaster:
  with torch.random.fork_rng(devices=[]):
    return TimesFM3Forecaster.from_pretrained(
      str(path),
      device=str(device),
      local_files_only=True,
      per_core_batch_size=batch_size,
    )


class TimesFMBackend(OneStepMargin):
  """Forecast independent scenarios at the next time step with TimesFM 3.

  Fit rows are ordered from oldest to newest. Only verified observations
  belong to the history. Leave missing slots as NaN. TimesFM interpolates
  gaps in the target history and NPCC interpolates historical covariates
  separately before attaching the new scenario.

  Parameters
  ----------
  model_path : str or pathlib.Path, optional
      Local checkpoint directory with config.json and model.safetensors.
      Defaults to ~/.cache/npcc/timesfm-3.0-pytorch.
  context_length : int, default=256
      Maximum number of recent history slots to retain.
  history_columns : int, default=0
      Trailing past-only features. Use zero placeholders for them in queries.
  **margin : MarginOptions
      Common margin settings. Leave the probability grid at its defaults.
  """

  def __init__(
    self,
    *,
    model_path: str | Path = "~/.cache/npcc/timesfm-3.0-pytorch",
    context_length: int = 256,
    history_columns: int = 0,
    **margin: Unpack[MarginOptions],
  ) -> None:
    super().__init__(
      model_path=model_path,
      context_length=context_length,
      history_columns=history_columns,
      **margin,
    )

  def _model(self) -> TimesFM3Forecaster:
    path = self.model_path
    modified = (
      (path / "config.json").stat().st_mtime_ns,
      (path / "model.safetensors").stat().st_mtime_ns,
    )
    return _load(path, modified, self._device, self.batch_size)

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    self._check_grid()
    with _LOCK:
      return x.new_tensor(self._model().config.quantiles)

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
    with _LOCK:
      model = self._model()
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
      output.quantiles is None
      or output.quantiles.shape != (1, len(model.config.quantiles))
      for output in results
    ):
      raise RuntimeError("TimesFM must return one quantile row per scenario")
    q = np.concatenate([output.quantiles for output in results])
    if not np.isfinite(q).all():
      raise RuntimeError("TimesFM must return finite quantiles")
    return self._quantile_rows(q, queries, levels_first=False)
