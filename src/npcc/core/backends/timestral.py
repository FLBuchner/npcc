"""One-step Timestral forecasts with past-only and known covariates."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Unpack

import torch
from timestral import TimestralForecaster

from npcc.core.backends._history import OneStepMargin
from npcc.core.margin import MarginOptions

# The forecaster holds no per-call state, but its weights are shared across
# margins and pairs; one call at a time keeps a device's memory predictable.
_LOCK = Lock()


# One entry per device a process alternates between.
@lru_cache(maxsize=2)
def _load(
  path: Path, modified_ns: tuple[int, int], device: torch.device
) -> TimestralForecaster:
  with torch.random.fork_rng(devices=[]):
    return TimestralForecaster.from_pretrained(
      str(path), device=str(device), local_files_only=True
    )


@lru_cache(maxsize=2)
def _read_config(path: Path, modified_ns: int) -> tuple[tuple[float, ...], int]:
  config = json.loads((path / "config.json").read_text())
  levels = tuple(float(q) for q in config["quantile_knots"])
  return levels, int(config["context_length"])


class TimestralBackend(OneStepMargin):
  """Forecast one step ahead with a Timestral checkpoint.

  Fit rows are time steps from oldest to newest, as :class:`OneStepMargin`
  describes: query rows are scenarios at the step after the last one, and
  :meth:`fitted_cdf` gives the prequential PITs of the fitted rows. Missing
  slots stay NaN; Timestral masks them in the target and in every covariate.
  The leading features are known covariates, read over the window and at the
  query; the trailing ``history_columns`` are past-only covariates, read over
  the window alone. Each forecast averages the model's forecast of the window
  and of its negation, the package's default; its clipping at zero is turned
  off, since the margin's transform owns the support.

  Parameters
  ----------
  model_path : str or pathlib.Path, optional
      Local checkpoint directory with config.json and model.safetensors, such
      as a download of ``mistralai/Timestral-209M``. Defaults to
      ~/.cache/npcc/timestral-209m.
  context_length : int
      Maximum number of past rows in one forecast's context, required. A
      checkpoint accepts up to the ``context_length`` its config.json names,
      32768 rows for the published ones, and a longer window is refused
      rather than truncated.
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
    model_path: str | Path = "~/.cache/npcc/timestral-209m",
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

  def _model(self) -> TimestralForecaster:
    path = self.model_path
    modified = (
      (path / "config.json").stat().st_mtime_ns,
      (path / "model.safetensors").stat().st_mtime_ns,
    )
    return _load(path, modified, self._device)

  def _config(self) -> tuple[tuple[float, ...], int]:
    path = self.model_path
    return _read_config(path, (path / "config.json").stat().st_mtime_ns)

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    self._check_grid()
    return x.new_tensor(self._config()[0])

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    levels, maximum = self._config()
    if targets.shape[1] > maximum:
      raise ValueError(
        f"TimestralBackend must use at most {maximum} history rows; got {targets.shape[1]}"
      )
    k = features.shape[2] - self.history_columns
    past = (
      features[:, :, k:].transpose(1, 2).contiguous()
      if self.history_columns
      else None
    )
    known = (
      torch.cat((features[:, :, :k], queries.float()[:, None, :k]), dim=1)
      .transpose(1, 2)
      .contiguous()
      if k
      else None
    )
    with _LOCK:
      model = self._model()
      if tuple(model.quantile_levels) != levels:
        raise RuntimeError(
          f"Timestral must predict the levels its config.json names; got {model.quantile_levels}, expected {list(levels)}"
        )
      forecast = model.forecast(
        targets.contiguous(),
        prediction_length=1,
        past_covariates=past,
        known_covariates=known,
        clip_nonnegative=False,
      )
    q = forecast.quantiles
    expected = (len(queries), 1, 1, len(levels))
    if tuple(q.shape) != expected or not q.isfinite().all():
      raise RuntimeError(
        f"Timestral must return finite quantiles of shape {expected}; got {tuple(q.shape)}"
      )
    return self._quantile_rows(q[:, 0, 0], queries, levels_first=False)
