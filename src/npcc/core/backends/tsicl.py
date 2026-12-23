"""One-step conditional forecasts from a frozen TS-ICL checkpoint."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Unpack

import torch
from tsicl import TSICL

from npcc.core.backends._history import OneStepMargin
from npcc.core.margin import MarginOptions

_LEVELS = [i / 100 for i in range(1, 100)]
# The horizon of every call, of which only the first step is read: a
# workaround for the package, not a modeling choice. With tsicl 0.3.1 and
# tsicl-v2.ckpt, a known covariate observed at a single horizon step is not
# used. On y = 2x + 0.2e with x known and 365 past steps, moving x at a
# one-step horizon from -3 to +3 moved the median by +-0.1 where the truth
# moved by +-6, and the median's RMSE stayed at the no-covariate level, 9.7
# noise sd for an iid x and 3.1 for a smooth one, on the reference head as
# on the fast one. Later steps whose covariates are missing change nothing.
# Repeating the query's covariates there, values known at issue time, gives
# 3.1 / 1.4 at H = 2 and 0.22-0.24 / 0.18-0.20 for every H from 3 to 32;
# single quantiles still move with H, by up to one noise sd between 4 and 8.
# Eight steps keeps a margin above the smallest horizon that works.
_HORIZON = 8
# The pipeline updates its inference settings on each call. Share its weights
# across edges and margins, while keeping each margin's history private.
_LOCK = Lock()


# One entry per device a process alternates between.
@lru_cache(maxsize=2)
def _load(path: Path, modified_ns: int, device: torch.device) -> TSICL:
  with torch.random.fork_rng(devices=[]):
    return TSICL(
      model_path=path,
      allow_auto_download=False,
      precision="fp32",
      compile=False,
      backend="torch",
      cov_repair=False,
      nan_fill="batch",
      token_budget=None,
    )


class TSICLBackend(OneStepMargin):
  """Forecast one step ahead with a frozen TS-ICL v2 checkpoint.

  Fit rows are time steps from oldest to newest, as :class:`OneStepMargin`
  describes: query rows are scenarios at the step after the last one, and
  :meth:`fitted_cdf` gives the prequential PITs of the fitted rows. Only
  observations verified before issuance belong to the history. The v2
  checkpoint supplies 99 fixed quantiles, replacing the default grid.
  Each forecast is the first step of an eight-step horizon whose known
  covariates repeat the query's, since the checkpoint does not use a known
  covariate observed at a single horizon step; see ``_HORIZON``.

  Parameters
  ----------
  model_path : str or pathlib.Path, optional
      Trusted local v2 checkpoint. Defaults to ~/.cache/npcc/tsicl-v2.ckpt.
  context_length : int
      Maximum number of past rows in one forecast's context, required. The
      v2 checkpoint accepts up to its ``max_context_len``, 8192 rows, and a
      longer window is refused rather than truncated.
  history_columns : int, default=0
      Trailing features observed only in the past. Supply zero placeholders
      for them at prediction. The forecaster sees missing values there.
  pending_rows, min_history : int
      As in :class:`~npcc.core.backends._history.OneStepMargin`.
  **margin : MarginOptions
      Common margin settings. Leave the probability grid at its defaults.
  """

  def __init__(
    self,
    *,
    model_path: str | Path = "~/.cache/npcc/tsicl-v2.ckpt",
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

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    self._check_grid()
    return x.new_tensor(_LEVELS)

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    # The query's covariates fill the whole horizon: a persistence value,
    # known when the forecast is issued, never a later step's own. The
    # past-only columns stay missing on all of it.
    horizon = queries.float()[:, None].expand(-1, _HORIZON, -1)
    covars = torch.cat((features, horizon), dim=1)
    if self.history_columns:
      covars[:, -_HORIZON:, -self.history_columns :].fill_(torch.nan)
    path = self.model_path
    with _LOCK:
      model = _load(path, path.stat().st_mtime_ns, self._device)
      if targets.shape[1] > model.max_context_length:
        raise ValueError(
          f"TSICLBackend must use at most {model.max_context_length} history rows; got {targets.shape[1]}"
        )
      _, q = model.forecast(
        inputs=targets.contiguous(),
        covars=covars,
        prediction_length=_HORIZON,
        batch_size=len(queries),
        quantile_levels=_LEVELS,
        device=self._device,
        tta="none",
        squeeze_output=False,
        allow_covar_forecast=False,
        allow_auto_complete=False,
      )
    expected = (len(queries), 1, _HORIZON, len(_LEVELS))
    if q.shape != expected or not q[:, 0, 0].isfinite().all():
      raise RuntimeError(
        f"TS-ICL must return finite quantiles of shape {expected}; got {q.shape}"
      )
    return self._quantile_rows(q[:, 0, 0], queries, levels_first=False)
