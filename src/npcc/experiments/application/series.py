"""One station's daily forecasts as a regular daily series.

Row ``s`` is the forecast issued on day ``s``. A day without a complete
record is a gap row, NaN in every response and covariate, so every window of
a one-step forecaster keeps its spacing.

**Relative humidity at saturation.** The measured humidity is modeled as a
fraction on the probit scale, which keeps its forecasts strictly between 0
and 100 % and where an observation of exactly 100 % has no density. Such
observations are moved to :data:`HUMIDITY_CAP` here, when the series is
built, so every regression, score and PIT reads the same value and no
backend handles the bound. The dew point and the mixing ratio keep their
published values.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from npcc.experiments.application.derived import (
  DEW_POINT,
  MIXING_RATIO,
  PRESSURE,
  RELATIVE_HUMIDITY,
  TEMPERATURE,
)

if TYPE_CHECKING:
  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.data import StationData

#: The measured variables every arm models, in column order.
MODELED = (TEMPERATURE, RELATIVE_HUMIDITY, PRESSURE)
#: The variables derived from each draw of the modeled ones.
DERIVED = (DEW_POINT, MIXING_RATIO)
#: Where a relative humidity of exactly 100 % is moved, in percent.
HUMIDITY_CAP = 99.95


def cap_humidity(values: np.ndarray, station: int) -> np.ndarray:
  """Relative humidities with saturation moved to :data:`HUMIDITY_CAP`.

  Parameters
  ----------
  values : numpy.ndarray
      Relative humidities in percent, NaN at gap rows.
  station : int
      The station, for the message.

  Returns
  -------
  numpy.ndarray
      A copy, every value of 100 replaced.

  Raises
  ------
  ValueError
      If a value lies outside ``(0, 100]``, where the probit scale has no
      point to move it to.
  """
  out = np.array(values, dtype=np.float64, copy=True)
  seen = np.isfinite(out)
  outside = seen & ((out <= 0.0) | (out > 100.0))
  if outside.any():
    raise ValueError(
      f"Station {station}'s relative humidity must lie in (0, 100]; got "
      f"{int(outside.sum())} values outside"
    )
  out[seen & (out == 100.0)] = HUMIDITY_CAP
  return out


@dataclass(frozen=True)
class DailySeries:
  """A station's issues on a regular daily clock, gap rows included.

  Attributes
  ----------
  issue : numpy.ndarray of datetime64
      The issue time of every row.
  valid : numpy.ndarray of datetime64
      The time each row's observation is valid at.
  test : numpy.ndarray of bool
      The observed rows of the test period, the ones scored.
  x : numpy.ndarray, shape (T, p)
      Known predictors at each issue.
  y : numpy.ndarray, shape (T, 5)
      The :data:`MODELED` responses, then the :data:`DERIVED` ones, in their
      own units, humidity capped.
  station : int
      The station id.
  cfg : ApplicationConfig
      The clock and window settings.
  context_length : int
      The cell's ``L``.
  train : numpy.ndarray of bool, optional
      The rows of the training split, the only ones a training sample may
      hold; ``None`` allows every row before the test period.
  """

  issue: np.ndarray
  valid: np.ndarray
  test: np.ndarray
  x: np.ndarray
  y: np.ndarray
  station: int
  cfg: ApplicationConfig
  context_length: int
  train: np.ndarray | None = None

  @cached_property
  def observed(self) -> np.ndarray:
    """The rows with a complete record."""
    return np.asarray(np.isfinite(self.y[:, : len(MODELED)]).all(1))

  def features(self) -> np.ndarray:
    """The covariates every regression reads, ``Z`` beyond the own past.

    Returns
    -------
    numpy.ndarray, shape (T, p) or (T, p + 3)
        The known predictors, followed, with ``past_observations``, by the
        modeled responses as trailing past-only columns.
    """
    if not self.cfg.past_observations:
      return self.x
    return np.column_stack([self.x, self.y[:, : len(MODELED)]])

  def training_rows(self) -> np.ndarray:
    """The rows verified before the first issue after training.

    Returns
    -------
    numpy.ndarray of bool
        Observed training rows whose observation is reported by then. With
        :attr:`train`, only rows of the training split, reported by the
        first observed day after it, so history rows never enter a training
        sample and a later test period keeps the sample of the run tested
        right after training.
    """
    lag = np.timedelta64(self.cfg.reporting_lag_hours, "h")
    if self.train is None:
      first = self.issue[self.test][0]
      return self.observed & ~self.test & (self.valid + lag <= first)
    # The cutoff is the first observed day after the training split, the
    # first test day unless history comes between: a later test period then
    # keeps the training sample of the run whose test days follow training.
    after = np.arange(len(self.issue)) > np.flatnonzero(self.train)[-1]
    first = self.issue[self.observed & after][0]
    return self.observed & self.train & (self.valid + lag <= first)

  def available(self, values: np.ndarray) -> np.ndarray:
    """The rows a one-step forecaster gives a value at, for these inputs.

    Parameters
    ----------
    values : numpy.ndarray of bool
        The rows whose response the forecaster is fitted on.

    Returns
    -------
    numpy.ndarray of bool
        The rows with a response and at least ``min_history`` of them in
        their window, pending rows excluded.
    """
    cfg = self.cfg
    rows = np.arange(len(values))
    seen = np.r_[0, np.cumsum(values)]
    start = np.maximum(rows - self.context_length, 0)
    stop = np.maximum(rows - cfg.pending_rows, start)
    return values & (seen[stop] - seen[start] >= cfg.min_history)

  def check_warmup(self) -> None:
    """Check that every level has a forecast at every test row.

    Each level is fitted on the values of the level below, so each needs its
    own warm-up: the margins on the observations, the chain factors and the
    first vine tree on the marginal PITs, the second tree on the first's.

    Raises
    ------
    ValueError
        If a test row has no forecast at some level.
    """
    available = self.observed
    for stage in ("marginal PITs", "first-tree PITs", "second-tree PITs"):
      available = self.available(available)
      failed = np.flatnonzero(self.test & ~available)
      if len(failed):
        raise ValueError(
          f"Station {self.station} must have {self.cfg.min_history} verified "
          f"{stage} before {self.issue[failed[0]]}. Start training earlier or "
          "adjust min_history and context_lengths."
        )


def daily_series(
  data: StationData, cfg: ApplicationConfig, context_length: int
) -> DailySeries:
  """Place a station's issues on a daily clock, with gap rows where absent.

  Parameters
  ----------
  data : StationData
      Selected station data in chronological order.
  cfg : ApplicationConfig
      Clock and window settings.
  context_length : int
      The cell's ``L``.

  Returns
  -------
  DailySeries
      Responses and known covariates, one row per day, humidity capped.
  """
  valid = np.concatenate([data.time_train, data.time_test])
  issue = valid - np.timedelta64(cfg.selection.lead_hours, "h")
  day = issue.astype("datetime64[D]")
  first = day[0]
  slot = (day - first).astype(int)
  if (np.diff(slot) <= 0).any():
    raise ValueError(
      f"Station {data.station} must have one issue per day, in order"
    )
  n = int(slot[-1]) + 1
  variables = MODELED + DERIVED
  columns = [data.column(name) for name in variables]
  y = np.full((n, len(variables)), np.nan)
  y[slot] = np.vstack([data.y_train, data.y_test])[:, columns]
  x = np.full((n, data.x_train.shape[1]), np.nan)
  x[slot] = np.vstack([data.x_train, data.x_test])
  test = np.zeros(n, dtype=bool)
  test[slot[len(data.time_train) :]] = True
  train = np.zeros(n, dtype=bool)
  train[slot[: len(data.time_train)]] = True
  # History rows are loaded with the test split but are the forecasters'
  # past alone: neither scored nor in a training sample.
  test &= first + np.arange(n) >= np.datetime64(cfg.selection.test[0], "D")
  complete = np.isfinite(y[:, : len(MODELED)]).all(1) & np.isfinite(x).all(1)
  y[~complete] = np.nan
  x[~complete] = np.nan
  humidity = MODELED.index(RELATIVE_HUMIDITY)
  y[:, humidity] = cap_humidity(y[:, humidity], data.station)
  offset = issue[0] - first.astype(issue.dtype)
  issues = (first + np.arange(n)).astype(issue.dtype) + offset
  return DailySeries(
    issue=issues,
    valid=issues + np.timedelta64(cfg.selection.lead_hours, "h"),
    test=test & complete,
    x=x,
    y=y,
    station=data.station,
    cfg=cfg,
    context_length=context_length,
    train=train,
  )
