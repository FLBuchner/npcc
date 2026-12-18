"""Daily forecast origins and three-hour verification histories for A3."""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from npcc.experiments.application.config import _date, _dates, _stations
from npcc.experiments.application.data import check_aligned, lead_in_hours

if TYPE_CHECKING:
  from collections.abc import Iterator

MODELED = (
  "obs:air_temperature",
  "obs:relative_humidity",
  "obs:surface_air_pressure",
)
DERIVED = ("obs:dew_point_temperature", "obs:water_vapor_mixing_ratio")
LEADS = tuple(range(3, 25, 3))


@dataclass(frozen=True)
class SequenceConfig:
  """Settings shared by all daily issues in one weather backtest."""

  data_dir: Path
  model_path: Path
  train: tuple[dt.date, dt.date]
  test: tuple[dt.date, dt.date]
  warmup_start: dt.date
  stations: tuple[int, ...] | None = None
  lead_hours: tuple[int, ...] = LEADS
  verify: bool = True
  reporting_lag_hours: int | None = None
  context_length: int = 256
  min_history: int = 64
  base_seed: int = 317
  device: str = "cpu"
  batch_size: int = 8
  block_size: int = 16
  n_draws: int = 500
  save_draws: bool = True

  def __post_init__(self) -> None:
    """Reject ambiguous clocks, overlapping splits and invalid batch sizes."""
    if self.lead_hours != LEADS or any(
      type(h) is not int for h in self.lead_hours
    ):
      raise ValueError(f"lead_hours must be {LEADS}; got {self.lead_hours}")
    if (
      not self.warmup_start
      <= self.train[0]
      <= self.train[1]
      < self.test[0]
      <= self.test[1]
    ):
      raise ValueError(
        "A3 dates must be ordered warmup, train, test; got "
        f"{self.warmup_start}, {self.train}, {self.test}"
      )
    if self.stations is not None and (
      not self.stations
      or len(set(self.stations)) != len(self.stations)
      or min(self.stations) < 0
    ):
      raise ValueError(
        f"stations must be distinct nonnegative IDs; got {self.stations}"
      )
    for name in (
      "context_length",
      "min_history",
      "batch_size",
      "block_size",
      "n_draws",
      "base_seed",
      "reporting_lag_hours",
    ):
      value = getattr(self, name)
      if name == "reporting_lag_hours" and value is None:
        continue
      minimum = 0 if name in ("base_seed", "reporting_lag_hours") else 1
      if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value}")
    for name in ("verify", "save_draws"):
      if type(getattr(self, name)) is not bool:
        raise TypeError(f"{name} must be boolean; got {getattr(self, name)!r}")
    if self.n_draws < 2:
      raise ValueError(f"n_draws must be at least two; got {self.n_draws}")
    if self.min_history > self.context_length:
      raise ValueError(
        f"min_history must be <= context_length; got {self.min_history}"
      )


def load_sequence_config(path: Path) -> SequenceConfig | None:
  """Read the sequence section of an application file.

  Parameters
  ----------
  path : pathlib.Path
      The application TOML.

  Returns
  -------
  SequenceConfig or None
      A3 settings, or None for a scalar experiment.
  """
  with path.open("rb") as stream:
    raw = tomllib.load(stream)
  if "sequence" not in raw:
    return None
  kw = raw["sequence"]
  if set(raw) != {"sequence"} or not isinstance(kw, dict):
    raise ValueError("A3 configuration must contain only [sequence]")
  unknown = set(kw) - {f.name for f in fields(SequenceConfig)}
  if unknown:
    raise ValueError(f"Unknown sequence settings {sorted(unknown)}")
  for key in ("data_dir", "model_path", "train", "test", "warmup_start"):
    if key not in kw:
      raise ValueError(f"sequence must specify {key}")
  for key in ("data_dir", "model_path"):
    kw[key] = Path(kw[key]).expanduser()
  for key in ("train", "test"):
    kw[key] = _dates(kw[key], key)
  kw["warmup_start"] = _date(kw["warmup_start"], "warmup_start")
  kw["stations"] = _stations(kw.get("stations", "all"))
  kw["lead_hours"] = tuple(kw.get("lead_hours", LEADS))
  return SequenceConfig(**kw)


@dataclass(frozen=True)
class StationPanel:
  """One station on a complete daily grid with explicit missing slots.

  Rows index 00 UTC issues and columns index scheduled leads. Negative
  source rows mark gaps. A slot enters the context once its verification
  and all three measured responses are available.
  """

  station: int
  issue: np.ndarray
  valid: np.ndarray
  train: np.ndarray
  test: np.ndarray
  row: np.ndarray
  available_at: np.ndarray
  available: np.ndarray
  shifted: np.ndarray
  ensemble_lead: np.ndarray
  x: np.ndarray
  features: tuple[str, ...]
  y: np.ndarray
  derived: np.ndarray
  leads: tuple[int, ...] = LEADS

  def history(
    self, values: np.ndarray, indices: np.ndarray, length: int
  ) -> np.ndarray:
    """Extract aligned histories and mask late reports including midnight.

    Parameters
    ----------
    values : numpy.ndarray
        Values indexed by issue, lead and channel.
    indices : numpy.ndarray
        Indices of the forecast issues.
    length : int
        Number of three-hour steps ending at the forecast issue instant.

    Returns
    -------
    numpy.ndarray
        History of shape (batch, length, channels), NaN where unavailable.
    """
    days, lead = _slots(indices, length)
    mask = (
      (days >= 0)
      & self.available[days, lead]
      & (self.available_at[days, lead] <= self.issue[indices, None])
    )
    return np.where(mask[..., None], values[days, lead], np.nan)

  def known(self, indices: np.ndarray, length: int) -> np.ndarray:
    """Select the weather predictors up to the end of the current issue.

    Parameters
    ----------
    indices : numpy.ndarray
        Indices of the forecast issues.
    length : int
        Historical steps.

    Returns
    -------
    numpy.ndarray
        Historical and current predictors (batch, length + 8, channels).
    """
    days, lead = _slots(indices, length)
    valid = (days >= 0) & (self.row[days, lead] >= 0)
    past = np.where(valid[..., None], self.x[days, lead], np.nan)
    return np.concatenate([past, self.x[indices]], axis=1)


def _slots(indices: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
  offsets = indices[:, None] * len(LEADS) + np.arange(-length, 0)
  return np.maximum(offsets // len(LEADS), -1), offsets % len(LEADS)


def load_panels(
  config: SequenceConfig, stations: tuple[int, ...]
) -> Iterator[StationPanel]:
  """Read all requested stations in a single pass through the aligned files.

  Parameters
  ----------
  config : SequenceConfig
      The schedule and data directory.
  stations : tuple of int
      Station IDs for this worker.

  Yields
  ------
  StationPanel
      The panel for one station, including split gaps and warm-up.
  """
  issue = np.arange(
    np.datetime64(config.warmup_start, "D"),
    np.datetime64(config.test[1], "D") + 1,
  ).astype("datetime64[ns]")
  valid = issue[:, None] + np.array(LEADS, dtype="timedelta64[h]")
  # In the absence of a known lag a verification at the issue instant
  # must wait for the next forecast.
  lag = (
    np.timedelta64(1, "ns")
    if config.reporting_lag_hours is None
    else np.timedelta64(config.reporting_lag_hours, "h")
  )
  with (
    xr.open_dataset(config.data_dir / "x.nc", engine="h5netcdf") as x,
    xr.open_dataset(config.data_dir / "y.nc", engine="h5netcdf") as y,
  ):
    check_aligned(x, y)
    ids = np.asarray(x["station_id"].values)
    ref = np.asarray(
      x["forecast_reference_time"].values, dtype="datetime64[ns]"
    )
    hours = lead_in_hours(x["t"].values)
    rows = np.flatnonzero(
      np.isin(ids, stations)
      & np.isin(hours, LEADS)
      & (ref >= issue[0])
      & (ref <= issue[-1])
      & (ref == ref.astype("datetime64[D]"))
    )
    anchors = ref[rows]
    stations_selected = ids[rows]
    scheduled = hours[rows]
    ens = lead_in_hours(x["coe:leadtime"].values)[rows]
    means = sorted(str(n) for n in x.data_vars if str(n).endswith("_ensavg"))
    if not means:
      raise ValueError("A3 requires ensemble mean covariates in x.nc")
    names = (
      *means,
      "time:sin_hourofday",
      "time:cos_hourofday",
      "time:sin_dayofyear",
      "time:cos_dayofyear",
    )
    predictors = np.column_stack([x[n].values[rows] for n in names])
    obs = np.column_stack([y[n].values[rows] for n in (*MODELED, *DERIVED)])
  for station in stations:
    take = stations_selected == station
    if not take.any():
      raise ValueError(
        f"station {station} must have 00 UTC cases in the configured period"
      )
    day = np.searchsorted(issue, anchors[take])
    step = np.searchsorted(LEADS, scheduled[take])
    if len(np.unique(day * len(LEADS) + step)) != len(day):
      raise ValueError(f"station {station} has duplicate issue and lead keys")
    shape = valid.shape
    row = np.full(shape, -1, dtype=np.int64)
    row[day, step] = rows[take]
    age = np.full(shape, np.nan)
    age[day, step] = ens[take]
    if (
      not np.isfinite(ens[take]).all()
      or not np.isfinite(predictors[take]).all()
    ):
      raise ValueError(f"station {station} must have finite predictors")
    # Keep absent NWP rows on the clock, with an explicit presence channel.
    features = (*names, "scheduled_lead", "forecast_present")
    xx = np.zeros((*shape, len(features)))
    xx[day, step, : len(names)] = predictors[take]
    xx[..., -2] = LEADS
    xx[..., -1] = row >= 0
    yy = np.full((*shape, len(MODELED) + len(DERIVED)), np.nan)
    yy[day, step] = obs[take]
    yield StationPanel(
      station=station,
      issue=issue,
      valid=valid,
      train=(issue >= np.datetime64(config.train[0]))
      & (issue <= np.datetime64(config.train[1])),
      test=(issue >= np.datetime64(config.test[0]))
      & (issue <= np.datetime64(config.test[1])),
      row=row,
      available_at=valid + lag,
      available=np.isfinite(yy[..., :3]).all(axis=-1),
      shifted=(row >= 0) & (age != LEADS),
      ensemble_lead=age,
      x=xx,
      features=features,
      y=yy[..., :3],
      derived=yy[..., 3:],
    )
