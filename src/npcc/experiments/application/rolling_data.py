"""One daily forecast per station with a verification clock for all histories."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from npcc.core.registry import ONE_STEP_BATCH_SIZE
from npcc.experiments.application.config import _dates, _stations
from npcc.experiments.application.data import CaseSelection, StationData


@dataclass(frozen=True)
class RollingConfig:
  """Single-lead study settings with training dates including warm-up."""

  data_dir: Path
  model_path: Path | None
  selection: CaseSelection
  backend: str = "tsicl"
  copula_backend: str | None = None
  copula_model_path: Path | None = None
  stations: tuple[int, ...] | None = None
  verify: bool = True
  reporting_lag_hours: int = 1
  context_length: int = 256
  min_history: int = 64
  device: str = "cpu"
  batch_size: int = ONE_STEP_BATCH_SIZE
  base_seed: int = 317
  n_draws: int = 500
  save_draws: bool = True

  @property
  def dependence(self) -> str:
    """Backend used for pair copulas at both levels."""
    return self.copula_backend or self.backend

  @property
  def dependence_path(self) -> Path:
    """Local weights used by the pair estimators."""
    path = self.copula_model_path or self.model_path
    if path is None:
      raise ValueError("A rolling vine requires a copula checkpoint")
    return path

  def __post_init__(self) -> None:
    if self.backend not in ("tsicl", "timesfm", "tabpfn", "emos"):
      raise ValueError(f"Unknown rolling backend {self.backend}")
    if self.copula_backend is not None and self.copula_backend not in (
      "tsicl",
      "timesfm",
      "tabpfn",
    ):
      raise ValueError(f"Unknown rolling copula backend {self.copula_backend}")
    if (self.model_path is None) != (self.backend == "emos"):
      raise ValueError("Supply model_path for every margin except EMOS")
    if self.dependence == "emos":
      raise ValueError(
        "EMOS margins require a copula_backend and copula_model_path"
      )
    if self.dependence != self.backend and self.copula_model_path is None:
      raise ValueError("A different copula backend requires copula_model_path")
    if (
      self.backend == "emos"
      and type(self.min_history) is int
      and self.min_history < 6
    ):
      raise ValueError("EMOS requires min_history >= 6")
    if self.stations is not None and (
      not self.stations
      or min(self.stations) < 0
      or len(set(self.stations)) != len(self.stations)
    ):
      raise ValueError(
        f"stations must be distinct nonnegative IDs; got {self.stations}"
      )
    for name, lower in (
      ("batch_size", 1),
      ("n_draws", 3),
      ("context_length", 2),
      ("min_history", 2),
      ("reporting_lag_hours", 0),
      ("base_seed", 0),
    ):
      value = getattr(self, name)
      if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}; got {value}")
    for name in ("verify", "save_draws"):
      if type(getattr(self, name)) is not bool:
        raise ValueError(f"{name} must be a boolean")
    missing = (self.selection.lead_hours + self.reporting_lag_hours - 1) // 24
    if self.min_history + missing > self.context_length:
      raise ValueError(
        "context_length must accommodate min_history and reporting delay"
      )


def load_rolling_config(path: Path) -> RollingConfig | None:
  """Read the chronological design when selected by the TOML file.

  Parameters
  ----------
  path : pathlib.Path
      Application configuration file.

  Returns
  -------
  RollingConfig or None
      Settings for a rolling study, or None for tabular studies.
  """
  raw = tomllib.loads(path.read_text())
  if "rolling" not in raw:
    return None
  if len(raw) != 1 or not isinstance(raw["rolling"], dict):
    raise ValueError("A rolling study must have only a [rolling] table")
  args = raw["rolling"]
  try:
    selection = CaseSelection(
      train=_dates(args.pop("train"), "train"),
      test=_dates(args.pop("test"), "test"),
      init_hour=args.pop("init_hour", 0),
      lead_hours=args.pop("lead_hours", 24),
      min_cases=2,
    )
    if any(
      type(v) is not int for v in (selection.init_hour, selection.lead_hours)
    ):
      raise ValueError("init_hour and lead_hours must be integers")
    if "copula_model_path" in args:
      args["copula_model_path"] = Path(args["copula_model_path"]).expanduser()
    path = args.pop("model_path", None)
    return RollingConfig(
      data_dir=Path(args.pop("data_dir")).expanduser(),
      model_path=Path(path).expanduser() if path is not None else None,
      stations=_stations(args.pop("stations", "all")),
      selection=selection,
      **args,
    )
  except (TypeError, KeyError) as exc:
    raise ValueError(f"Invalid rolling settings ({exc})") from exc


@dataclass(frozen=True)
class DailyCases:
  """Actual issue rows and their positions on the daily time axis."""

  issue: np.ndarray
  valid: np.ndarray
  test: np.ndarray
  x: np.ndarray
  y: np.ndarray
  station: int
  cfg: RollingConfig
  feature_names: tuple[str, ...] = ()

  @cached_property
  def _days(self) -> np.ndarray:
    return (self.issue - self.issue[0]).astype("timedelta64[D]").astype(int)

  @cached_property
  def lengths(self) -> np.ndarray:
    """Number of calendar slots in each history, including unverified days."""
    return np.minimum(self._days, self.cfg.context_length)

  @cached_property
  def _start(self) -> np.ndarray:
    return self._days.searchsorted(self._days - self.lengths)

  @cached_property
  def _stop(self) -> np.ndarray:
    return self.valid.searchsorted(
      self.issue - np.timedelta64(self.cfg.reporting_lag_hours, "h"),
      side="right",
    )

  def _enough(self, available: np.ndarray) -> np.ndarray:
    # Each window spans the verified rows in [start, stop). Prefix counts
    # keep eligibility checks linear in the number of dates.
    counts = np.r_[0, available.cumsum()]
    return counts[self._stop] - counts[self._start] >= self.cfg.min_history

  def eligible(self, values: np.ndarray) -> np.ndarray:
    """Find the issues with enough verified, complete history rows.

    Parameters
    ----------
    values : numpy.ndarray
        Values indexed by issue, including NaNs during warm-up.

    Returns
    -------
    numpy.ndarray
        Boolean mask over all issues, independent of the current response.
    """
    if len(values) != len(self.issue):
      raise ValueError(
        f"values must have {len(self.issue)} rows; got {len(values)}"
      )
    complete = np.isfinite(values).reshape(len(values), -1).all(1)
    return self._enough(np.asarray(complete))

  def check_warmup(self) -> None:
    """Check all three stages of history availability before inference."""
    available = np.ones(len(self.issue), dtype=bool)
    for stage in ("observations", "marginal PITs", "conditional PITs"):
      available &= self._enough(available)
      failed = np.flatnonzero(self.test & ~available)
      if len(failed):
        raise ValueError(
          f"Station {self.station} must have {self.cfg.min_history} verified "
          f"{stage} at {self.issue[failed[0]]}. Start training earlier or "
          "adjust min_history and context_length."
        )

  def history(self, i: int, values: np.ndarray) -> np.ndarray:
    """Place verified values on a daily grid ending one day before issue.

    Parameters
    ----------
    i : int
        Forecast row.
    values : numpy.ndarray
        Values indexed by actual issue rows.

    Returns
    -------
    numpy.ndarray
        Windows with missing and unverified dates marked by NaNs.
    """
    return self.windows(np.array([i]), values)[0]

  def windows(self, i: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Gather verified histories while retaining gaps on the daily grid.

    Parameters
    ----------
    i : numpy.ndarray
        Forecast row indices with equal history lengths, in batch order.
    values : numpy.ndarray
        Values indexed by actual issue rows.

    Returns
    -------
    numpy.ndarray
        Shape (batch, days, ...) with missing and pending slots set to NaN.
    """
    if len(values) != len(self.issue):
      raise ValueError(
        f"values must have {len(self.issue)} rows; got {len(values)}"
      )
    indices = self.indices(i)
    verified = indices >= 0
    windows = np.full((*indices.shape, *values.shape[1:]), np.nan)
    windows[verified] = values[indices[verified]]
    return windows

  def indices(self, i: np.ndarray) -> np.ndarray:
    """Locate verified rows by calendar day within each history.

    Parameters
    ----------
    i : numpy.ndarray
        Forecast row indices with equal history lengths, in batch order.

    Returns
    -------
    numpy.ndarray
        Shape (batch, days) with -1 for absent or unverified dates.
    """
    if i.ndim != 1 or not len(i):
      raise ValueError(f"i must be a nonempty vector; got shape {i.shape}")
    lengths = self.lengths[i]
    days = lengths[0]
    if (lengths != days).any():
      raise ValueError(f"History lengths must match; got {lengths}")
    # Keep only two row bounds per issue. Expand them for this batch and
    # place each verified row by calendar day, leaving absent slots empty.
    starts = self._start[i]
    counts = self._stop[i] - starts
    batch, offsets = np.nonzero(np.arange(days) < counts[:, None])
    rows = starts[batch] + offsets
    slots = days + self._days[rows] - self._days[i[batch]]
    indices = np.full((len(i), days), -1, dtype=np.intp)
    indices[batch, slots] = rows
    return indices


def daily_cases(
  data: StationData, cfg: RollingConfig, variables: tuple[str, ...]
) -> DailyCases:
  """Align observations with the known predictors of each issue.

  Parameters
  ----------
  data : StationData
      Selected station data in chronological order.
  cfg : RollingConfig
      Clock and context settings.
  variables : tuple of str
      Ordered response names.

  Returns
  -------
  DailyCases
      Aligned responses and known covariates.
  """
  valid = np.concatenate([data.time_train, data.time_test])
  issue = valid - np.timedelta64(cfg.selection.lead_hours, "h")
  test = np.arange(len(valid)) >= len(data.time_train)
  columns = [data.column(name) for name in variables]
  return DailyCases(
    issue,
    valid,
    test,
    np.vstack([data.x_train, data.x_test]),
    np.vstack([data.y_train, data.y_test])[:, columns],
    data.station,
    cfg,
    data.feature_names,
  )
