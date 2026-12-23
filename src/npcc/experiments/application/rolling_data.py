"""One daily forecast per station, as a regular daily series."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from npcc.core.registry import ONE_STEP_BATCH_SIZE
from npcc.experiments.application.config import _dates, _stations
from npcc.experiments.application.data import CaseSelection, StationData

#: The chronological backends a study may name, for margins and copulas.
BACKENDS = ("tsicl", "timesfm", "timestral")


@dataclass(frozen=True)
class RollingConfig:
  """Single-lead study settings, with training dates including the warm-up.

  ``past_observations`` chooses the conditioning set ``Z`` beyond the
  response's own past and the known predictors: with it, every regression --
  margin, chain factor, pair direction -- also reads the three measured
  variables' past values as past-only covariates.
  """

  data_dir: Path
  model_path: Path
  selection: CaseSelection
  context_length: int
  backend: str = "tsicl"
  copula_backend: str | None = None
  copula_model_path: Path | None = None
  stations: tuple[int, ...] | None = None
  verify: bool = True
  reporting_lag_hours: int = 1
  min_history: int = 64
  past_observations: bool = False
  k: int = 5
  device: str = "cpu"
  batch_size: int = ONE_STEP_BATCH_SIZE
  base_seed: int = 317
  n_draws: int = 500
  save_draws: bool = True

  @property
  def dependence(self) -> str:
    """Backend of every chain factor and pair direction."""
    return self.copula_backend or self.backend

  @property
  def dependence_path(self) -> Path:
    """Local weights of the copula's regressions."""
    return self.copula_model_path or self.model_path

  @property
  def pending_rows(self) -> int:
    """Daily rows whose observation is not yet verified at an issue.

    The forecast issued on day ``r`` is verified ``lead + lag`` hours later,
    so on day ``s`` it is available only if ``24 (s - r) >= lead + lag``.
    """
    return (self.selection.lead_hours + self.reporting_lag_hours - 1) // 24

  def __post_init__(self) -> None:
    for name in ("backend", "dependence"):
      if getattr(self, name) not in BACKENDS:
        raise ValueError(
          f"{name} must be one of {BACKENDS}; got {getattr(self, name)!r}"
        )
    if self.copula_backend is not None and self.copula_model_path is None:
      raise ValueError("copula_backend requires copula_model_path")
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
      ("k", 1),
    ):
      value = getattr(self, name)
      if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}; got {value}")
    for name in ("verify", "save_draws", "past_observations"):
      if type(getattr(self, name)) is not bool:
        raise ValueError(f"{name} must be a boolean")
    if self.min_history + self.pending_rows > self.context_length:
      raise ValueError(
        "context_length must accommodate min_history and reporting delay"
      )

  def backend_kwargs(self, path: Path, modeled: int) -> dict[str, object]:
    """The settings of every forecaster's windows.

    Parameters
    ----------
    path : pathlib.Path
        The forecaster's checkpoint.
    modeled : int
        The number of modeled variables, whose past values are the past-only
        columns under ``past_observations``.

    Returns
    -------
    dict
        ``backend_kwargs`` for :func:`npcc.create_backend`.
    """
    return {
      "model_path": str(path),
      "context_length": self.context_length,
      "history_columns": modeled if self.past_observations else 0,
      "pending_rows": self.pending_rows,
      "min_history": self.min_history,
    }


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
    return RollingConfig(
      data_dir=Path(args.pop("data_dir")).expanduser(),
      model_path=Path(args.pop("model_path")).expanduser(),
      stations=_stations(args.pop("stations", "all")),
      selection=selection,
      **args,
    )
  except (TypeError, KeyError) as exc:
    raise ValueError(f"Invalid rolling settings ({exc})") from exc


@dataclass(frozen=True)
class DailySeries:
  """A station's issues on a regular daily clock, gap rows included.

  Row ``s`` is the forecast issued on day ``s`` of the clock. A day without a
  complete record is a gap row, NaN in every response and covariate, so
  that every window of a chronological backend keeps its spacing.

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
  y : numpy.ndarray, shape (T, k)
      The responses in their own units, the ``modeled`` ones first.
  station : int
      The station id.
  modeled : int
      How many leading columns of ``y`` are modeled; the rest are derived.
  cfg : RollingConfig
      The clock and window settings.
  feature_names : tuple of str
      The names of ``x``'s columns.
  """

  issue: np.ndarray
  valid: np.ndarray
  test: np.ndarray
  x: np.ndarray
  y: np.ndarray
  station: int
  modeled: int
  cfg: RollingConfig
  feature_names: tuple[str, ...] = ()

  @cached_property
  def observed(self) -> np.ndarray:
    """The rows with a complete record."""
    return np.asarray(np.isfinite(self.y[:, : self.modeled]).all(1))

  def features(self) -> np.ndarray:
    """The covariates every regression reads, ``Z`` beyond the own past.

    Returns
    -------
    numpy.ndarray, shape (T, p) or (T, p + modeled)
        The known predictors, followed, with ``past_observations``, by the
        modeled responses as trailing past-only columns.
    """
    if not self.cfg.past_observations:
      return self.x
    return np.column_stack([self.x, self.y[:, : self.modeled]])

  def training_rows(self) -> np.ndarray:
    """The rows verified before the first test issue.

    Returns
    -------
    numpy.ndarray of bool
        Observed training rows whose observation is reported by then.
    """
    first = self.issue[self.test][0]
    lag = np.timedelta64(self.cfg.reporting_lag_hours, "h")
    return self.observed & ~self.test & (self.valid + lag <= first)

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
    start = np.maximum(rows - cfg.context_length, 0)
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
          "adjust min_history and context_length."
        )


def daily_series(
  data: StationData,
  cfg: RollingConfig,
  variables: tuple[str, ...],
  *,
  modeled: int,
) -> DailySeries:
  """Place a station's issues on a daily clock, with gap rows where absent.

  Parameters
  ----------
  data : StationData
      Selected station data in chronological order.
  cfg : RollingConfig
      Clock and window settings.
  variables : tuple of str
      Ordered response names, the modeled ones first.
  modeled : int
      How many of them are modeled.

  Returns
  -------
  DailySeries
      Responses and known covariates, one row per day.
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
  columns = [data.column(name) for name in variables]
  y = np.full((n, len(variables)), np.nan)
  y[slot] = np.vstack([data.y_train, data.y_test])[:, columns]
  x = np.full((n, data.x_train.shape[1]), np.nan)
  x[slot] = np.vstack([data.x_train, data.x_test])
  test = np.zeros(n, dtype=bool)
  test[slot[len(data.time_train) :]] = True
  complete = np.isfinite(y[:, :modeled]).all(1) & np.isfinite(x).all(1)
  y[~complete] = np.nan
  x[~complete] = np.nan
  offset = issue[0] - first.astype(issue.dtype)
  issues = (first + np.arange(n)).astype(issue.dtype) + offset
  return DailySeries(
    issue=issues,
    valid=issues + np.timedelta64(cfg.selection.lead_hours, "h"),
    test=test & complete,
    x=x,
    y=y,
    station=data.station,
    modeled=modeled,
    cfg=cfg,
    feature_names=data.feature_names,
  )
