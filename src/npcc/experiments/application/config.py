"""The weather application's settings, read from one TOML file.

One ``[application]`` table names the data and the cases that enter, the one
backend every regression uses and its checkpoint, the context lengths ``L``
swept as an axis, the copulas' feature transform, and the Monte Carlo
settings. Every regression -- the three
margins, every chain factor, every pair direction -- is a one-step
forecaster of that backend, so the backend must require chronological
history; switching it is one value, or ``--backend`` on the command line.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from npcc.core.registry import ONE_STEP_BATCH_SIZE, backend_spec
from npcc.experiments.application.data import CaseSelection

if TYPE_CHECKING:
  from collections.abc import Mapping

#: The feature transforms a copula regression may read its conditioning
#: scores on, as the simulation study's forecasting setting allows them.
FEATURE_TRANSFORMS = ("identity", "probit")
#: How the vine mixture's members draw: along their sampler's one order, or
#: from the equal-weight mixture over every order their variables can be
#: drawn in (:meth:`~npcc.RosenblattVinecop.order_inverse_rosenblatt`).
VINE_DRAWS = ("onedir", "orders")


def _date(value: object, name: str) -> dt.date:
  """A TOML date, or an ISO date string."""
  if isinstance(value, dt.datetime):
    raise TypeError(f"{name} must be a date without a time; got {value}")
  if isinstance(value, dt.date):
    return value
  if isinstance(value, str):
    try:
      return dt.date.fromisoformat(value)
    except ValueError as exc:
      raise ValueError(f"{name} must be an ISO date; got {value!r}") from exc
  raise ValueError(f"{name} must be a date; got {value!r}")


def _dates(value: object, name: str) -> tuple[dt.date, dt.date]:
  if not isinstance(value, list) or len(value) != 2:
    raise ValueError(f"{name} must be [first, last], two dates; got {value!r}")
  return _date(value[0], name), _date(value[1], name)


def _ints(value: object, name: str) -> tuple[int, ...]:
  if not isinstance(value, list) or not all(type(v) is int for v in value):
    raise ValueError(f"{name} must be a list of integers; got {value!r}")
  return tuple(int(v) for v in value)


def _stations(value: object) -> tuple[int, ...] | None:
  if value == "all":
    return None
  return _ints(value, "stations")


@dataclass(frozen=True)
class ApplicationConfig:
  """Settings of the weather application, shared by every cell.

  A cell is one station at one context length; everything else here is the
  same in every cell.

  Attributes
  ----------
  data_dir : pathlib.Path
      The folder holding ``x.nc`` and ``y.nc``.
  selection : CaseSelection
      The issue hour, the lead and the training and test dates. Every row
      before the test period is warm-up and history; nothing is refitted.
  context_lengths : tuple of int
      The context lengths ``L`` of every forecaster, one cell each.
  feature_transform : {"identity", "probit"}
      The scale every chain factor and pair direction reads its conditioning
      scores on; a required setting, chosen with the simulation study's.
  backend : str
      The registered one-step forecaster of every regression.
  model_paths : mapping of str to pathlib.Path
      Each backend's checkpoint; a backend without one gets no
      ``model_path``, as a test double does.
  stations : tuple of int or None
      The stations; ``None`` for every station in the data.
  verify : bool
      Whether the data files must be the published ones.
  reporting_lag_hours : int
      Hours from an observation's valid time until it is known.
  min_history : int
      The fewest observed rows in a window that a forecast needs.
  past_observations : bool
      ``Z`` beyond each regression's own past and the known predictors:
      ``True`` adds the three measured variables' past values as past-only
      covariates of every regression.
  k : int
      Members of each mixture.
  device : str
      The device of every backend, unless the command line names one.
  batch_size : int
      Windows per forecaster call.
  base_seed : int
      The seed every draw derives from, with the station and the issue date.
  n_draws : int
      Scenarios per scored issue and sampled arm, for the energy and
      variogram scores and the derived variables' CRPS.
  draw_stride : int
      Days between scored issues: the draw scores are read at the first
      test issue and every ``draw_stride``-th day after it; the log score
      and the margins' scores at every test issue.
  save_draws : bool
      Whether each cell keeps its scenarios, on every variable's scale.
  vine_draws : {"onedir", "orders"}
      How each vine member draws: ``"onedir"`` inverts every edge's first
      argument given its second, along the sampler's one order;
      ``"orders"`` draws each scenario along one of the ``2 ** (d - 1)``
      orders the member's variables can be drawn in, uniform and
      independent per scenario, the sampler of the orders density.
  """

  data_dir: Path
  selection: CaseSelection
  context_lengths: tuple[int, ...]
  feature_transform: Literal["identity", "probit"]
  backend: str = "tsicl"
  model_paths: Mapping[str, Path] = field(default_factory=dict)
  stations: tuple[int, ...] | None = None
  verify: bool = True
  reporting_lag_hours: int = 1
  min_history: int = 64
  past_observations: bool = False
  k: int = 5
  device: str = "cpu"
  batch_size: int = ONE_STEP_BATCH_SIZE
  base_seed: int = 317
  n_draws: int = 100
  draw_stride: int = 7
  save_draws: bool = True
  vine_draws: Literal["onedir", "orders"] = "onedir"

  def __post_init__(self) -> None:
    """Refuse settings no cell can run."""
    if not backend_spec(self.backend).requires_chronological_history:
      raise ValueError(
        f"backend must be a one-step forecaster, which requires "
        f"chronological history; got {self.backend!r}"
      )
    if self.stations is not None and (
      not self.stations
      or min(self.stations) < 0
      or len(set(self.stations)) != len(self.stations)
    ):
      raise ValueError(
        f"stations must be distinct nonnegative IDs; got {self.stations}"
      )
    if not self.context_lengths or len(set(self.context_lengths)) != len(
      self.context_lengths
    ):
      raise ValueError(
        f"context_lengths must be distinct; got {self.context_lengths}"
      )
    for name, lower in (
      ("batch_size", 1),
      ("n_draws", 4),
      ("draw_stride", 1),
      ("min_history", 2),
      ("reporting_lag_hours", 0),
      ("base_seed", 0),
      ("k", 1),
    ):
      value = getattr(self, name)
      if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}; got {value}")
    if self.feature_transform not in FEATURE_TRANSFORMS:
      raise ValueError(
        f"feature_transform must be one of {FEATURE_TRANSFORMS}, as the "
        f"simulation study's forecasting cells allow; got "
        f"{self.feature_transform!r}"
      )
    if self.vine_draws not in VINE_DRAWS:
      raise ValueError(
        f"vine_draws must be one of {VINE_DRAWS}; got {self.vine_draws!r}"
      )
    for name in ("verify", "save_draws", "past_observations"):
      if type(getattr(self, name)) is not bool:
        raise ValueError(f"{name} must be a boolean")
    shortest = self.min_history + self.pending_rows
    if min(self.context_lengths) < shortest:
      raise ValueError(
        f"context_lengths must each hold min_history and the pending rows, "
        f"{shortest}; got {self.context_lengths}"
      )

  @property
  def pending_rows(self) -> int:
    """Daily rows whose observation is not yet verified at an issue.

    The forecast issued on day ``r`` is verified ``lead + lag`` hours later,
    so on day ``s`` it is available only if ``24 (s - r) >= lead + lag``.
    """
    return (self.selection.lead_hours + self.reporting_lag_hours - 1) // 24

  @property
  def model_path(self) -> Path | None:
    """The checkpoint of :attr:`backend`, or ``None`` without one."""
    return self.model_paths.get(self.backend)

  def with_backend(self, backend: str) -> ApplicationConfig:
    """The same settings with another backend.

    Parameters
    ----------
    backend : str
        A registered one-step forecaster.

    Returns
    -------
    ApplicationConfig
        A copy; its checkpoint is the one :attr:`model_paths` names.
    """
    return replace(self, backend=backend)

  def with_vine_draws(
    self, vine_draws: Literal["onedir", "orders"]
  ) -> ApplicationConfig:
    """The same settings with another vine sampler.

    Parameters
    ----------
    vine_draws : {"onedir", "orders"}
        How each vine member draws; see :attr:`vine_draws`.

    Returns
    -------
    ApplicationConfig
        A copy.
    """
    return replace(self, vine_draws=vine_draws)

  def with_context_lengths(
    self, context_lengths: tuple[int, ...]
  ) -> ApplicationConfig:
    """The same settings at other context lengths.

    Parameters
    ----------
    context_lengths : tuple of int
        The context lengths ``L`` to sweep.

    Returns
    -------
    ApplicationConfig
        A copy.
    """
    return replace(self, context_lengths=tuple(context_lengths))

  def backend_kwargs(self, context_length: int) -> dict[str, object]:
    """The settings of every forecaster's windows.

    Parameters
    ----------
    context_length : int
        The cell's ``L``.

    Returns
    -------
    dict
        ``backend_kwargs`` for :func:`npcc.create_backend`.
    """
    kwargs: dict[str, object] = {
      "context_length": context_length,
      "history_columns": 3 if self.past_observations else 0,
      "pending_rows": self.pending_rows,
      "min_history": self.min_history,
    }
    if self.model_path is not None:
      kwargs["model_path"] = str(self.model_path)
    return kwargs

  def echo(self) -> dict[str, object]:
    """Every setting, as JSON-able values.

    Returns
    -------
    dict
        The fields, dates and paths as strings.
    """
    out: dict[str, object] = {
      f.name: getattr(self, f.name) for f in fields(self)
    }
    out["model_paths"] = {k: str(v) for k, v in self.model_paths.items()}
    out["data_dir"] = str(self.data_dir)
    selection: dict[str, object] = {
      "train": [d.isoformat() for d in self.selection.train],
      "test": [d.isoformat() for d in self.selection.test],
      "lead_hours": self.selection.lead_hours,
      "init_hour": self.selection.init_hour,
    }
    # Only when set, so a configuration without history keeps its signature.
    if self.selection.history is not None:
      selection["history"] = [d.isoformat() for d in self.selection.history]
    out["selection"] = selection
    out["stations"] = None if self.stations is None else list(self.stations)
    out["context_lengths"] = list(self.context_lengths)
    return out


def load_config(path: Path) -> ApplicationConfig:
  """Read the ``[application]`` table of a TOML file.

  Parameters
  ----------
  path : pathlib.Path
      The configuration file.

  Returns
  -------
  ApplicationConfig
      The settings.

  Raises
  ------
  ValueError
      If the file holds another table, or a setting is missing, unknown or
      invalid.
  """
  raw = tomllib.loads(Path(path).read_text())
  if set(raw) != {"application"} or not isinstance(raw["application"], dict):
    raise ValueError(
      f"{path} must hold one [application] table; got {sorted(raw)}"
    )
  args = dict(raw["application"])
  try:
    selection = CaseSelection(
      train=_dates(args.pop("train"), "train"),
      test=_dates(args.pop("test"), "test"),
      history=(
        _dates(args.pop("history"), "history") if "history" in args else None
      ),
      init_hour=args.pop("init_hour", 0),
      lead_hours=args.pop("lead_hours", 24),
      min_cases=2,
    )
    if any(
      type(v) is not int for v in (selection.init_hour, selection.lead_hours)
    ):
      raise ValueError("init_hour and lead_hours must be integers")
    paths = args.pop("model_paths", {})
    if not isinstance(paths, dict):
      raise TypeError(f"model_paths must be a table; got {paths!r}")
    return ApplicationConfig(
      data_dir=Path(args.pop("data_dir")).expanduser(),
      selection=selection,
      context_lengths=_ints(args.pop("context_lengths"), "context_lengths"),
      model_paths={str(k): Path(str(v)).expanduser() for k, v in paths.items()},
      stations=_stations(args.pop("stations", "all")),
      **args,
    )
  except (TypeError, KeyError) as exc:
    raise ValueError(f"Invalid [application] settings ({exc})") from exc
