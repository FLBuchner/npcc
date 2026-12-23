"""The weather application's sweep: one cell per station and context length.

A cell fits one station's margins and copulas at one ``L`` and scores its
test year. Cells run under the study harness (:func:`~npcc.experiments.
_study.sweep`): each checkpoints its rows under ``out/cells/<key>/`` the
moment it finishes, beside its stored arrays, so ``--resume`` reuses every
finished cell once the run's signature matches, and ``--shard I/K`` splits
the cells between processes.

A cell's folder holds, beside its row tables, ``predictions.npz`` (the
margins' PITs and log densities at every row and the test quantiles),
``logs.npz`` (every arm's and every member's copula log density at every
row) and, with ``save_draws``, ``draws.npz`` (each sampled arm's draws on
all five scales at every scored issue).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.experiments._study import release_gpu, sorted_frame, sweep
from npcc.experiments.application.data import (
  data_sha256,
  file_sha256,
  load_station,
  station_ids,
  verify_data,
)
from npcc.experiments.application.forecast import (
  ARMS,
  SAMPLED,
  copula_data,
  copula_logs,
  fit_margins,
  fit_mixtures,
  inverse_margins,
  marginal_rows,
  scored_issues,
  simulate,
)
from npcc.experiments.application.scores import VARIABLES, score_draws
from npcc.experiments.application.series import DailySeries, daily_series
from npcc.experiments.scores import joint_nll
from npcc.experiments.study._timing import StepTimer

if TYPE_CHECKING:
  from pathlib import Path

  from npcc.experiments._study import RunConfig
  from npcc.experiments.application.config import ApplicationConfig

logger = logging.getLogger(__name__)

Rows = list[dict[str, object]]

#: The row tables every cell produces, in order.
TABLES = ("log_scores", "draw_scores", "margins", "members", "timing")
_ORDER = {
  "log_scores": ["station", "context_length", "issue", "arm"],
  "draw_scores": ["station", "context_length", "issue", "arm"],
  "margins": ["station", "context_length", "issue", "variable"],
  "members": ["station", "context_length", "issue", "decomposition", "member"],
}


@dataclass(frozen=True)
class Cell:
  """One station at one context length.

  Attributes
  ----------
  station : int
      The station id.
  context_length : int
      ``L``, every forecaster's window.
  """

  station: int
  context_length: int

  @property
  def key(self) -> str:
    """The cell's folder name, such as ``s007_L365``."""
    return f"s{self.station:03d}_L{self.context_length}"


def application_cells(
  cfg: ApplicationConfig, stations: tuple[int, ...] | None = None
) -> list[Cell]:
  """Every cell of a run, station by station.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings, which name the context lengths.
  stations : tuple of int, optional
      The stations, from the configured ones; every configured station by
      default, and every station in the data when none is configured.

  Returns
  -------
  list of Cell
      One cell per station and context length.

  Raises
  ------
  ValueError
      If a station is repeated or outside the configured ones.
  """
  ids = stations or cfg.stations or station_ids(cfg.data_dir)
  if len(set(ids)) != len(ids) or (
    cfg.stations is not None and not set(ids) <= set(cfg.stations)
  ):
    raise ValueError(
      f"stations must be distinct and among the configured ones; got {ids}"
    )
  return [Cell(s, length) for s in ids for length in cfg.context_lengths]


def checkpoint_digest(path: Path | None) -> dict[str, str] | str | None:
  """Fingerprint a checkpoint file, or every file of a checkpoint folder.

  Parameters
  ----------
  path : pathlib.Path or None
      Local model weights: a file, or a folder of them; ``None`` for a
      backend that reads none.

  Returns
  -------
  dict, str or None
      The digest of the file, or of each file in the folder by its name;
      hidden files, such as a download cache, are left out.
  """
  if path is None:
    return None
  if path.is_dir():
    return {
      f.name: file_sha256(f)
      for f in sorted(path.iterdir())
      if f.is_file() and not f.name.startswith(".")
    }
  return file_sha256(path)


def signature(cfg: ApplicationConfig) -> str:
  """Stable hash of everything that changes what a cell computes.

  The stations and context lengths are left out, since a cell is keyed by
  its own, so a run that grows resumes on the cells it has; so are the
  device, the batch size and ``save_draws``, which change throughput or
  what is kept, not any score.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings.

  Returns
  -------
  str
      A SHA-256 hex digest.
  """
  echo = cfg.echo()
  for name in ("stations", "context_lengths", "device", "batch_size"):
    echo.pop(name)
  echo.pop("save_draws")
  echo.pop("model_paths")
  echo.pop("data_dir")
  payload = {
    "schema": "npcc-application/a1-v2",
    "settings": echo,
    "inputs": verify_data(cfg.data_dir)
    if cfg.verify
    else data_sha256(cfg.data_dir),
    "checkpoint": checkpoint_digest(cfg.model_path),
  }
  text = json.dumps(payload, sort_keys=True, default=str)
  return hashlib.sha256(text.encode()).hexdigest()


def load_series(cfg: ApplicationConfig, cell: Cell) -> DailySeries:
  """A cell's station on the daily clock, its warm-up checked.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings.
  cell : Cell
      The cell.

  Returns
  -------
  DailySeries
      The station's series at the cell's context length.
  """
  data = load_station(cfg.data_dir, cell.station, cfg.selection, sha256=None)
  series = daily_series(data, cfg, cell.context_length)
  series.check_warmup()
  return series


def _log_steps(cell: Cell, timer: StepTimer, start: int) -> int:
  """Log the steps timed since row ``start``; the next start."""
  for row in timer.rows[start:]:
    label = row["variable"]
    if label is None:
      label = row["decomposition"] or ""
    logger.info(
      "%s: %s %s, %.1f s", cell.key, row["step"], label, row["seconds"]
    )
  return len(timer.rows)


def preflight(
  cfg: ApplicationConfig, stations: tuple[int, ...] | None = None
) -> list[str]:
  """Check every cell's data and warm-up, fitting nothing.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings.
  stations : tuple of int, optional
      The stations; as in :func:`application_cells`.

  Returns
  -------
  list of str
      One line per cell.
  """
  if cfg.verify:
    verify_data(cfg.data_dir)
  lines = []
  for cell in application_cells(cfg, stations):
    series = load_series(cfg, cell)
    lines.append(
      f"{cell.key}: days {len(series.issue)}, test "
      f"{int(series.test.sum())}, lead {cfg.selection.lead_hours} h"
    )
  return lines


def compute_cell(
  cell: Cell, cfg: ApplicationConfig, *, device: str, cell_dir: Path
) -> list[Rows]:
  """Fit and score one cell, and store its arrays in ``cell_dir``.

  Parameters
  ----------
  cell : Cell
      The cell.
  cfg : ApplicationConfig
      The settings.
  device : str
      The device of every forecaster.
  cell_dir : pathlib.Path
      The cell's folder; the sweep marks the cell done only after this
      returns.

  Returns
  -------
  list of Rows
      One list of rows per entry of :data:`TABLES`, in order.

  Raises
  ------
  ValueError
      If an arm has no finite copula density at a test issue.
  """
  series = load_series(cfg, cell)
  timer = StepTimer(
    torch.device(device),
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "backend": cfg.backend,
    },
  )
  margins = fit_margins(series, device, timer)
  logged = _log_steps(cell, timer, 0)
  mixtures = fit_mixtures(series, copula_data(margins.pits), device, timer)
  logged = _log_steps(cell, timer, logged)
  logs, members = copula_logs(mixtures)
  tests = np.flatnonzero(series.test)
  for name, values in logs.items():
    if not np.isfinite(values[tests]).all():
      raise ValueError(
        f"The {name} copula must have a finite density at every test issue; "
        "check the warm-up with the preflight stage"
      )
  logs["independence"] = np.zeros(len(series.issue))
  scored = scored_issues(series)
  uniforms = simulate(series, mixtures, scored, device, timer)
  logged = _log_steps(cell, timer, logged)
  del mixtures
  scale = np.nanstd(series.y[series.training_rows()], axis=0)
  case = {
    "station": cell.station,
    "context_length": cell.context_length,
  }
  log_scores: Rows = [
    {**case, "issue": series.issue[i], "arm": arm, "joint_nll": float(v)}
    for arm in ARMS
    for i, v in zip(
      tests,
      joint_nll(logs[arm][tests], margins.logpdf[tests]),
      strict=True,
    )
  ]
  draw_scores: Rows = []
  draws: dict[str, np.ndarray] = {}
  # The test quantiles are stored by test row; the scored rows are a subset.
  at = np.searchsorted(tests, scored)
  with timer.step("score"):
    for arm in SAMPLED:
      draws[arm] = inverse_margins(uniforms[arm], margins.quantiles[at])
      frame = score_draws(series.y[scored], draws[arm], scale)
      frame.insert(0, "arm", arm)
      frame.insert(0, "issue", series.issue[scored])
      for name, value in reversed(case.items()):
        frame.insert(0, name, value)
      draw_scores.extend(frame.to_dict("records"))
  _log_steps(cell, timer, logged)
  cell_dir.mkdir(parents=True, exist_ok=True)
  np.savez(
    cell_dir / "predictions.npz",
    issue=series.issue,
    test=series.test,
    pits=margins.pits,
    logpdf=margins.logpdf,
    quantiles=margins.quantiles,
  )
  np.savez(
    cell_dir / "logs.npz",
    allow_pickle=False,
    issue=series.issue,
    **logs,
    **{f"{k}_members": v for k, v in members.items()},
  )
  if cfg.save_draws:
    np.savez(
      cell_dir / "draws.npz",
      allow_pickle=False,
      issue=series.issue[scored],
      variables=np.array(VARIABLES),
      **{k: v.astype(np.float32) for k, v in draws.items()},
    )
  member_rows = [
    {
      **case,
      "issue": series.issue[i],
      "decomposition": name.removesuffix("-mixture"),
      "member": j,
      "copula_logpdf": float(values[j, i]),
    }
    for name, values in members.items()
    for j in range(len(values))
    for i in tests
  ]
  release_gpu()
  return [
    log_scores,
    draw_scores,
    marginal_rows(series, margins),
    member_rows,
    timer.rows,
  ]


def run_application(
  cfg: ApplicationConfig,
  run: RunConfig,
  *,
  stations: tuple[int, ...] | None = None,
  resume: bool = False,
) -> tuple[dict[str, pd.DataFrame], float]:
  """Sweep every cell, checkpointing each as it finishes.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings.
  run : RunConfig
      Output folder, format, workers and shard; its device, when set,
      overrides the configuration's.
  stations : tuple of int, optional
      The stations; as in :func:`application_cells`.
  resume : bool, default=False
      Reuse the cells already finished in ``run.out``.

  Returns
  -------
  tables : dict of str to pandas.DataFrame
      Every cell's rows, one table per entry of :data:`TABLES`.
  wall : float
      Seconds spent computing the pending cells.
  """
  device = run.device or cfg.device
  cells_root = run.out / "cells"
  frames, wall = sweep(
    application_cells(cfg, stations),
    lambda cell: compute_cell(
      cell, cfg, device=device, cell_dir=cells_root / cell.key
    ),
    tables=TABLES,
    run=run,
    signature=signature(cfg),
    study="application",
    resume=resume,
  )
  tables = {
    name: sorted_frame(frame, _ORDER[name]) if name in _ORDER else frame
    for name, frame in zip(TABLES, frames, strict=True)
  }
  return tables, wall


def summarize_timing(timing: pd.DataFrame) -> pd.DataFrame:
  """Seconds per step, summed over a cell's variables, across cells.

  Parameters
  ----------
  timing : pandas.DataFrame
      The ``timing`` table.

  Returns
  -------
  pandas.DataFrame
      Per context length, step and decomposition: the number of cells, and
      the mean, the maximum and the total of each cell's seconds.
  """
  keys = ["context_length", "step", "decomposition", "k"]
  per_cell = timing.groupby(["station", *keys], dropna=False, as_index=False)[
    "seconds"
  ].sum()
  summary = per_cell.groupby(keys, dropna=False, as_index=False).agg(
    cells=("seconds", "size"),
    mean_seconds=("seconds", "mean"),
    max_seconds=("seconds", "max"),
    total_seconds=("seconds", "sum"),
  )
  return cast("pd.DataFrame", summary)
