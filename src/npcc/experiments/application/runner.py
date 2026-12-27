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

The recalibrated independence copula, ``"recal"``, is not fitted with the
other arms: :func:`add_arms` adds it to every finished cell, fitted on the
PITs the cell stored, so a run that has finished gains it without fitting a
margin again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.experiments._study import (
  guard_manifest,
  read_table,
  release_gpu,
  replace_file,
  sorted_frame,
  sweep,
  write_table,
)
from npcc.experiments.application.data import (
  data_sha256,
  file_sha256,
  load_station,
  station_ids,
  verify_data,
)
from npcc.experiments.application.derived import RELATIVE_HUMIDITY
from npcc.experiments.application.forecast import (
  ARMS,
  RECAL,
  SAMPLED,
  copula_data,
  copula_logs,
  fit_margins,
  fit_mixtures,
  fit_recal,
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
  from collections.abc import Sequence
  from pathlib import Path

  from npcc.experiments._study import RunConfig
  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.data import StationData

logger = logging.getLogger(__name__)

Rows = list[dict[str, object]]

#: The row tables every cell produces, in order.
TABLES = ("log_scores", "draw_scores", "margins", "members", "timing")
#: The arms :func:`add_arms` adds to a finished cell.
ADDABLE = (RECAL,)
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
  what is kept, not any score. ``vine_draws`` enters only away from its
  default, so a run of the one-direction sampler has the signature of a
  configuration without the setting.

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
  if echo["vine_draws"] == "onedir":
    echo.pop("vine_draws")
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
  with timer.step("score"):
    for arm in SAMPLED:
      draws[arm] = inverse_margins(
        series, margins, uniforms[arm], scored, device
      )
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


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
  """Write ``arrays`` to ``path`` whole, as :func:`replace_file` does."""

  def write(partial: Path) -> None:
    # Through a handle: given a path, `np.savez` appends `.npz` to a name
    # that lacks it, and the partial file's does.
    with partial.open("wb") as f:
      np.savez(f, allow_pickle=False, **arrays)

  replace_file(path, write)


def add_arm(
  cell: Cell,
  cfg: ApplicationConfig,
  arm: str,
  *,
  device: str,
  cell_dir: Path,
  fmt: str,
) -> bool:
  """Fit one arm on a finished cell's stored PITs and add its log scores.

  The arm sees what the cell's chain-rule mixture saw: the margins' PITs
  stored in ``predictions.npz``, through :func:`copula_data`, and the
  station's covariates; no margin is fitted again and nothing is drawn.
  Its log score at each test issue adds the stored margin log densities, as
  every other arm's does. Its log density at every row goes into
  ``logs.npz``, its fit into ``timing`` and its log scores into
  ``log_scores``, written last: a cell holds the arm once that table holds
  its rows, and an interrupted attempt is started again, replacing what it
  wrote.

  Parameters
  ----------
  cell : Cell
      The cell.
  cfg : ApplicationConfig
      The settings the cell was computed under.
  arm : str
      One of :data:`ADDABLE`.
  device : str
      The device of every forecaster.
  cell_dir : pathlib.Path
      The cell's folder, holding its ``DONE`` marker.
  fmt : str
      The format of the cell's tables, ``"parquet"`` or ``"csv"``.

  Returns
  -------
  bool
      Whether the arm was added; ``False`` when the cell held it already.

  Raises
  ------
  ValueError
      If ``arm`` is not addable, the cell stored no PITs, its stored issues
      are not the station's, or the arm has no finite copula density at a
      test issue.
  """
  if arm not in ADDABLE:
    raise ValueError(f"arm must be one of {ADDABLE}; got {arm!r}")
  scores = read_table(cell_dir / "log_scores", fmt)
  if not scores.empty and (scores["arm"] == arm).any():
    return False
  predictions = cell_dir / "predictions.npz"
  if not predictions.is_file():
    raise ValueError(
      f"cell {cell.key} must hold predictions.npz, the margins' PITs, for "
      f"the {arm} arm to be added; got none in {cell_dir}. Compute the cell "
      "again, or leave its station out with --stations."
    )
  with np.load(predictions) as stored:
    issue, test = stored["issue"], stored["test"]
    pits, logpdf = stored["pits"], stored["logpdf"]
  series = load_series(cfg, cell)
  if not (
    np.array_equal(issue, series.issue) and np.array_equal(test, series.test)
  ):
    raise ValueError(
      f"cell {cell.key} must have stored the issues and test rows of its "
      f"station under these settings; got {len(issue)} issues against "
      f"{len(series.issue)}. Add the arm with the configuration the run was "
      "computed under."
    )
  timer = StepTimer(
    torch.device(device),
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "backend": cfg.backend,
    },
  )
  log = fit_recal(series, copula_data(pits), device, timer)
  _log_steps(cell, timer, 0)
  tests = np.flatnonzero(test)
  if not np.isfinite(log[tests]).all():
    raise ValueError(
      f"The {arm} copula must have a finite density at every test issue; "
      "check the warm-up with the preflight stage"
    )
  with np.load(cell_dir / "logs.npz") as stored:
    logs = {k: stored[k] for k in stored.files}
  _save_npz(cell_dir / "logs.npz", {**logs, arm: log})
  timing = read_table(cell_dir / "timing", fmt)
  if not timing.empty:
    timing = timing[timing["decomposition"] != arm]
  frame = pd.DataFrame(timer.rows)
  write_table(
    pd.concat([timing, frame], ignore_index=True), cell_dir / "timing", fmt
  )
  rows = pd.DataFrame(
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "issue": issue[tests],
      "arm": arm,
      "joint_nll": joint_nll(log[tests], logpdf[tests]),
    }
  )
  if not scores.empty:
    # A CSV table reads its issues back as text; as dates again, the arm's
    # rows and the cell's share one column type and are written alike.
    scores = scores.assign(issue=pd.to_datetime(scores["issue"]))
  write_table(
    pd.concat([scores, rows], ignore_index=True), cell_dir / "log_scores", fmt
  )
  release_gpu()
  return True


def add_arms(
  cfg: ApplicationConfig,
  run: RunConfig,
  arms: tuple[str, ...] = ADDABLE,
  *,
  stations: tuple[int, ...] | None = None,
) -> int:
  """Add arms to every finished cell that lacks them, from its stored PITs.

  A cell is finished once its ``DONE`` marker is written; an unfinished one
  is left to the run. Every finished cell that lacks an arm must hold
  ``predictions.npz``, which is checked before anything is fitted, so a
  run computed before the PITs were stored is refused whole. A cell that
  holds an arm is left alone, so a call that stopped is resumed by calling
  it again. The run's signature is checked, never written: adding an arm
  changes no setting a cell was computed under. ``run.shard`` splits the
  cells as :func:`run_application` splits them.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the run was computed under.
  run : RunConfig
      The run folder, format, device and shard.
  arms : tuple of str, default=ADDABLE
      The arms to add, from :data:`ADDABLE`.
  stations : tuple of int, optional
      The stations; as in :func:`application_cells`.

  Returns
  -------
  int
      The number of arms added, over cells.

  Raises
  ------
  ValueError
      If an arm is not addable, the run folder holds no manifest or one of
      another signature, or a finished cell lacking an arm holds no
      ``predictions.npz``.
  """
  unknown = [a for a in arms if a not in ADDABLE]
  if unknown:
    raise ValueError(f"arms must be among {ADDABLE}; got {unknown}")
  if not (run.out / "manifest.json").is_file():
    raise ValueError(
      f"add_arms must find the run's manifest.json in {run.out}; got none. "
      "Point --out at a run folder."
    )
  guard_manifest(run.out, signature(cfg), study="application", resume=True)
  device = run.device or cfg.device
  cells = application_cells(cfg, stations)
  if run.shard is not None:
    index, count = run.shard
    cells = [c for position, c in enumerate(cells) if position % count == index]
  jobs: list[tuple[Cell, Path, list[str]]] = []
  for cell in cells:
    cell_dir = run.out / "cells" / cell.key
    if not (cell_dir / "DONE").exists():
      continue
    scores = read_table(cell_dir / "log_scores", run.fmt)
    held = set() if scores.empty else set(scores["arm"])
    todo = [a for a in arms if a not in held]
    if todo:
      jobs.append((cell, cell_dir, todo))
  unstored = [c.key for c, d, _ in jobs if not (d / "predictions.npz").exists()]
  if unstored:
    raise ValueError(
      f"add_arms must find predictions.npz in every cell it adds an arm to; "
      f"got {len(unstored)} cells without it, such as {unstored[0]}. "
      "Compute them again, or leave their stations out with --stations."
    )
  added = 0
  for cell, cell_dir, todo in jobs:
    for arm in todo:
      added += add_arm(
        cell, cfg, arm, device=device, cell_dir=cell_dir, fmt=run.fmt
      )
      logger.info("arm %s added to cell %s", arm, cell.key)
  return added


def check_signature(cfg: ApplicationConfig, run_dir: Path) -> str:
  """Check that a run was computed under ``cfg``, reading only its manifest.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings, backend included.
  run_dir : pathlib.Path
      The run folder.

  Returns
  -------
  str
      The signature, :func:`signature`'s, which the manifest holds.

  Raises
  ------
  ValueError
      If ``run_dir`` holds no manifest or one of another signature.
  """
  path = run_dir / "manifest.json"
  if not path.is_file():
    raise ValueError(
      f"the run's manifest.json must be in {run_dir}; got none. Point --run "
      "at a run folder."
    )
  expected = signature(cfg)
  if json.loads(path.read_text()).get("signature") != expected:
    raise ValueError(
      f"the run in {run_dir} must have been computed under these settings "
      "to be collected; its manifest holds another signature. Pass the "
      "configuration and --backend the run used."
    )
  return expected


def readiness(
  cfg: ApplicationConfig,
  run_dir: Path,
  *,
  stations: tuple[int, ...] | None = None,
  fmt: str = "parquet",
) -> pd.DataFrame:
  """How many selected cells are finished, and hold every added arm, per L.

  A cell is finished when it holds its ``DONE`` marker, and holds an added
  arm (:data:`ADDABLE`) when its ``log_scores`` table, which
  :func:`add_arm` writes last, has the arm's rows; only that table's
  ``arm`` column is read. No score is read or computed.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings; their stations and context lengths select the cells.
  run_dir : pathlib.Path
      The run folder.
  stations : tuple of int, optional
      The stations; as in :func:`application_cells`.
  fmt : str, default="parquet"
      The format of the cells' tables.

  Returns
  -------
  pandas.DataFrame
      Per context length: ``selected``, ``finished``, and ``ready``, the
      finished cells holding every added arm.
  """
  rows: dict[int, dict[str, int]] = {}
  for cell in application_cells(cfg, stations):
    row = rows.setdefault(
      cell.context_length, {"selected": 0, "finished": 0, "ready": 0}
    )
    row["selected"] += 1
    cell_dir = run_dir / "cells" / cell.key
    if not (cell_dir / "DONE").exists():
      continue
    row["finished"] += 1
    base = cell_dir / "log_scores"
    if fmt == "csv":
      path = base.with_suffix(".csv")
      arms = pd.read_csv(path, usecols=["arm"]) if path.is_file() else None
    else:
      path = base.with_suffix(".parquet")
      arms = pd.read_parquet(path, columns=["arm"]) if path.is_file() else None
    if arms is not None and set(ADDABLE) <= set(arms["arm"]):
      row["ready"] += 1
  frame = pd.DataFrame.from_dict(rows, orient="index")
  return frame.rename_axis("context_length").reset_index()


def collect_cells(
  cfg: ApplicationConfig,
  run_dir: Path,
  *,
  stations: tuple[int, ...] | None = None,
  fmt: str = "parquet",
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
  """Read the finished cells of a selection, writing nothing in ``run_dir``.

  The selection is every cell of ``stations`` at the configured context
  lengths, as :func:`application_cells` lists them; its finished cells, those
  with a ``DONE`` marker, are read and the others left out and listed. The
  recalibrated independence copula, an arm added later
  (:func:`add_arms`), enters where every finished cell read holds it; where
  only some do, its rows are left out of every cell, with a warning, so that
  every arm read covers the same cases.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the run was computed under; its signature must match the
      run's ``manifest.json``.
  run_dir : pathlib.Path
      The run folder.
  stations : tuple of int, optional
      The stations; as in :func:`application_cells`.
  fmt : str, default="parquet"
      The format of the cells' tables, ``"parquet"`` or ``"csv"``.

  Returns
  -------
  tables : dict of str to pandas.DataFrame
      The finished cells' rows, one table per entry of :data:`TABLES`.
  selection : dict
      What was read: the run folder and signature, the cells read and those
      left out unfinished, the arms of ``log_scores``, and ``recal``, one of
      ``"included"``, ``"absent"`` or ``"left out"``, with the number of
      cells read that hold it.

  Raises
  ------
  ValueError
      If ``run_dir`` holds no manifest or one of another signature, or no
      cell of the selection is finished.
  """
  expected = check_signature(cfg, run_dir)
  cells = application_cells(cfg, stations)
  done = [c for c in cells if (run_dir / "cells" / c.key / "DONE").exists()]
  missing = [c.key for c in cells if c not in done]
  if not done:
    raise ValueError(
      f"collect_cells must find a finished cell among the {len(cells)} "
      f"selected in {run_dir}; got none"
    )
  parts: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
  holding = 0
  for cell in done:
    frames = {
      name: read_table(run_dir / "cells" / cell.key / name, fmt)
      for name in TABLES
    }
    scores = frames["log_scores"]
    holding += bool(not scores.empty and (scores["arm"] == RECAL).any())
    for name, frame in frames.items():
      if not frame.empty:
        parts[name].append(frame)
  tables: dict[str, pd.DataFrame] = {}
  for name, frames in parts.items():
    frame = (
      pd.concat(frames, ignore_index=True).infer_objects()
      if frames
      else pd.DataFrame()
    )
    tables[name] = (
      sorted_frame(frame, _ORDER[name]) if name in _ORDER else frame
    )
  if holding == len(done):
    recal = "included"
  elif holding == 0:
    recal = "absent"
  else:
    recal = "left out"
    logs = tables["log_scores"]
    tables["log_scores"] = logs[logs["arm"] != RECAL].reset_index(drop=True)
    logger.warning(
      "the %s arm is left out: %d of the %d cells read hold it",
      RECAL,
      holding,
      len(done),
    )
  arms = [str(a) for a in tables["log_scores"]["arm"].unique()]
  logger.info(
    "collected %d of %d selected cells from %s (%d unfinished left out); "
    "arms %s",
    len(done),
    len(cells),
    run_dir,
    len(missing),
    ", ".join(arms),
  )
  selection: dict[str, object] = {
    "run": str(run_dir),
    "signature": expected,
    "context_lengths": list(cfg.context_lengths),
    "cells_selected": len(cells),
    "cells_read": [c.key for c in done],
    "cells_unfinished": missing,
    "arms": arms,
    "recal": recal,
    "recal_cells": holding,
  }
  return tables, selection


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


def _possible_members(decomposition: str, k: int, d: int) -> int:
  """The most distinct members a mixture of ``decomposition`` can hold.

  ``min(k, d!)`` orders for the chain rule; for a vine, ``min(k, N_d)``,
  with ``N_d = d! / 2 * 2^((d - 2)(d - 3) / 2)`` regular vines on ``d``
  labeled variables, the bound the structure draw stops at
  (:func:`~npcc.experiments.study.runner._draw_structures`).
  """
  if decomposition == "chain":
    return min(k, math.factorial(d))
  return min(k, math.factorial(d) // 2 << ((d - 2) * (d - 3) // 2))


def summarize_members(members: pd.DataFrame, k: int, d: int) -> pd.DataFrame:
  """How many members each station's mixtures hold, per ``L``.

  A vine mixture holds distinct structures only
  (:func:`~npcc.experiments.application.forecast.fit_mixtures`), so a
  station may have fewer vine members than ``k``; the chain mixture's
  members are its distinct orders. Each count is the
  number of distinct ``member`` values of a cell's ``members`` table, and
  is compared with the most a station can hold: ``min(k, d!)`` orders for
  the chain, ``min(k, N_d)`` structures for a vine, ``N_d`` the number of
  regular vines on ``d`` variables (3 at ``d = 3``, below A1's ``k = 5``).

  Parameters
  ----------
  members : pandas.DataFrame
      The ``members`` table: one row per station, context length, test
      issue, decomposition and member.
  k : int
      The mixture size the cells were fitted with.
  d : int
      The number of variables of the copula.

  Returns
  -------
  pandas.DataFrame
      Per ``L``, one row with ``part = "station"`` per station:
      ``<decomposition>_members`` for each decomposition, ``vine`` and
      ``chain`` (with ``npcc-application collect --onedir``, ``vine`` is
      the one-direction members, of the same structures as
      ``vine-averaged``, and blank where the pass did not reach the
      cell). Then one row with ``part = "overall"``: ``stations``, and
      per decomposition the least and most members of a station
      (``*_members_min``, ``*_members_max``), the most a station can hold
      (``*_members_possible``) and the stations holding fewer
      (``*_members_below_possible``). Every row has ``k`` and
      ``added_after_l365`` true: the table was added after the results at
      ``L = 365`` were read, from the cells as they are, with no refit.
  """
  if members.empty:
    return pd.DataFrame()
  counts = (
    members.groupby(["context_length", "station", "decomposition"])["member"]
    .nunique()
    .unstack("decomposition")
  )
  decompositions = [str(c) for c in counts.columns]
  counts.columns = [f"{c}_members" for c in decompositions]
  stations = counts.reset_index().assign(part="station")
  overall: list[dict[str, object]] = []
  for length, group in stations.groupby("context_length"):
    summary: dict[str, object] = {
      "part": "overall",
      "context_length": length,
      "stations": len(group),
    }
    for name in decompositions:
      column = group[f"{name}_members"].dropna()
      if column.empty:
        continue
      summary[f"{name}_members_min"] = int(column.min())
      summary[f"{name}_members_max"] = int(column.max())
      possible = _possible_members(name, k, d)
      summary[f"{name}_members_possible"] = possible
      summary[f"{name}_members_below_possible"] = int((column < possible).sum())
    overall.append(summary)
  out = pd.concat([stations, pd.DataFrame(overall)], ignore_index=True)
  out = out[["part", *[c for c in out.columns if c != "part"]]]
  out.insert(0, "k", k)
  out.insert(0, "added_after_l365", True)
  return cast("pd.DataFrame", out)


#: The relative humidity of a saturated observation, in percent.
_SATURATED = 100.0
#: The chain factors' level: they regress on the margins' PITs.
_CHAIN_LEVEL = 2


def _published_humidity(data: StationData, series: DailySeries) -> np.ndarray:
  """Each row's relative humidity as the data publishes it, NaN at gaps.

  The series moves a saturated humidity off 100 %
  (:func:`~npcc.experiments.application.series.cap_humidity`); this reads
  the value before that, matched to the series' rows by valid time.
  """
  times = np.concatenate([data.time_train, data.time_test])
  values = np.vstack([data.y_train, data.y_test])[
    :, data.column(RELATIVE_HUMIDITY)
  ]
  at = np.searchsorted(times, series.valid).clip(max=len(times) - 1)
  found = times[at] == series.valid
  return np.where(found, values[at], np.nan)


def humidity_on_test_days(
  cfg: ApplicationConfig, cells: Sequence[Cell]
) -> pd.DataFrame:
  """Each test day's relative humidity as the data publishes it.

  The value is read as :func:`case_counts` reads it, before the series
  moves a saturated humidity to
  :data:`~npcc.experiments.application.series.HUMIDITY_CAP`, and a day is
  saturated where it equals 100 exactly; the cells do not store
  observations.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under.
  cells : sequence of Cell
      The cells to read; no other station is read.

  Returns
  -------
  pandas.DataFrame
      One row per cell and test day of ``series.test``: ``station``,
      ``context_length``, ``issue`` (``datetime64[ns]``), the published
      ``relative_humidity`` and ``saturated``.
  """
  frames: list[pd.DataFrame] = []
  for cell in cells:
    data = load_station(cfg.data_dir, cell.station, cfg.selection, sha256=None)
    series = daily_series(data, cfg, cell.context_length)
    humidity = _published_humidity(data, series)
    tests = np.flatnonzero(series.test)
    frames.append(
      pd.DataFrame(
        {
          "station": cell.station,
          "context_length": cell.context_length,
          "issue": pd.to_datetime(series.issue[tests]).astype("datetime64[ns]"),
          "relative_humidity": humidity[tests],
          "saturated": humidity[tests] == _SATURATED,
        }
      )
    )
  if not frames:
    return pd.DataFrame(
      columns=[
        "station",
        "context_length",
        "issue",
        "relative_humidity",
        "saturated",
      ]
    )
  return pd.concat(frames, ignore_index=True)


def case_counts(cfg: ApplicationConfig, cells: Sequence[Cell]) -> pd.DataFrame:
  """How many days each station trains, tests and is scored on, per ``L``.

  A training day is a row of ``series.training_rows()``: a day before the
  first test issue, reported by then, whose three measured variables (T,
  RH and p) and covariates are all present; a day missing any of them is
  not observed, the same rule as a test day's. A test day is a row of
  ``series.test``, and a scored day one of :func:`~npcc.experiments.
  application.forecast.scored_issues`, every ``draw_stride``-th test day.
  A saturated day is one whose relative humidity equals 100 exactly, read
  from the data as published, before the series moves it to
  :data:`~npcc.experiments.application.series.HUMIDITY_CAP`; the cells do
  not store observations.

  A day in the chain's warm-up is a test or scored day before row ``2 L``
  of the station's series, counted from its first day: a chain factor, a
  regression on the margins' PITs, reads only windows of PITs each taken
  from a full window of ``L`` rows from that row on. Such days are counted
  (``*_chain_warmup``), and scored like every other.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under.
  cells : sequence of Cell
      The cells to count; no other station is read.

  Returns
  -------
  pandas.DataFrame
      Per ``L``, one row with ``part = "station"`` per station:
      ``training_days`` (every training day, with a pseudo-observation or
      not; the constant stage's ``training_days_with_pseudo_obs`` leaves
      out the first, which have no forecast), ``test_days`` and
      ``scored_days``, each with its
      saturated days (``*_rh100``), the test and scored days with their
      days in the chain's warm-up. Then one row with ``part = "overall"``:
      the same columns summed over the stations, ``stations``, the least
      and most days per station (``*_days_min``, ``*_days_max``), the
      stations with a day in the chain's warm-up
      (``*_chain_warmup_stations``) and ``scored_dates``, the distinct dates
      scored at any station. Every row has ``added_after_l365`` true: the
      table was added after the results at ``L = 365`` were read.
  """
  rows: list[dict[str, object]] = []
  dates: dict[int, set[np.datetime64]] = {}
  for cell in cells:
    data = load_station(cfg.data_dir, cell.station, cfg.selection, sha256=None)
    series = daily_series(data, cfg, cell.context_length)
    saturated = _published_humidity(data, series) == _SATURATED
    warmup = np.arange(len(series.issue)) < _CHAIN_LEVEL * cell.context_length
    parts = {
      "training": np.flatnonzero(series.training_rows()),
      "test": np.flatnonzero(series.test),
      "scored": scored_issues(series),
    }
    row: dict[str, object] = {
      "part": "station",
      "context_length": cell.context_length,
      "station": cell.station,
    }
    for name, at in parts.items():
      row[f"{name}_days"] = len(at)
      row[f"{name}_rh100"] = int(saturated[at].sum())
      if name != "training":
        row[f"{name}_chain_warmup"] = int(warmup[at].sum())
    rows.append(row)
    days = series.issue[parts["scored"]].astype("datetime64[D]")
    dates.setdefault(cell.context_length, set()).update(days.tolist())
  if not rows:
    return pd.DataFrame()
  stations = pd.DataFrame(rows)
  overall: list[dict[str, object]] = []
  for length, group in stations.groupby("context_length"):
    summary: dict[str, object] = {
      "part": "overall",
      "context_length": length,
      "stations": len(group),
      "scored_dates": len(dates[cast("int", length)]),
    }
    for name in ("training", "test", "scored"):
      summary[f"{name}_days"] = int(group[f"{name}_days"].sum())
      summary[f"{name}_rh100"] = int(group[f"{name}_rh100"].sum())
      summary[f"{name}_days_min"] = int(group[f"{name}_days"].min())
      summary[f"{name}_days_max"] = int(group[f"{name}_days"].max())
      if name != "training":
        warm = group[f"{name}_chain_warmup"]
        summary[f"{name}_chain_warmup"] = int(warm.sum())
        summary[f"{name}_chain_warmup_stations"] = int((warm > 0).sum())
    overall.append(summary)
  out = pd.concat([stations, pd.DataFrame(overall)], ignore_index=True)
  out.insert(0, "added_after_l365", True)
  return out
