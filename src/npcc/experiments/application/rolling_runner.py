"""Station-level storage and execution for chronological weather forecasts."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from npcc.experiments.application.data import (
  data_sha256,
  file_sha256,
  load_station,
  station_ids,
  verify_data,
)
from npcc.experiments.application.rolling import fit_copulas, fit_margins
from npcc.experiments.application.rolling_data import daily_series
from npcc.experiments.application.rolling_scores import (
  DERIVED,
  MODELED,
  summarize,
)
from npcc.experiments.application.runner import check_free_space
from npcc.experiments.application.store import _unit, station_dir

if TYPE_CHECKING:
  from npcc.experiments.application.rolling_data import RollingConfig
  from npcc.experiments.application.runner import RunOptions


def _check(path: Path, signature: str) -> None:
  meta = path / "metadata.json"
  if not meta.is_file():
    raise ValueError(f"Missing completed rolling stage at {path}")
  info = json.loads(meta.read_text())
  if info["signature"] != signature:
    raise ValueError(f"Configuration and inputs must match {path}")
  for name, digest in info["files"].items():
    if file_sha256(path / name) != digest:
      raise ValueError(f"Stored file must match its digest at {path / name}")


def checkpoint_digest(path: Path) -> dict[str, str] | str:
  """Fingerprint both files in a TimesFM directory or one checkpoint.

  Parameters
  ----------
  path : pathlib.Path
      Local model weights: a checkpoint file, or a directory of them.

  Returns
  -------
  dict or str
      Digests of every model input.
  """
  if path.is_dir():
    return {
      name: file_sha256(path / name)
      for name in ("config.json", "model.safetensors")
    }
  return file_sha256(path)


def run_rolling(
  stage: str, cfg: RollingConfig, options: RunOptions
) -> list[str]:
  """Run the same chronological design at every requested station.

  Parameters
  ----------
  stage : str
      Application stage after fetching the files.
  cfg : RollingConfig
      Single-lead settings.
  options : RunOptions
      Station selection and execution settings.

  Returns
  -------
  list of str
      Summary of processed stations.
  """
  if options.models not in (None, (cfg.backend,)) or options.arms is not None:
    raise ValueError(
      f"A2 runs {cfg.backend} margins with {cfg.dependence} copulas, every arm together"
    )
  ids = options.stations or cfg.stations or station_ids(cfg.data_dir)
  if (
    len(set(ids)) != len(ids)
    or cfg.stations is not None
    and not set(ids) <= set(cfg.stations)
  ):
    raise ValueError(f"Stations must be unique and configured; got {ids}")
  if options.shard is not None:
    i, n = options.shard
    ids = tuple(sorted(ids)[i::n])
  hashes = (
    verify_data(cfg.data_dir) if cfg.verify else data_sha256(cfg.data_dir)
  )
  checkpoint = {
    "margins": checkpoint_digest(cfg.model_path),
    "copulas": checkpoint_digest(cfg.dependence_path),
  }
  effective = replace(cfg, device=options.device or cfg.device)
  lines = []
  scores = []
  margins = []
  for station in ids:
    signature = json.dumps(
      {
        "schema": "a2-v2",
        "station": station,
        "settings": asdict(cfg),
        "inputs": hashes,
        "checkpoint": checkpoint,
      },
      default=str,
      sort_keys=True,
    )
    if stage == "preflight":
      data = load_station(cfg.data_dir, station, cfg.selection, sha256=None)
      series = daily_series(
        data, effective, MODELED + DERIVED, modeled=len(MODELED)
      )
      series.check_warmup()
      lines.append(
        f"station {station} days {len(series.issue)} test {int(series.test.sum())} lead {cfg.selection.lead_hours} h"
      )
      continue
    if options.out is None:
      raise ValueError(f"{stage} requires --out")
    root = station_dir(options.out, station) / "a2"
    if stage != "margins":
      _check(root / "margins", signature)
    if stage == "evaluate":
      _check(root / "copulas", signature)
      scores.append(pd.read_parquet(root / "copulas" / "scores.parquet"))
      margins.append(pd.read_parquet(root / "margins" / "margins.parquet"))
      continue
    path = root / stage
    if path.exists():
      if not options.resume:
        raise FileExistsError(f"{path} exists; use --resume")
      _check(path, signature)
      lines.append(f"station {station} reused {stage}")
      continue
    data = load_station(cfg.data_dir, station, cfg.selection, sha256=None)
    series = daily_series(
      data, effective, MODELED + DERIVED, modeled=len(MODELED)
    )
    series.check_warmup()
    with _unit(path) as tmp:
      if stage == "margins":
        fit_margins(series, tmp)
      elif stage == "copulas":
        check_free_space(tmp, options.min_free_gb, str(station))
        fit_copulas(series, root / "margins", tmp)
      else:
        raise ValueError(f"Invalid rolling stage {stage}")
      files = {f.name: file_sha256(f) for f in tmp.iterdir()}
      (tmp / "metadata.json").write_text(
        json.dumps(
          {"signature": signature, "files": files, "device": effective.device}
        )
      )
    lines.append(f"station {station} finished {stage}")
  if stage == "evaluate":
    assert options.out is not None
    summarize(
      pd.concat(scores, ignore_index=True),
      pd.concat(margins, ignore_index=True),
      options.out / "tables",
    )
    lines.append(f"Summarized {len(scores)} stations")
  return lines
