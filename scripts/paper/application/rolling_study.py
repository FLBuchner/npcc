"""Profile one station of Model A2, and score its copulas at several draw counts.

``rolling_study.py ROOT MARGIN`` fits the margins named by ``ROOT/MARGIN.toml``
once, timed, into ``ROOT/MARGIN/margins``. ``rolling_study.py ROOT MARGIN
COPULA --draws 100 500`` then fits every copula arm once, with the backend and
checkpoint of ``ROOT/COPULA.toml``, on those margins, and draws and scores the
test period at each count into ``ROOT/MARGIN/COPULA/<count>``. Each folder
holds a ``stats.json`` with the seconds of every step and, on a GPU, the peak
memory.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from npcc.experiments.application import rolling
from npcc.experiments.application.data import (
  file_sha256,
  load_station,
  verify_data,
)
from npcc.experiments.application.rolling_data import (
  daily_series,
  load_rolling_config,
)
from npcc.experiments.application.rolling_runner import checkpoint_digest
from npcc.experiments.application.rolling_scores import (
  DERIVED,
  MODELED,
  summarize,
)
from npcc.experiments.application.store import _unit


def _peak(device: str) -> float:
  if torch.device(device).type != "cuda":
    return 0.0
  return torch.cuda.max_memory_allocated(device) / 2**20


@torch.inference_mode()
def run(root: Path, margin: str, copula: str | None, counts: list[int]) -> None:
  """Fit the margins, or the copulas at each draw count, of one station.

  Parameters
  ----------
  root : pathlib.Path
      Folder holding one single-station configuration per backend.
  margin : str
      The configuration of the margins, ``root / f"{margin}.toml"``.
  copula : str or None
      The configuration whose backend and checkpoint the copulas use; None to
      fit the margins.
  counts : list of int
      Increasing draw counts.
  """
  config = root / f"{margin}.toml"
  cfg = load_rolling_config(config)
  if cfg is None or not cfg.stations or len(cfg.stations) != 1:
    raise ValueError("Supply a single-station rolling configuration per margin")
  (station,) = cfg.stations
  fingerprint = {
    "config": file_sha256(config),
    "data": verify_data(cfg.data_dir) if cfg.verify else None,
    "checkpoint": checkpoint_digest(cfg.model_path),
  }
  folder = root / margin / "margins"
  data = load_station(cfg.data_dir, station, cfg.selection, sha256=None)
  if copula is not None:
    other = load_rolling_config(root / f"{copula}.toml")
    if other is None:
      raise ValueError("Supply a named copula configuration")
    cfg = replace(
      cfg,
      copula_backend=other.backend,
      copula_model_path=other.model_path,
      batch_size=other.batch_size,
      device=other.device,
    )
  series = daily_series(data, cfg, MODELED + DERIVED, modeled=len(MODELED))
  series.check_warmup()
  if copula is None:
    if folder.exists():
      return
    with _unit(folder) as tmp:
      start = time.perf_counter()
      rolling.fit_margins(series, tmp)
      stats = {
        **fingerprint,
        "seconds": time.perf_counter() - start,
        "peak_MiB": _peak(cfg.device),
        "days": len(series.issue),
        "test": int(series.test.sum()),
        "files": {p.name: file_sha256(p) for p in tmp.iterdir()},
      }
      (tmp / "stats.json").write_text(json.dumps(stats))
    return
  stats = json.loads((folder / "stats.json").read_text())
  if any(stats[k] != v for k, v in fingerprint.items()) or any(
    file_sha256(folder / k) != v for k, v in stats["files"].items()
  ):
    raise ValueError("Rolling margin inputs or files have changed")
  if not counts or sorted(set(counts)) != counts or min(counts) < 3:
    raise ValueError("Draw counts must increase strictly from at least three")
  with np.load(folder / "predictions.npz") as stored:
    pits, logpdf, q = stored["pits"], stored["logpdf"], stored["quantiles"]
  timing: dict[str, float] = {}
  u = rolling.copula_data(pits)
  mixtures = rolling.fit_mixtures(series, u, timing)
  logs = {}
  for name, mixture in mixtures.items():
    logs[name] = mixture.fitted_logpdf().cpu().numpy()
    logs[name.removesuffix("-mixture")] = (
      mixture.members[0].fitted_logpdf().cpu().numpy()
    )
  for count in counts:
    dest = root / margin / copula / str(count)
    if dest.exists():
      continue
    panel = replace(series, cfg=replace(series.cfg, n_draws=count))
    with _unit(dest) as tmp:
      step = dict(timing)
      sims = rolling.simulate(panel, u, mixtures, step)
      start = time.perf_counter()
      rolling.score_forecasts(panel, tmp, u, logpdf, q, logs, sims)
      step["scoring_s"] = time.perf_counter() - start
      step["peak_MiB"] = _peak(cfg.device)
      summarize(
        pd.read_parquet(tmp / "scores.parquet"),
        pd.read_parquet(folder / "margins.parquet"),
        tmp / "tables",
      )
      (tmp / "stats.json").write_text(json.dumps(step))
    print(margin, copula, count, step, flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("margin")
  parser.add_argument("copula", nargs="?")
  parser.add_argument("--draws", type=int, nargs="+", default=[100])
  args = parser.parse_args()
  run(args.root, args.margin, args.copula, args.draws)
