"""Profile one station and compare copulas on identical rolling marginal PITs."""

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
  station_ids,
  verify_data,
)
from npcc.experiments.application.rolling_data import (
  daily_cases,
  load_rolling_config,
)
from npcc.experiments.application.rolling_runner import checkpoint_digest
from npcc.experiments.application.rolling_scores import (
  DERIVED,
  MODELED,
  summarize,
)
from npcc.experiments.application.store import _unit


def size(folder: Path) -> int:
  return sum(p.stat().st_size for p in folder.iterdir() if p.is_file())


@torch.inference_mode()
def run(
  root: Path, margin: str, dependence: str | None, counts: list[int]
) -> None:
  config = root / f"{margin}.toml"
  cfg = load_rolling_config(config)
  if (
    cfg is None
    or cfg.backend != margin
    or not cfg.stations
    or len(cfg.stations) != 1
  ):
    raise ValueError("Supply a single-station rolling configuration per margin")
  (station,) = cfg.stations
  inputs = verify_data(cfg.data_dir)
  station_data = load_station(cfg.data_dir, station, cfg.selection, sha256=None)
  cases = daily_cases(station_data, cfg, MODELED + DERIVED)
  cases.check_warmup()
  tests = np.flatnonzero(cases.test)
  folder = root / margin / "margins"
  if dependence is not None:
    other = load_rolling_config(root / f"{dependence}.toml")
    if other is None or other.backend != dependence or other.model_path is None:
      raise ValueError("Supply a named copula configuration with local weights")
    cfg = replace(
      cfg,
      copula_backend=dependence,
      copula_model_path=other.model_path,
      batch_size=other.batch_size,
      device=other.device,
    )
    cases = replace(cases, cfg=cfg)
  gpu = torch.device(cfg.device).type == "cuda"
  if gpu:
    torch.cuda.reset_peak_memory_stats(cfg.device)

  def now() -> float:
    if gpu:
      torch.cuda.synchronize(cfg.device)
    return time.perf_counter()

  def peak() -> float:
    return torch.cuda.max_memory_allocated(cfg.device) / 2**20 if gpu else 0.0

  fingerprint = {
    "config": file_sha256(config),
    "data": inputs,
    "checkpoint": checkpoint_digest(cfg.model_path),
  }
  if dependence is None and not folder.exists():
    with _unit(folder) as tmp:
      t = now()
      rolling.fit_margins(cases, tmp)
      stats = dict(
        **fingerprint,
        seconds=now() - t,
        peak_MiB=peak(),
        training=int((~cases.test).sum()),
        test=len(tests),
        stations=len(station_ids(cfg.data_dir)),
        bytes=size(tmp),
        gpu=torch.cuda.get_device_name(cfg.device) if gpu else "cpu",
      )
      stats["files"] = {p.name: file_sha256(p) for p in tmp.iterdir()}
      (tmp / "stats.json").write_text(json.dumps(stats))
  stats = json.loads((folder / "stats.json").read_text())
  if any(stats[k] != v for k, v in fingerprint.items()) or any(
    file_sha256(folder / k) != v for k, v in stats["files"].items()
  ):
    raise ValueError("Rolling margin inputs or files have changed")
  if dependence is None:
    print(margin, stats, flush=True)
    return
  if not counts or sorted(set(counts)) != counts or min(counts) < 3:
    raise ValueError("Draw counts must increase strictly from at least three")
  with np.load(folder / "predictions.npz") as data:
    if not np.array_equal(data["issue"], cases.issue):
      raise ValueError("The station issues must match the margin stage")
    pits, logpdf, q = data["pits"], data["logpdf"], data["quantiles"]
  out = root / margin / dependence
  out.mkdir(parents=True, exist_ok=True)
  key = json.dumps(
    {
      "margins": stats["files"],
      "config": fingerprint["config"],
      "model": checkpoint_digest(cfg.dependence_path),
      "batch": cfg.batch_size,
      "device": cfg.device,
      "counts": counts,
    },
    sort_keys=True,
  )
  manifest = out / "run.json"
  if manifest.exists() and manifest.read_text() != key:
    raise ValueError(f"Different study already stored at {out}")
  manifest.write_text(key)
  timing = {}
  start = now()

  def boundary() -> None:
    timing["first_s"] = now() - start
    print(margin, dependence, timing, flush=True)

  first, second, ranks, logs = rolling._replay(cases, pits, boundary)
  timing["second_s"] = now() - start - timing["first_s"]
  print(margin, dependence, timing, flush=True)
  np.save(out / "ranks.npy", ranks)
  draws = np.empty((len(tests), 3, counts[-1], 3))
  previous = 0
  timing["simulation_s"] = 0.0
  for count in counts:
    panel = replace(cases, cfg=replace(cfg, n_draws=count))
    for j, i in enumerate(tests):
      # A fixed issue seed makes the first m uniforms identical at every
      # larger budget. Regenerate the mixture permutation at each budget.
      path = out / "blocks" / f"{count}-{i}.npz"
      if not path.exists():
        path.parent.mkdir(exist_ok=True)
        base, _ = rolling._uniforms(panel, i)
        t = now()
        sim = rolling._simulate_dates(
          first, second, tests[j : j + 1], base[None, previous:]
        )[0]
        seconds = now() - t
        tmpfile = path.with_suffix(".tmp.npz")
        np.savez(tmpfile, sim=sim, seconds=seconds, peak=peak())
        tmpfile.replace(path)
      with np.load(path) as block:
        draws[j, :, previous:count] = block["sim"]
        timing["simulation_s"] += float(block["seconds"])
        timing["peak_MiB"] = max(
          timing.get("peak_MiB", 0), float(block["peak"]), peak()
        )
      print(
        margin,
        dependence,
        count,
        j + 1,
        len(tests),
        round(timing["simulation_s"], 2),
        flush=True,
      )
    dest = out / str(count)
    if not dest.exists():
      with _unit(dest) as tmp:
        t = now()
        rolling._score_forecasts(
          panel,
          tmp,
          pits,
          logpdf,
          q,
          logs,
          first,
          second,
          simulations=draws[:, :, :count],
        )
        timing["scoring_s"] = now() - t
        timing["bytes"] = size(tmp) + (out / "ranks.npy").stat().st_size
        summarize(
          pd.read_parquet(tmp / "scores.parquet"),
          pd.read_parquet(folder / "margins.parquet"),
          tmp / "tables",
        )
        (tmp / "stats.json").write_text(json.dumps(timing))
    previous = count


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("margin")
  parser.add_argument("copula", nargs="?")
  parser.add_argument("--draws", type=int, nargs="+", default=[100])
  args = parser.parse_args()
  torch.set_num_threads(2)
  run(args.root, args.margin, args.copula, args.draws)
