"""TimesFM pair features and transforms on a fixed set of marginal forecasts."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy
from scipy.stats import kendalltau, kstest

from npcc import FitControlsRosenblattBicop, RosenblattBicop
from npcc.experiments.application._rolling_batches import Tree, chunks
from npcc.experiments.application.data import (
  file_sha256,
  load_station,
  verify_data,
)
from npcc.experiments.application.rolling import _GRID, _kwargs
from npcc.experiments.application.rolling_data import (
  daily_cases,
  load_rolling_config,
)
from npcc.experiments.application.rolling_runner import checkpoint_digest
from npcc.experiments.application.rolling_scores import DERIVED, MODELED
from npcc.experiments.application.scores import date_block_interval
from npcc.experiments.vine_runner import mixture_log_density

if TYPE_CHECKING:
  from npcc.core._transform import Transform
  from npcc.experiments.application.rolling_data import DailyCases

SCOPES = {"minimal": 0, "intermediate": 3, "full": 6}


def diagnostics(cases: DailyCases, pits: np.ndarray, out: Path) -> None:
  names = ["temperature", "humidity", "pressure"]
  calibration, dependence = [], []
  cutoff = cases.issue[cases.test][0] - np.timedelta64(
    cases.cfg.reporting_lag_hours, "h"
  )
  history = (cases.valid <= cutoff) & np.isfinite(pits).all(1)
  for period, mask in (("verified_history", history), ("test", cases.test)):
    u = pits[mask]
    adjacent = np.diff(cases.issue[mask]) == np.timedelta64(1, "D")
    for j, name in enumerate(names):
      p = u[:, j]
      calibration.append(
        [
          period,
          name,
          len(p),
          p.mean(),
          p.std(),
          ((p >= 0.1) & (p <= 0.9)).mean(),
          (p < 0.1).mean(),
          (p > 0.9).mean(),
          kstest(p, "uniform").statistic,
          kendalltau(p[:-1][adjacent], p[1:][adjacent]).statistic,
        ]
      )
    for i, j in combinations(range(3), 2):
      dependence.append(
        [
          period,
          names[i],
          names[j],
          len(u),
          kendalltau(u[:, i], u[:, j]).statistic,
        ]
      )
  pd.DataFrame(
    calibration,
    columns=[
      "period",
      "variable",
      "n",
      "mean",
      "sd",
      "coverage80",
      "below10",
      "above90",
      "ks_distance",
      "lag1_tau",
    ],
  ).to_csv(out / "calibration.csv", index=False)
  pd.DataFrame(dependence, columns=["period", "a", "b", "n", "tau"]).to_csv(
    out / "dependence.csv", index=False
  )


def evaluate(
  cases: DailyCases,
  pits: np.ndarray,
  scope: str,
  transform: Transform,
  *,
  cache: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  cfg = cases.cfg
  if scope == "minimal":
    cases = replace(cases, x=cases.x[:, :0])
  pair = RosenblattBicop(
    FitControlsRosenblattBicop(
      backend="timesfm",
      backend_kwargs=_kwargs(cfg, SCOPES[scope]),
      device=cfg.device,
      batch_size=cfg.batch_size,
      feature_transform=transform,
      transform=transform,
      quantile_table_config=_GRID,
    )
  )
  tests = np.flatnonzero(cases.test)
  # Only ranks within the earliest test window or later can reach tree two.
  needed = cases.issue >= cases.issue[tests[0]] - np.timedelta64(
    cfg.context_length, "D"
  )
  eligible = needed & np.isfinite(pits).all(1) & cases.eligible(pits)
  if not eligible[tests].all():
    raise ValueError("Missing test PITs or warm-up observations")
  ranks = np.full((len(pits), 3, 2), np.nan)
  logs = np.full((len(pits), 3), np.nan)
  for upper in (False, True):
    if upper and not cases.eligible(ranks)[tests].all():
      raise ValueError("Insufficient verified ranks")
    tree = Tree(cases, pair, pits, ranks if upper else None)
    native = None
    if cache is not None:
      levels = tree.levels
      if levels is None:
        raise ValueError("TimesFM must supply native levels")
      cache["levels"] = to_numpy(levels)
      native = np.full((len(pits), 6, levels.numel()), np.nan)
    indices = tests if upper else np.flatnonzero(eligible)
    # A pause of one third of the compute time targets a 75% duty cycle.
    for days in chunks(indices, max(1, cfg.batch_size // 6)):
      t = time.monotonic()
      replay, density = tree.replay(days, native=native)
      if upper:
        logs[days] += to_numpy(density[days, :, 0].log())
      else:
        ranks[days] = replay[days]
        logs[days] = to_numpy(density[days].log().sum(2))
      if cfg.device.startswith("cuda"):
        time.sleep((time.monotonic() - t) / 3)
    if cache is not None and native is not None:
      prefix = "upper" if upper else "lower"
      cache[prefix + "_issue"] = cases.issue[indices]
      cache[prefix + "_quantiles"] = native[indices]
      if not upper:
        cache["lower_logs"] = logs[tests].copy()
      else:
        cache["upper_logs"] = logs[tests] - cache["lower_logs"]
  if not np.isfinite(logs[tests]).all():
    raise ValueError("Nonfinite copula log score")
  return logs[tests], ranks[tests]


def comparisons(daily: pd.DataFrame, station: int) -> pd.DataFrame:
  """Compare transforms within scope and every fitted model to independence."""
  rows = []
  for scope in SCOPES:
    logit, probit = f"{scope}_logit", f"{scope}_probit"
    for model, reference in (
      (probit, logit),
      (logit, "independence"),
      (probit, "independence"),
    ):
      interval = date_block_interval(
        np.full(len(daily), station),
        daily.index.to_numpy(),
        (daily[model] - daily[reference]).to_numpy(),
      )
      rows.append([model, reference, *interval])
  return pd.DataFrame(
    rows, columns=["model", "reference", "delta", "low", "high"]
  )


def inputs(
  root: Path, device: str
) -> tuple[DailyCases, np.ndarray, np.ndarray]:
  cfg = load_rolling_config(root / "timesfm.toml")
  if (
    cfg is None
    or cfg.backend != "timesfm"
    or cfg.dependence != "timesfm"
    or cfg.dependence_path != cfg.model_path
    or not cfg.stations
    or len(cfg.stations) != 1
  ):
    raise ValueError("Supply one station and a shared TimesFM checkpoint")
  if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.25)
  station = cfg.stations[0]
  cfg = replace(cfg, device=device, batch_size=32)
  stats = json.loads((root / "timesfm/margins/stats.json").read_text())
  path = root / "timesfm/margins/predictions.npz"
  if (
    file_sha256(path) != stats["files"]["predictions.npz"]
    or verify_data(cfg.data_dir) != stats["data"]
    or checkpoint_digest(cfg.model_path) != stats["checkpoint"]
    or file_sha256(root / "timesfm.toml") != stats["config"]
  ):
    raise ValueError("Forecast inputs have changed")
  data = load_station(cfg.data_dir, station, cfg.selection, sha256=None)
  cases = daily_cases(data, cfg, MODELED + DERIVED)
  with np.load(path) as arrays:
    np.testing.assert_array_equal(cases.issue, arrays["issue"])
    pits = arrays["pits"]
    independent = -arrays["logpdf"][cases.test].sum(1)
  return cases, pits, independent


@torch.inference_mode()
def run(root: Path, out: Path, device: str) -> None:
  cases, pits, independent = inputs(root, device)
  station = cases.station
  out.mkdir(parents=True, exist_ok=True)
  diagnostics(cases, pits, out)
  dates = cases.issue[cases.test]
  prior = (
    pd.read_parquet(root / "timesfm/timesfm/100/scores.parquet")
    .pivot(index="issue", columns="arm", values="joint_nll_modeled")
    .loc[dates]
  )
  np.testing.assert_allclose(prior.independence, independent)
  daily = pd.DataFrame(
    {"independence": independent, "gaussian": prior.gaussian.to_numpy()},
    index=dates,
  )
  daily.index.name = "issue"
  rows = []
  transforms: tuple[Transform, ...] = ("logit", "probit")
  for scope in SCOPES:
    for transform in transforms:
      name = f"{scope}_{transform}"
      start = time.monotonic()
      logs, ranks = evaluate(cases, pits, scope, transform)
      np.savez(out / f"{name}.npz", issue=dates, logs=logs, ranks=ranks)
      nll = independent - to_numpy(
        mixture_log_density(torch.from_numpy(logs.T))
      )
      daily[name] = nll
      daily.to_csv(out / "daily.csv")
      if name == "full_logit":
        np.testing.assert_allclose(nll, prior.mixture, atol=0.002, rtol=0)
      delta, lo, hi = date_block_interval(
        np.full(len(dates), cases.station),
        dates,
        nll - prior.mixture.to_numpy(),
      )
      rows.append(
        [scope, transform, nll.mean(), delta, lo, hi, (nll < independent).sum()]
      )
      pd.DataFrame(
        rows,
        columns=[
          "scope",
          "transform",
          "nll",
          "delta_vs_full_logit",
          "low",
          "high",
          "wins_vs_independence",
        ],
      ).to_csv(out / "summary.csv", index=False)
      print(name, nll.mean(), round(time.monotonic() - start, 1), flush=True)
  comparisons(daily, station).to_csv(out / "comparisons.csv", index=False)
  if device == "cuda":
    print(
      "Peak allocated MiB",
      torch.cuda.max_memory_allocated() / 2**20,
      flush=True,
    )


def window(cases: DailyCases, length: int) -> DailyCases:
  cfg = replace(
    cases.cfg,
    context_length=length,
    min_history=min(cases.cfg.min_history, 3 * length // 4),
  )
  return replace(cases, cfg=cfg)


@torch.inference_mode()
def contexts(root: Path, prior: Path, out: Path, device: str) -> None:
  cases, pits, independent = inputs(root, device)
  if cases.cfg.context_length != 256:
    raise ValueError("The reference must use 256-day histories")
  dates = cases.issue[cases.test]
  saved = pd.read_csv(prior / "daily.csv", index_col=0, parse_dates=True)
  np.testing.assert_array_equal(saved.index.to_numpy(), dates)
  np.testing.assert_allclose(saved.independence, independent)
  out.mkdir(parents=True, exist_ok=True)
  daily = pd.DataFrame({"independence": independent}, index=dates)
  daily.index.name = "issue"
  rows = []
  stations = np.full(len(dates), cases.station)
  for length in (256, 32, 64, 128, 512):
    panel = window(cases, length)
    for scope in ("intermediate", "full"):
      name = f"{scope}_{length}"
      baseline = saved[f"{scope}_probit"].to_numpy()
      start = time.monotonic()
      if length == 256:
        with np.load(prior / f"{scope}_probit.npz") as arrays:
          np.testing.assert_array_equal(arrays["issue"], dates)
          logs = arrays["logs"]
      else:
        cache: dict[str, np.ndarray] = {}
        logs, ranks = evaluate(panel, pits, scope, "probit", cache=cache)
        np.savez(
          out / f"{name}.npz",
          issue=dates,
          logs=logs,
          ranks=ranks,
          levels=cache["levels"],
          lower_issue=cache["lower_issue"],
          upper_issue=cache["upper_issue"],
          lower_quantiles=cache["lower_quantiles"],
          upper_quantiles=cache["upper_quantiles"],
          lower_logs=cache["lower_logs"],
          upper_logs=cache["upper_logs"],
        )
      copula = -to_numpy(mixture_log_density(torch.from_numpy(logs.T)))
      nll = independent + copula
      if length == 256:
        np.testing.assert_allclose(nll, baseline)
      daily[name] = nll
      daily.to_csv(out / "daily.csv")
      delta = date_block_interval(stations, dates, nll - baseline)
      diff = date_block_interval(stations, dates, copula)
      rows.append(
        [
          scope,
          length,
          panel.cfg.min_history,
          len(dates),
          nll.mean(),
          *diff,
          *delta,
          (copula < 0).sum(),
        ]
      )
      pd.DataFrame(
        rows,
        columns=[
          "scope",
          "context_length",
          "min_history",
          "n",
          "joint_nll",
          "copula_nll",
          "low_vs_independence",
          "high_vs_independence",
          "delta_vs_256",
          "low_vs_256",
          "high_vs_256",
          "wins_vs_independence",
        ],
      ).to_csv(out / "summary.csv", index=False)
      print(name, nll.mean(), round(time.monotonic() - start, 1), flush=True)
  if device == "cuda":
    print("Peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  parser.add_argument("--context-study", type=Path, metavar="PRIOR")
  args = parser.parse_args()
  torch.set_num_threads(2)
  if args.context_study is None:
    run(args.root, args.out, args.device)
  else:
    contexts(args.root, args.context_study, args.out, args.device)
