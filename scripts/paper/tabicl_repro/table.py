"""How closely TabICL's d = 10 vine reproduces, run against run.

Reads the runs named in ``--runs`` (a TSV: ``label``, ``dir``, ``sharing``,
``pinned``, ``card_used_at_start_mib``, ``card_total_mib``), each an
``npcc-study --out`` folder holding one cell, under ``--root``. Writes
``pairs.csv``, one row per pair of runs compared, and ``runs.csv``, one row
per run, into ``--summary``. It writes nothing under ``--root``.

Every run is the same cell: configs ``accept.toml`` (d = 10, n = 1000, K = 1,
vine DGP, rep 0, the vine and its independence arm), the same seeds and the
same npcc commit; only the TabICL network sharing, the free GPU memory at the
start, and whether TabICL's free-memory reads were pinned differ.

Usage::

    python table.py --root /home/thibault/ws-tabicl \
      --runs summaries/tabicl_repro_2026-12-24/runs.tsv \
      --summary summaries/tabicl_repro_2026-12-24
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

#: The pairs compared, each with the question it answers.
PAIRS = (
  ("shared", "private", "sharing, unpinned"),
  ("shared", "shared-b", "repeat of the shared arm, unpinned"),
  ("shared-b", "private", "sharing, unpinned, both with the card mostly free"),
  ("pin-shared", "pin-private", "sharing, free-memory reads pinned (decides)"),
)


def cell_dir(path: Path) -> Path:
  """The single cell of a study output folder, or the folder itself."""
  cells = path / "cells"
  if not cells.is_dir():
    return path
  (cell,) = cells.iterdir()
  return cell


def read(path: Path, name: str) -> pd.DataFrame:
  """One of a cell's tables."""
  return pd.read_parquet(cell_dir(path) / f"{name}.parquet")


def max_abs(left: pd.Series, right: pd.Series) -> float:
  """The largest absolute difference of two aligned columns."""
  return float(np.nanmax(np.abs(left.to_numpy() - right.to_numpy())))


def mean_abs(left: pd.Series, right: pd.Series) -> float:
  """The mean absolute difference of two aligned columns."""
  return float(np.nanmean(np.abs(left.to_numpy() - right.to_numpy())))


def compare(root: Path, runs: pd.DataFrame) -> pd.DataFrame:
  """One row per pair in :data:`PAIRS`."""
  keys = ["decomposition", "member", "test_index"]
  score_keys = ["decomposition", "k", "metric"]
  rows = []
  for left, right, question in PAIRS:
    a_run, b_run = runs.loc[left], runs.loc[right]
    a = read(root / a_run["dir"], "pointwise").sort_values(keys)
    b = read(root / b_run["dir"], "pointwise").sort_values(keys)
    if (
      not a[keys].reset_index(drop=True).equals(b[keys].reset_index(drop=True))
    ):
      raise ValueError(f"{left} and {right} hold different test points")
    sa = read(root / a_run["dir"], "scores").sort_values(score_keys)
    sb = read(root / b_run["dir"], "scores").sort_values(score_keys)
    device = read(root / a_run["dir"], "timing")["device_name"].iloc[0]
    rows.append(
      {
        "left": left,
        "right": right,
        "question": question,
        "points": len(a),
        "max_abs_log_ratio": max_abs(a["log_ratio"], b["log_ratio"]),
        "max_abs_copula_log_ratio": max_abs(
          a["copula_log_ratio"], b["copula_log_ratio"]
        ),
        "max_abs_score": max_abs(sa["value"], sb["value"]),
        "mean_abs_log_ratio": mean_abs(a["log_ratio"], b["log_ratio"]),
        "mean_abs_copula_log_ratio": mean_abs(
          a["copula_log_ratio"], b["copula_log_ratio"]
        ),
        "bit_identical": bool(
          np.array_equal(a["log_ratio"].to_numpy(), b["log_ratio"].to_numpy())
          and np.array_equal(
            a["copula_log_ratio"].to_numpy(), b["copula_log_ratio"].to_numpy()
          )
          and np.array_equal(sa["value"].to_numpy(), sb["value"].to_numpy())
        ),
        "left_free_mib_at_start": a_run["free_mib_at_start"],
        "right_free_mib_at_start": b_run["free_mib_at_start"],
        "card": device,
      }
    )
  return pd.DataFrame(rows)


def describe(root: Path, runs: pd.DataFrame) -> pd.DataFrame:
  """One row per run: its settings, peak GPU memory and wall time."""
  rows = []
  for label, run in runs.iterrows():
    timing = read(root / run["dir"], "timing")
    rows.append(
      {
        "label": label,
        "sharing": run["sharing"],
        "pinned": run["pinned"],
        "free_mib_at_start": run["free_mib_at_start"],
        "peak_gpu_alloc_mib": float(timing["gpu_peak_alloc_mb"].max()),
        "seconds": float(timing["seconds"].sum()),
        "card": timing["device_name"].iloc[0],
      }
    )
  return pd.DataFrame(rows)


def main() -> None:
  """Write ``pairs.csv`` and ``runs.csv``."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--root", type=Path, required=True)
  parser.add_argument("--runs", type=Path, required=True)
  parser.add_argument("--summary", type=Path, required=True)
  args = parser.parse_args()
  runs = pd.read_csv(args.runs, sep="\t").set_index("label")
  runs["free_mib_at_start"] = (
    runs["card_total_mib"] - runs["card_used_at_start_mib"]
  )
  args.summary.mkdir(parents=True, exist_ok=True)
  compare(args.root, runs).to_csv(args.summary / "pairs.csv", index=False)
  describe(args.root, runs).to_csv(args.summary / "runs.csv", index=False)


if __name__ == "__main__":
  main()
