"""How far each rebuilt S1 vine is from the stored one, with the cards used.

A cell that already held ``vine-folds10`` (or ``vine-folds20``) and was given
the one-direction output rebuilt the vine's members on the stored margins and
wrote the rebuild's averaged density as ``<arm>-refit``; its ``arms`` row
records ``rebuild_check`` against :data:`REBUILD_TOLERANCE`. This script
reads every such cell under the ``--in`` folders (each holding ``cells/``)
and writes ``rebuild.csv``, one row per rebuild, with the card the stored
vine and the rebuild ran on, beside the differences of the full mixture's
log density at each test point: at the margins' transforms (``joint``) and
at the true transforms (``copula``). It also writes ``by_model_d_n.csv``,
one row per model, d, n and ``same_card``: the number of rebuilds, the
largest absolute mean change and the largest change at one point, each for
the joint and the copula.

``point_change_above_1e6`` flags a rebuild that moves any point by more than
1e-6. It is a test for TabPFN and Nori only, whose same-card rebuilds the
plan predicts move no point beyond that; TabICL sizes its batches from the
free GPU memory, so its points move on one card too
(``summaries/tabicl_repro_2026-12-24``), and its flag is reported, not
tested. Acceptance is ``rebuild_check`` for every model, on the means.

The differences are recomputed from ``pointwise`` as the runner computes
them (equal-weight mixture over the members, refit minus stored, point by
point), and the script stops if a recomputed mean or maximum does not match
the ``arms`` row. It writes nothing under ``--in``.

Usage::

    python rebuild_table.py --in $R/s1 --in $R/s1-folds10-rerun \
      --in $R/s1-rebuild-samecard --out summaries/rebuild_cards_2026-12-25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from npcc import mixture_log_density

#: The runner's tolerance on either mean difference.
REBUILD_TOLERANCE = 1e-3

#: The largest change at one point a same-card TabPFN or Nori rebuild is
#: expected to stay within; reported only, the check is on the means.
POINT_TOLERANCE = 1e-6

#: Display names of the backends.
MODELS = {"tabpfn-quantiles": "TabPFN", "tabicl": "TabICL", "nori": "Nori"}

#: Columns of ``rebuild.csv``, in order.
COLUMNS = [
  "model",
  "dgp",
  "d",
  "n",
  "rep",
  "stored_arm",
  "stored_card",
  "rebuild_card",
  "same_card",
  "margins_card",
  "joint_mean_diff",
  "copula_mean_diff",
  "copula_sd_diff",
  "max_abs_joint",
  "max_abs_copula",
  "max_abs_diff",
  "point_change_above_1e6",
  "tolerance",
  "check",
  "members",
  "test_points",
  "stored_commit",
  "rebuild_commit",
  "source",
  "cell",
]


def mixture(pointwise: pd.DataFrame, column: str, k: int, m: int) -> np.ndarray:
  """The members' equal-weight mixture of ``column``, by test point."""
  ratios = torch.as_tensor(
    pointwise[column].to_numpy(dtype=np.float64, copy=True)
  )
  return mixture_log_density(ratios.reshape(k, m)).numpy()


def arm_rows(pointwise: pd.DataFrame, label: str, backend: str) -> pd.DataFrame:
  """One arm's pointwise rows, members first, then test points."""
  mine = pointwise[
    (pointwise["decomposition"] == label)
    & (pointwise["copula_backend"] == backend)
  ]
  return mine.sort_values(["member", "test_index"])


def margins_card(cell: Path) -> str | None:
  """The card the cell's margins were fitted on, from its timing table."""
  timing = pd.read_parquet(cell / "timing.parquet")
  fits = timing[timing["step"] == "margin_fit"]
  if fits.empty:
    return None
  names = fits["device_name"].dropna().unique()
  return str(names[0]) if len(names) == 1 else ",".join(map(str, names))


def check_close(name: str, recomputed: float, stored: float, cell: str) -> None:
  """Stop unless a recomputed difference matches the ``arms`` row."""
  if not np.isclose(recomputed, stored, rtol=1e-6, atol=1e-9):
    raise SystemExit(
      f"{cell}: recomputed {name} must match the arms table; got "
      f"{recomputed!r} against {stored!r}"
    )


def rebuilds(source: str, cell: Path) -> list[dict[str, object]]:
  """One row per ``-refit`` arm of a cell; none where it holds no rebuild."""
  arms = pd.read_parquet(cell / "arms.parquet")
  if "rebuild_of" not in arms.columns:
    return []
  refits = arms[
    arms["rebuild_of"].notna() & arms["decomposition"].str.endswith("-refit")
  ]
  if refits.empty:
    return []
  pointwise = pd.read_parquet(cell / "pointwise.parquet")
  rows = []
  for _, refit in refits.iterrows():
    label, backend = str(refit["rebuild_of"]), str(refit["copula_backend"])
    stored = arms[
      (arms["decomposition"] == label) & (arms["copula_backend"] == backend)
    ].iloc[0]
    old = arm_rows(pointwise, label, backend)
    new = arm_rows(pointwise, str(refit["decomposition"]), backend)
    k = int(old["member"].nunique())
    m = len(old) // k
    if len(new) != len(old) or k * m != len(old):
      raise SystemExit(
        f"{cell.name}: {refit['decomposition']} must hold as many pointwise "
        f"rows as {label}; got {len(new)} and {len(old)}"
      )
    joint = mixture(new, "log_ratio", k, m) - mixture(old, "log_ratio", k, m)
    copula = mixture(new, "copula_log_ratio", k, m) - mixture(
      old, "copula_log_ratio", k, m
    )
    row = {
      "model": MODELS.get(str(refit["backend"]), str(refit["backend"])),
      "dgp": refit["dgp"],
      "d": int(refit["d"]),
      "n": int(refit["n"]),
      "rep": int(refit["rep"]),
      "stored_arm": label,
      "stored_card": stored["device_name"],
      "rebuild_card": refit["device_name"],
      "same_card": stored["device_name"] == refit["device_name"],
      "margins_card": margins_card(cell),
      "joint_mean_diff": float(joint.mean()),
      "copula_mean_diff": float(copula.mean()),
      "copula_sd_diff": float(copula.std(ddof=1)),
      "max_abs_joint": float(np.abs(joint).max()),
      "max_abs_copula": float(np.abs(copula).max()),
      "tolerance": float(refit["rebuild_tolerance"]),
      "check": refit["rebuild_check"],
      "members": k,
      "test_points": m,
      "stored_commit": str(stored["commit"])[:7],
      "rebuild_commit": str(refit["commit"])[:7],
      "source": source,
      "cell": cell.name,
    }
    row["max_abs_diff"] = max(row["max_abs_joint"], row["max_abs_copula"])
    row["point_change_above_1e6"] = row["max_abs_diff"] > POINT_TOLERANCE
    for ours, theirs in (
      ("joint_mean_diff", "rebuild_joint_mean_diff"),
      ("copula_mean_diff", "rebuild_copula_mean_diff"),
      ("max_abs_diff", "rebuild_max_abs_diff"),
    ):
      check_close(ours, row[ours], float(refit[theirs]), cell.name)
    passed = max(
      abs(row["joint_mean_diff"]), abs(row["copula_mean_diff"])
    ) <= float(refit["rebuild_tolerance"])
    if (refit["rebuild_check"] == "pass") != passed:
      raise SystemExit(f"{cell.name}: rebuild_check disagrees with the means")
    rows.append(row)
  return rows


def by_model_d_n(table: pd.DataFrame) -> pd.DataFrame:
  """The rebuilds by model, d, n and card agreement, at their largest."""
  absolute = table.assign(
    abs_joint_mean=table["joint_mean_diff"].abs(),
    abs_copula_mean=table["copula_mean_diff"].abs(),
  )
  return (
    absolute.groupby(["model", "d", "n", "same_card"], as_index=False)
    .agg(
      rebuilds=("cell", "size"),
      max_abs_joint_mean=("abs_joint_mean", "max"),
      max_abs_copula_mean=("abs_copula_mean", "max"),
      max_abs_joint=("max_abs_joint", "max"),
      max_abs_copula=("max_abs_copula", "max"),
    )
    .sort_values(["model", "d", "n", "same_card"])
  )


def main() -> None:
  """Read the rebuilt cells; write ``rebuild.csv`` and ``by_model_d_n.csv``."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
    "--in",
    dest="inputs",
    action="append",
    required=True,
    help="a study folder holding cells/; as NAME=DIR to name it in 'source'",
  )
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows: list[dict[str, object]] = []
  for spec in args.inputs:
    name, _, path = spec.rpartition("=")
    folder = Path(path)
    source = name or folder.name
    for cell in sorted((folder / "cells").iterdir()):
      if (cell / "arms.parquet").is_file() and (cell / "DONE").exists():
        rows.extend(rebuilds(source, cell))
  table = pd.DataFrame(rows, columns=COLUMNS).sort_values(
    ["model", "dgp", "d", "n", "rep", "source"]
  )
  args.out.mkdir(parents=True, exist_ok=True)
  target = args.out / "rebuild.csv"
  table.to_csv(target, index=False, float_format="%.6g")
  with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(table.drop(columns=["cell"]).to_string(index=False))
  print(f"{len(table)} rebuilds -> {target}")
  grouped = by_model_d_n(table)
  grouped.to_csv(
    args.out / "by_model_d_n.csv", index=False, float_format="%.6g"
  )
  print(grouped.to_string(index=False))


if __name__ == "__main__":
  main()
