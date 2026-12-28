"""S2's chain less each vine density per entry, and the refits' shifts.

``npcc-summary s2`` sets the chain against the averaged vine per entry
(``chain_vine*.csv``), and against the densities only pooled over processes
and n (``table_s2_vines.csv``). This script writes, from the cells' own
``scores``, the per-entry comparison with ``vine-folds10-orders`` and
``vine-folds10-onedir``, and, from the pass's ``rebuild_checks.csv``, how far
the refitted averaged vine moved from the stored one.

Usage::

    python orders_tables.py $R OUT

reads ``$R/s2-8192``, ``$R/s2-8192-folds10-rerun`` (whose cells are read in
place of their copies) and ``$R/s2-onedir-8d71897``, and writes three files
to ``OUT``:

``chain_vine_densities.csv``
    By DGP, d, n, backend, metric and ``vine``: the chain's divergence less
    the vine's, paired within a replicate, each arm at its full mixture and
    on all 8,192 test points, so a negative value says the chain is the
    closer to the truth. ``units``, ``mean``, ``se``, ``beyond_2se`` (the
    mean is more than two SE from zero) and ``clear`` (its 95% t interval on
    ``units - 1`` degrees of freedom leaves zero out).
``refit_shifts_cells.csv``
    Per cell, the refitted averaged vine's divergence less the stored one's,
    joint and copula (``joint_shift``, ``copula_shift``), the largest change
    of the mixture's log density at one test point (``max_point_diff``), the
    cards of the two fits, and ``run_check``, the pass's own check at 0.001
    on the cell's mean, a limit dropped since (the summary reads every cell).
``refit_shifts_entries.csv``
    The same by backend, DGP and n over the replicates: ``mean``, ``se``,
    ``max_abs_cell``, and ``flagged``, whether the shift is beyond two SE
    and above 0.002, the rule that replaced the per-cell limit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

STORED, REFIT = "vine-folds10", "vine-folds10-refit"
DENSITIES = ("vine-folds10-orders", "vine-folds10-onedir")
ENTRY = ["dgp", "d", "n", "backend", "metric"]
#: The per-entry rule of the refits: beyond two SE and above this shift.
LIMIT = 0.002


def full(scores: pd.DataFrame) -> pd.DataFrame:
  """Each arm at its full mixture and on the full test design."""
  frame = scores[scores["n_test"] == scores["n_test"].max()]
  largest = frame.groupby(["decomposition", "copula_backend"])["k"]
  return frame[frame["k"] == largest.transform("max")]


def read(root: Path) -> pd.DataFrame:
  """Every cell's chain, stored vine, refit and vine densities."""
  passed = root / "s2-onedir-8d71897"
  frames = []
  for folder in ("s2-8192", "s2-8192-folds10-rerun"):
    for cell in sorted((passed / folder / "cells").iterdir()):
      if not (cell / "DONE").exists():
        raise FileNotFoundError(f"{cell} must be finished; it has no DONE")
      own = pd.read_parquet(
        root / folder / "cells" / cell.name / "scores.parquet"
      )
      own = own[own["decomposition"].isin(["chain", STORED])]
      frames += [full(own), full(pd.read_parquet(cell / "scores.parquet"))]
  table = pd.concat(frames, ignore_index=True)
  if not (table["copula_backend"] == table["backend"]).all():
    raise ValueError("every arm read must be on its cell's own backend")
  return table


def summarize(values: pd.DataFrame, by: list[str]) -> pd.DataFrame:
  """The mean of ``value`` over the replicates, its SE and the two rules."""
  table = values.groupby(by, as_index=False)["value"].agg(
    units="size", mean="mean", se="sem"
  )
  size = table["mean"].abs()
  quantile = special.stdtrit(table["units"] - 1.0, 0.975)
  table["beyond_2se"] = size > 2.0 * table["se"]
  table["clear"] = size > quantile * table["se"]
  return table


def main(root: Path, out: Path) -> None:
  """Write the three files."""
  wide = read(root).pivot(
    index=["cell", *ENTRY, "rep"], columns="decomposition", values="value"
  )
  if wide.isna().any(axis=None):
    raise ValueError("every cell must hold every arm; some are missing")
  gaps = [
    (wide["chain"] - wide[vine]).rename("value").reset_index().assign(vine=vine)
    for vine in DENSITIES
  ]
  table = summarize(pd.concat(gaps, ignore_index=True), [*ENTRY, "vine"])
  table.to_csv(out / "chain_vine_densities.csv", index=False)

  moved = (wide[REFIT] - wide[STORED]).rename("value").reset_index()
  cells = moved.pivot(
    index=["cell", "backend", "dgp", "d", "n", "rep"],
    columns="metric",
    values="value",
  )
  cells = cells.rename(
    columns={"kl": "joint_shift", "copula_kl": "copula_shift"}
  )
  checks = pd.read_csv(root / "s2-onedir-8d71897" / "rebuild_checks.csv")
  checks = checks.set_index("key")
  cells = cells.reset_index().join(
    checks[["stored_card", "rebuild_card", "max_abs_diff", "rebuild_check"]],
    on="cell",
  )
  # The pass records the change of the mean log density, minus a divergence's.
  recorded = checks.loc[cells["cell"], ["joint_mean_diff", "copula_mean_diff"]]
  gap = cells[["joint_shift", "copula_shift"]].to_numpy() + recorded.to_numpy()
  if np.abs(gap).max() > 1e-9:
    raise ValueError(
      "the cells' refit shifts must be those rebuild_checks.csv records; got "
      f"a difference of {np.abs(gap).max()}"
    )
  cells = cells.rename(
    columns={
      "rebuild_card": "refit_card",
      "max_abs_diff": "max_point_diff",
      "rebuild_check": "run_check",
    }
  )[
    [
      *("cell", "backend", "dgp", "d", "n", "rep"),
      *("joint_shift", "copula_shift", "max_point_diff"),
      *("stored_card", "refit_card", "run_check"),
    ]
  ]
  cells.to_csv(out / "refit_shifts_cells.csv", index=False)

  by = ["backend", "dgp", "d", "n", "metric"]
  entries = summarize(moved, by).drop(columns="clear")
  largest = moved.assign(value=moved["value"].abs()).groupby(by)["value"].max()
  entries = entries.join(largest.rename("max_abs_cell"), on=by)
  entries["flagged"] = entries["beyond_2se"] & (entries["mean"].abs() > LIMIT)
  entries.to_csv(out / "refit_shifts_entries.csv", index=False)


if __name__ == "__main__":
  main(Path(sys.argv[1]), Path(sys.argv[2]))
