"""How much S5's timings vary when a cell runs again on another node.

S5 times each cell once. This script compares that first run with a repeat
of a few cells on the same card type and source, on a different node:
``--first`` is S5's output folder (``$R/s5-6e1ffd2``), ``--repeat`` the
repeat's (``$R/s5-6e1ffd2-repeat``), both written by ``npcc-study``. Every
cell finished (``DONE``) in both folders is compared. A cell that is only in
one folder is listed on stderr and left out.

For each cell and arm (``margins``, ``chain``, ``vine-folds10``, ...) and for
the whole cell, it writes the seconds of both runs and the relative
difference, ``(repeat - first) / first``, by phase. The phases group the
steps the way Figure S5 does (``npcc-summary s5``):

- ``fit``: ``structure`` and ``copula_fit``, or ``margin_fit`` for the margins;
- ``eval``: ``copula_eval`` (the test points at the fitted transforms), or
  ``copula_data`` and ``margin_eval`` for the margins;
- ``total``: every timed step of the arm, ``copula_eval_true`` and ``score``
  included. For ``arm = cell`` it is every step of the cell.

``--nodes`` is the TSV that ``s5-submit.sh repeat`` writes (``position``,
``key``, ``first_job``, ``first_node``, ``repeat_job``, ``repeat_node``). When
given, each row names the node of both runs; ``s5-submit.sh repeat-status``
fills ``repeat_node``, and a compared cell whose row is missing or still says
``pending`` is refused. The card is read from the timing tables'
``device_name``. An existing ``repeat.csv`` in ``--out`` is never replaced.

Usage::

    python scripts/paper/s5_repeat.py --first $R/s5-6e1ffd2 \\
      --repeat $R/s5-6e1ffd2-repeat \\
      --nodes $R/s5-prepared-6e1ffd2/repeat-nodes.tsv --out summaries/s5_repeat
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

#: Steps of each phase; the margins' steps carry no decomposition.
FIT = ("structure", "copula_fit", "margin_fit")
EVAL = ("copula_eval", "copula_data", "margin_eval")
#: A Slurm node name, as ``sacct`` reports a one-node job's ``NodeList``.
NODE = re.compile(r"[a-z]+[0-9]+")


def read_timing(cell: Path) -> pd.DataFrame:
  """A cell's timing table, parquet or CSV."""
  for name in ("timing.parquet", "timing.csv"):
    path = cell / name
    if path.exists():
      if path.suffix == ".parquet":
        return pd.read_parquet(path)
      return pd.read_csv(path)
  raise FileNotFoundError(f"no timing table in {cell}")


def finished(out: Path) -> dict[str, Path]:
  """The finished cells of an ``npcc-study`` output folder, by key."""
  return {
    p.name: p
    for p in sorted((out / "cells").glob("*"))
    if (p / "DONE").exists()
  }


def phases(timing: pd.DataFrame) -> pd.DataFrame:
  """Seconds per arm and phase, plus the whole cell as ``arm = cell``."""
  t = timing.copy()
  t["arm"] = t["decomposition"].fillna("margins").astype(str)
  rows = []
  for arm, g in t.groupby("arm", sort=False):
    rows.append((arm, "fit", g.loc[g["step"].isin(FIT), "seconds"].sum()))
    rows.append((arm, "eval", g.loc[g["step"].isin(EVAL), "seconds"].sum()))
    rows.append((arm, "total", g["seconds"].sum()))
  rows.append(("cell", "total", t["seconds"].sum()))
  return pd.DataFrame(rows, columns=["arm", "phase", "seconds"])


def compare(first: Path, repeat: Path) -> pd.DataFrame:
  """One row per cell, arm and phase: both runs' seconds and their change."""
  a, b = finished(first), finished(repeat)
  for key in sorted(set(a) ^ set(b)):
    where = "first" if key in a else "repeat"
    print(f"only in the {where} run, left out: {key}", file=sys.stderr)
  frames = []
  for key in sorted(set(a) & set(b)):
    ta, tb = read_timing(a[key]), read_timing(b[key])
    pa, pb = phases(ta), phases(tb)
    both = pa.merge(
      pb, on=["arm", "phase"], how="outer", suffixes=("_first", "_repeat")
    )
    labels = ta.iloc[0]
    for i, column in enumerate(("cell", "backend", "d", "n")):
      both.insert(i, column, key if column == "cell" else labels[column])
    both["device_first"] = ",".join(sorted(set(ta["device_name"])))
    both["device_repeat"] = ",".join(sorted(set(tb["device_name"])))
    frames.append(both)
  if not frames:
    raise SystemExit("no cell is finished in both runs")
  table = pd.concat(frames, ignore_index=True)
  table["rel_diff"] = (
    table["seconds_repeat"] - table["seconds_first"]
  ) / table["seconds_first"]
  return table


def with_nodes(table: pd.DataFrame, path: Path) -> pd.DataFrame:
  """``table`` with each cell's two nodes from ``path``.

  Every compared cell needs a row, and both nodes must be node names: a
  ``repeat_node`` that still reads ``pending`` (``s5-submit.sh repeat-status``
  not run, or the repeat not finished) would otherwise reach the table as if
  it were a node.
  """
  nodes = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
  nodes = nodes.rename(columns={"key": "cell"})
  nodes = nodes[["cell", "first_node", "repeat_node"]]
  missing = sorted(set(table["cell"]) - set(nodes["cell"]))
  if missing:
    raise SystemExit(
      f"--nodes must have a row for every compared cell; got none for {missing}"
    )
  nodes = nodes[nodes["cell"].isin(table["cell"])]
  for column in ("first_node", "repeat_node"):
    bad = nodes.loc[~nodes[column].map(NODE.fullmatch).astype(bool)]
    if not bad.empty:
      got = dict(zip(bad["cell"], bad[column], strict=True))
      raise SystemExit(
        f"--nodes {column} must name a node for every compared cell; got "
        f"{got}. Run `s5-submit.sh repeat-status` once the repeat is done."
      )
  return table.merge(nodes, on="cell", how="left")


def main(argv: list[str] | None = None) -> int:
  """Write ``repeat.csv`` into ``--out`` and print it."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--first", type=Path, required=True)
  parser.add_argument("--repeat", type=Path, required=True)
  parser.add_argument("--nodes", type=Path, default=None)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  target = args.out / "repeat.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a repeat.csv already; got {target}. "
      "Write into a new folder."
    )
  table = compare(args.first, args.repeat)
  if args.nodes is not None:
    table = with_nodes(table, args.nodes)
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(target, index=False)
  with pd.option_context("display.width", 200, "display.max_rows", 500):
    shown = table.drop(columns=["cell"]).round(
      {"seconds_first": 1, "seconds_repeat": 1, "rel_diff": 4}
    )
    print(shown.to_string(index=False))
  return 0


if __name__ == "__main__":
  sys.exit(main())
