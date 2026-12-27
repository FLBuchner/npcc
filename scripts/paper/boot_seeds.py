r"""Compare summaries that differ in the bootstrap of their intervals alone.

The paper reads from a comparison whether its interval lies above zero, below
zero or around it. This script takes the same summary written with several
bootstraps, such as three seeds, and lists the comparisons that read
differently under them::

    python scripts/paper/boot_seeds.py --out boot_seeds.csv \
      --summary 2026=SUMMARY 1=SEED1 2=SEED2

Each ``--summary`` is a label and a folder; every table (``.csv``) of the
first one that has an interval is read, at the same path, from all of them.
An interval is a pair of columns whose names differ in ``low`` and ``high``,
as ``diff_chain_low`` and ``diff_chain_high``.

The bootstrap must not move anything else, so the script stops if the tables
differ in another column, by more than ``--tolerance`` where it is a number,
and prints the largest difference of each table. Columns named ``se`` or
``se_<...>`` hold standard errors and may differ, and so may ``source``, the
folder that a row was read from. The rows of a table that have no interval are
not compared unless ``--every-row`` is given: in ``checks.csv`` of the
comparison of Kendall's tau they are simulations, which the seed moves too.

The output has a row per comparison and interval: the ``table``, the
``interval`` (its columns' name without ``low``), the ``comparison`` (the
values of the columns of text and of ``context_length``), the ``estimate``,
and ``low_<label>`` and ``high_<label>`` for each summary. It has its header
alone if no reading differs.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

#: The columns that say what a row compares, beside those of text.
KEYS = ("context_length", "group")

#: Columns of text that do not.
REMARKS = ("sign", "note", "source")

#: The names of the estimate of an interval, for a table's only interval or
#: its block lengths, and for the two that Table A1-a has.
ESTIMATES = {
  "diff": ("diff_mean",),
  "diff_chain": ("diff_chain_mean",),
}
ESTIMATE = (
  "primary_minus_reference",
  "mixture_minus_member",
  "observed",
  "mean",
)


def intervals(columns: Sequence[str]) -> dict[str, tuple[str, str]]:
  """The pairs of columns that hold an interval, by what they share.

  Parameters
  ----------
  columns : sequence of str
      A table's columns.

  Returns
  -------
  dict of str to tuple of str
      The names of the lower and the upper end; the key is the name without
      ``low`` and the underscore beside it.
  """
  found = {}
  for low in columns:
    parts = low.split("_")
    if parts.count("low") != 1:
      continue
    high = "_".join("high" if p == "low" else p for p in parts)
    if high in columns:
      found["_".join(p for p in parts if p != "low")] = (low, high)
  return found


def reading(low: pd.Series, high: pd.Series) -> np.ndarray:
  """1 for an interval above zero, -1 for one below, 0 for one around it."""
  return np.where(low > 0, 1, np.where(high < 0, -1, 0))


def difference(
  name: str, first: pd.DataFrame, other: pd.DataFrame, tolerance: float
) -> float:
  """The largest difference between two tables outside the bootstrap.

  Parameters
  ----------
  name : str
      The table's name, for the messages.
  first, other : pandas.DataFrame
      The tables without the columns that may differ.
  tolerance : float
      The largest difference allowed between two numbers.

  Returns
  -------
  float
      The largest absolute difference between two numbers.

  Raises
  ------
  ValueError
      If the tables have other rows, columns or values.
  """
  if list(first.columns) != list(other.columns) or len(first) != len(other):
    raise ValueError(
      f"{name} must have the same rows and columns in every summary; got "
      f"{first.shape} and {other.shape}"
    )
  largest = 0.0
  for column in first.columns:
    a, b = first[column], other[column]
    if (a.isna().to_numpy() != b.isna().to_numpy()).any():
      raise ValueError(f"{name} must have the same blanks in {column}")
    if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
      gap = np.abs(a.to_numpy() - b.to_numpy())
      worst = float(np.nanmax(gap)) if a.notna().any() else 0.0
      if worst > tolerance:
        raise ValueError(
          f"{name} must not change outside its intervals; got a difference "
          f"of {worst:.3g} in {column}"
        )
      largest = max(largest, worst)
    elif (a.dropna().to_numpy() != b.dropna().to_numpy()).any():
      raise ValueError(
        f"{name} must not change outside its intervals; got other values in "
        f"{column}"
      )
  return largest


def differing(
  name: str, tables: Mapping[str, pd.DataFrame]
) -> list[dict[str, object]]:
  """The comparisons of a table that read differently between summaries.

  Parameters
  ----------
  name : str
      The table's name.
  tables : mapping of str to pandas.DataFrame
      The table in each summary, by the summary's label.

  Returns
  -------
  list of dict
      The rows of the output.
  """
  first = next(iter(tables.values()))
  text = [
    c
    for c in first.columns
    if c in KEYS
    or (not pd.api.types.is_numeric_dtype(first[c]) and c not in REMARKS)
  ]
  rows: list[dict[str, object]] = []
  for kind, (low, high) in intervals(list(first.columns)).items():
    read = np.stack([reading(t[low], t[high]) for t in tables.values()])
    names = ESTIMATES.get(kind, ESTIMATE)
    estimate = next((c for c in names if c in first.columns), None)
    for i in np.flatnonzero((read != read[0]).any(axis=0)):
      row = first.iloc[i]
      out: dict[str, object] = {
        "table": name,
        "interval": kind,
        "comparison": "; ".join(f"{c}={row[c]}" for c in text),
        "estimate": None if estimate is None else row[estimate],
      }
      for label, table in tables.items():
        out[f"low_{label}"] = table[low].iloc[i]
        out[f"high_{label}"] = table[high].iloc[i]
      rows.append(out)
  return rows


def compare(
  summaries: Mapping[str, Path], *, tolerance: float, every_row: bool
) -> pd.DataFrame:
  """Check every table with an interval and list the readings that differ.

  Parameters
  ----------
  summaries : mapping of str to pathlib.Path
      The folders, by label.
  tolerance : float
      The largest difference allowed outside the bootstrap.
  every_row : bool
      Also compare the rows without an interval.

  Returns
  -------
  pandas.DataFrame
      The output, with its header alone if nothing differs.
  """
  labels = list(summaries)
  root = summaries[labels[0]]
  rows: list[dict[str, object]] = []
  read = 0
  for path in sorted(root.rglob("*.csv")):
    name = path.relative_to(root).as_posix()
    ends = intervals(list(pd.read_csv(path, nrows=0).columns))
    if not ends or path.name == "boot_seeds.csv":
      continue
    tables = {
      label: pd.read_csv(folder / name, float_precision="round_trip")
      for label, folder in summaries.items()
    }
    first = tables[labels[0]]
    lows = [low for low, _ in ends.values()]
    moving = {c for pair in ends.values() for c in pair}
    moving |= {c for c in first.columns if re.fullmatch(r"se(_.*)?|source", c)}
    fixed = [
      (t if every_row else t[t[lows].notna().any(axis=1)]).drop(
        columns=list(moving)
      )
      for t in tables.values()
    ]
    gap = max(difference(name, fixed[0], t, tolerance) for t in fixed[1:])
    for low in lows:
      if any(
        (t[low].isna().to_numpy() != first[low].isna().to_numpy()).any()
        for t in tables.values()
      ):
        raise ValueError(f"{name} must have the same blanks in {low}")
    found = differing(name, tables)
    rows += found
    read += sum(int(first[low].notna().sum()) for low in lows)
    print(
      f"{name}: largest difference outside the intervals {gap:.3g}; "
      f"{len(found)} readings differ"
    )
  print(f"{read} intervals read, {len(rows)} readings differ")
  columns = ["table", "interval", "comparison", "estimate"]
  columns += [f"{end}_{label}" for label in labels for end in ("low", "high")]
  return pd.DataFrame(rows, columns=columns)


def main(argv: Sequence[str] | None = None) -> int:
  """Compare the summaries and write the table of differing readings."""
  parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  parser.add_argument(
    "--summary",
    nargs="+",
    required=True,
    metavar="LABEL=FOLDER",
    help="two summaries or more, the first being the one the paper reads",
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--tolerance", type=float, default=1e-12)
  parser.add_argument(
    "--every-row",
    action="store_true",
    help="also compare the rows without an interval",
  )
  args = parser.parse_args(argv)
  summaries: dict[str, Path] = {}
  for item in args.summary:
    label, _, folder = item.partition("=")
    if not label or not Path(folder).is_dir() or label in summaries:
      parser.error(f"--summary must be LABEL=FOLDER, each once; got {item}")
    summaries[label] = Path(folder)
  if len(summaries) < 2:
    parser.error(f"--summary must name two folders or more; got {args.summary}")
  table = compare(summaries, tolerance=args.tolerance, every_row=args.every_row)
  table.to_csv(args.out, index=False)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
