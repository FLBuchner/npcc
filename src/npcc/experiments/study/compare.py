"""How closely two runs of one cell agree, member by member.

A study that reruns another's cells under another setting -- S4's K = 10
cells rerun S1's with five more members -- recomputes the members the two
share, from the same truth, training sample, margins and member seeds. Those
members' stored log ratios should then agree up to the GPU's rounding; a
larger gap means the two runs did not fit the same members, and the curve
over ``K`` built from either would not extend the other's.

``python -m npcc.experiments.study.compare BASE OTHER`` prints the
comparison of every cell both output directories have finished.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import pandas as pd

from npcc.experiments.study.runner import read_cell_tables

__all__ = ["main", "member_agreement"]

#: The stored log ratios compared, as the ``pointwise`` table names them.
_RATIOS: tuple[str, ...] = ("log_ratio", "copula_log_ratio")

#: The columns that name one member of one arm within a cell.
_MEMBER: list[str] = ["decomposition", "copula_backend", "member"]


def _finished(out: Path) -> set[str]:
  """The keys of the cells ``out`` holds finished: those with a DONE marker."""
  root = out / "cells"
  if not root.is_dir():
    return set()
  return {p.name for p in root.iterdir() if (p / "DONE").exists()}


def member_agreement(
  base: Path,
  other: Path,
  *,
  base_fmt: str = "parquet",
  other_fmt: str = "parquet",
) -> pd.DataFrame:
  """The largest gap between two runs' log ratios, per cell and arm.

  Every cell finished in both output directories is compared on the members
  both store -- an arm's members ``0, ..., k - 1`` in each, so the shorter
  run's -- at every test point.

  Parameters
  ----------
  base : pathlib.Path
      The output directory of the run compared with, such as S1's.
  other : pathlib.Path
      The output directory of the rerun.
  base_fmt : str, default="parquet"
      ``base``'s table format.
  other_fmt : str, default="parquet"
      ``other``'s table format.

  Returns
  -------
  pandas.DataFrame
      One row per cell and arm both runs fitted: ``cell``,
      ``decomposition``, ``copula_backend``, ``members`` (how many are
      compared), ``points``, and ``max_abs_log_ratio`` and
      ``max_abs_copula_log_ratio``, the largest absolute difference of the
      joint and of the copula's log ratio over those members and points.

  Raises
  ------
  ValueError
      If a shared member stores different test points in the two runs, so
      the runs did not use one test design.
  """
  rows: list[dict[str, object]] = []
  for key in sorted(_finished(base) & _finished(other)):
    ours = read_cell_tables(base, key, base_fmt)["pointwise"]
    theirs = read_cell_tables(other, key, other_fmt)["pointwise"]
    joined = ours.merge(
      theirs,
      on=[*_MEMBER, "test_index"],
      how="inner",
      suffixes=("_base", "_other"),
    )
    for arm, frame in joined.groupby(_MEMBER[:2], sort=True):
      decomposition, copula_backend = cast("tuple[str, str]", arm)
      members = frame["member"].nunique()
      want = len(frame) // members if members else 0
      sizes = frame.groupby("member").size()
      if (sizes != want).any():
        raise ValueError(
          f"member_agreement: every shared member of {key} must store the "
          f"same test points in both runs; got {sizes.to_dict()} points per "
          f"member for the {decomposition} arm"
        )
      row: dict[str, object] = {
        "cell": key,
        "decomposition": decomposition,
        "copula_backend": copula_backend,
        "members": int(members),
        "points": int(want),
      }
      for ratio in _RATIOS:
        gap = (frame[f"{ratio}_base"] - frame[f"{ratio}_other"]).abs()
        row[f"max_abs_{ratio}"] = float(gap.max())
      rows.append(row)
  return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
  """Print :func:`member_agreement` of two output directories.

  Parameters
  ----------
  argv : list of str, optional
      The arguments; ``None`` reads them from ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.study.compare",
    description=(
      "Compare the members two study runs share, cell by cell: the largest "
      "absolute gap between their stored log ratios."
    ),
  )
  parser.add_argument("base", type=Path, help="The run compared with.")
  parser.add_argument("other", type=Path, help="The rerun.")
  parser.add_argument(
    "--format",
    choices=("parquet", "csv"),
    default="parquet",
    help="Both runs' table format.",
  )
  args = parser.parse_args(argv)
  table = member_agreement(
    args.base, args.other, base_fmt=args.format, other_fmt=args.format
  )
  if table.empty:
    print("no cell is finished in both runs")
    return 0
  with pd.option_context("display.width", 200, "display.max_rows", None):
    print(table.to_string(index=False))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
