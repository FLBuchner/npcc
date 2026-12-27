"""A1's mean joint log score of every arm, per station and context length.

The final job (``job.sbatch``) writes the per-issue log scores of the cells
(``collect/log_scores``, read through the one-direction pass when it was
given one) and of the constant copulas (``constant/constant_log_scores``),
and passes through the station means of differences and of the constant
copulas alone. This script writes the station means of the arms themselves,
for the station figure: ``a1_added_after_l365_station_nll.csv``, in the
layout of ``a1_added_after_l365_constant_station_scores.csv`` (``score =
joint_nll``), with the summary's own aggregation
(:func:`npcc.experiments.summary.application.station_means`).

Arms (:data:`ARMS`): ``recal``, ``independence``, ``chain-mixture``,
``vine-mixture`` (the one-direction vine; a context length the pass did not
cover has no row of it), ``vine-mixture-averaged``, ``constant-vine`` and
``constant-gaussian``.

Before writing, two checks, each to :data:`TOLERANCE`, which stop the script
naming the first entry off (and print no score):

- the differences of its station means reproduce ``a1/a1_station_recal.csv``
  for every pair of arms it holds both of;
- its constant copulas' rows reproduce the ``joint_nll`` rows of
  ``a1/a1_added_after_l365_constant_station_scores.csv``.

Each must cover every station and ``L`` of the table it is held to. Only
``pass`` and the largest absolute difference are printed. An existing
output is never replaced.

Usage::

    python scripts/paper/a1_additions/station_nll.py \\
      --final $R/a1-final-20261227 --out <new folder>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from npcc.experiments.summary.application import station_means

#: The arms of the table; the constant copulas come from the constant stage.
CELL_ARMS = (
  "recal",
  "independence",
  "chain-mixture",
  "vine-mixture",
  "vine-mixture-averaged",
)
CONSTANT_ARMS = ("constant-vine", "constant-gaussian")
ARMS = (*CELL_ARMS, *CONSTANT_ARMS)
#: The largest absolute gap either check accepts.
TOLERANCE = 1e-12
#: The output's name, beside the A1 summary's tables.
NAME = "a1_added_after_l365_station_nll.csv"
COLUMNS = [
  "added_after_l365",
  "station",
  "context_length",
  "arm",
  "score",
  "value",
  "source",
]
KEY = ["station", "context_length", "arm"]


def station_nll(final: Path) -> pd.DataFrame:
  """The station means of :data:`ARMS`' joint log score.

  Parameters
  ----------
  final : pathlib.Path
      The final job's output folder, holding ``collect/log_scores.csv`` and
      ``constant/constant_log_scores.csv``.

  Returns
  -------
  pandas.DataFrame
      One row per station, ``L`` and arm, in :data:`COLUMNS`; ``source``
      names the folder of the per-issue table the row averages.
  """
  parts = []
  for folder, name, arms in (
    ("collect", "log_scores.csv", CELL_ARMS),
    ("constant", "constant_log_scores.csv", CONSTANT_ARMS),
  ):
    logs = pd.read_csv(final / folder / name)
    if logs.duplicated(["station", "context_length", "issue", "arm"]).any():
      raise SystemExit(f"{final / folder / name} must hold each case once")
    means = station_means(logs[logs["arm"].isin(arms)], ["joint_nll"])
    parts.append(means.assign(source=str(final / folder)))
  table = pd.concat(parts, ignore_index=True)
  table.insert(0, "added_after_l365", True)
  order = {arm: i for i, arm in enumerate(ARMS)}
  table = table.sort_values(
    ["context_length", "arm", "station"],
    key=lambda c: c.map(order) if c.name == "arm" else c,
  )
  return table[COLUMNS].reset_index(drop=True)


def _gap(name: str, mine: pd.Series, held: pd.Series) -> float:
  """The largest gap of ``mine`` from ``held`` over ``held``'s entries."""
  missing = held.index.difference(mine.index)
  if len(missing):
    raise SystemExit(
      f"{name}: the station table must cover every entry; got "
      f"{len(missing)} missing, such as {missing[0]}"
    )
  gap = (mine.reindex(held.index) - held).abs()
  if not np.isfinite(gap.to_numpy()).all():
    raise SystemExit(f"{name}: a gap is not finite, at {gap.isna().idxmax()}")
  if (gap > TOLERANCE).any():
    raise SystemExit(
      f"{name} must be reproduced within {TOLERANCE}; got {gap.max():.3g} "
      f"at {gap.idxmax()}"
    )
  return float(gap.max())


def check(table: pd.DataFrame, a1: Path) -> dict[str, float]:
  """Hold ``table`` to the A1 summary's station tables in ``a1``.

  Parameters
  ----------
  table : pandas.DataFrame
      :func:`station_nll`'s table.
  a1 : pathlib.Path
      The A1 summary's folder, holding ``a1_station_recal.csv`` and
      ``a1_added_after_l365_constant_station_scores.csv``.

  Returns
  -------
  dict of str to float
      Per check, the largest absolute gap.

  Raises
  ------
  SystemExit
      If an entry is missing or off by more than :data:`TOLERANCE`, or a
      check would compare nothing.
  """
  value = table.set_index(KEY)["value"]
  recal = pd.read_csv(a1 / "a1_station_recal.csv")
  held = recal[recal["minuend"].isin(ARMS) & recal["subtrahend"].isin(ARMS)]
  if held.empty:
    raise SystemExit("a1_station_recal.csv holds no pair of the table's arms")
  index = ["station", "context_length", "minuend", "subtrahend"]
  minuend = value.reindex(
    pd.MultiIndex.from_frame(held[["station", "context_length", "minuend"]])
  ).to_numpy()
  subtrahend = value.reindex(
    pd.MultiIndex.from_frame(held[["station", "context_length", "subtrahend"]])
  ).to_numpy()
  mine = pd.Series(
    minuend - subtrahend, index=pd.MultiIndex.from_frame(held[index])
  )
  gaps = {
    "a1_station_recal": _gap(
      "a1_station_recal.csv", mine.dropna(), held.set_index(index)["diff"]
    )
  }
  constant = pd.read_csv(a1 / "a1_added_after_l365_constant_station_scores.csv")
  constant = constant[
    (constant["score"] == "joint_nll") & constant["arm"].isin(CONSTANT_ARMS)
  ]
  if constant.empty:
    raise SystemExit("the constant station scores hold no constant arm")
  gaps["a1_added_after_l365_constant_station_scores"] = _gap(
    "a1_added_after_l365_constant_station_scores.csv",
    value,
    constant.set_index(KEY)["value"],
  )
  return gaps


def main(argv: list[str] | None = None) -> int:
  """Write the station table into ``--out`` after both checks pass."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--final", type=Path, required=True)
  parser.add_argument(
    "--a1",
    type=Path,
    help="the A1 summary's folder; default: FINAL/a1",
  )
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  path = args.out / NAME
  if path.exists():
    raise SystemExit(f"--out must not hold {NAME} already; got {path}")
  table = station_nll(args.final)
  gaps = check(table, args.a1 or args.final / "a1")
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(path, index=False)
  for name, gap in gaps.items():
    print(f"{name}: pass, max abs diff {gap:.3g}")
  print(f"wrote {len(table)} rows to {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
