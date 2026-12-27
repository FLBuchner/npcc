"""Whether S4's simplified vines stand on the structures of S1's vines.

S4's simplified-vine run (``configs/study_s4_svine.toml``) reruns S1's
TabPFN cells at d = 10, n = 1000 on both vine processes, under S1's keys and
seeds, and fits the vine whose pairs beyond the first tree condition on the
covariates alone. Table S4-c pairs it with S1's vine, which the supplement
describes as fitted "on the same structures". Both runs select or draw
their structures themselves, on margins each fitted in its own process, so
this script reads the structures both stored and compares them.

For every cell finished in ``--s4`` (``$R/s4-svine``) it reads the
``members`` table of that cell and of S1's copy of it, chosen as
``npcc-summary`` chooses: ``--s1`` names S1's folders and ``--supersede
OLD=NEW`` says which copy is read where two hold a key
(:func:`npcc.experiments.summary.collect.collect`). It compares the
``structure`` column (the member's R-vine matrix, as JSON) of the S4 arm
``--s4-arm`` (``svine-folds10``) with that of the S1 arm ``--s1-arm``
(``vine-folds10``, the vine Table S4-c reads) member by member, the members
themselves included: a member stored by one run alone does not agree.

Two tables are written into ``--out``; an existing one is never replaced.

- ``structures.csv``: one row per compared cell and member, ``cell``,
  ``dgp``, ``rep``, ``member``, both arms and sources, ``agree``, and the
  cell's ``agreeing`` and ``members`` counts. A cell of ``--s4`` that no
  ``--s1`` folder holds is refused, since it would leave a pair uncompared.
  Each cell's count and the total are printed.
- ``table_s4c_same_structures.csv``: Table S4-c, written by
  :func:`npcc.experiments.summary.simulation.s4_tables` as ``npcc-summary
  s4`` writes it, on the cells whose members all agree. The simplified run
  is read as part ``svine`` and S1's folders as part ``s1``, with S4's
  adopted trainings (``--adopt s1:vine-folds10 --adopt s1:20=vine-folds20
  --adopt svine:svine-folds10``) and the ``--supersede`` pairs; S4's other
  parts (``k``, ``pit``, ``pit5``) enter no entry of Table S4-c and are not
  read. Every cell with a member that differs is left out of the
  simplified run's part, and so out of its pairs. Nothing of it is printed.

Usage::

    python scripts/paper/s4_svine_structures.py --s4 $R/s4-svine \\
      --s1 $R/s1 --s1 $R/s1-folds10-rerun --s1 $R/s1-vm2 \\
      --s1 $R/s1-vm2moved-nori-d10 --s1 $R/s1-vm2-folds10-rerun \\
      --supersede $R/s1=$R/s1-folds10-rerun \\
      --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \\
      --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun \\
      --out summaries/s4_svine_structures_2026-12-27
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd

from npcc.experiments.summary.collect import (
  STUDY_TABLES,
  Adopted,
  Collected,
  collect,
)
from npcc.experiments.summary.simulation import s4_tables

#: The parts of :func:`collect`'s input, S1's folders and S4's, as
#: ``npcc-summary s4`` labels them.
S1, S4 = "s1", "svine"
#: The trainings ``npcc-summary s4`` adopts in these two parts.
ADOPT = (
  Adopted("vine-folds10", part=S1),
  Adopted("vine-folds20", d=20, part=S1),
  Adopted("svine-folds10", part=S4),
)
STRUCTURES, TABLE = "structures.csv", "table_s4c_same_structures.csv"
COLUMNS = [
  "cell",
  "dgp",
  "rep",
  "member",
  "s4_arm",
  "s1_arm",
  "s4_source",
  "s1_source",
  "agree",
  "agreeing",
  "members",
]


def structures(
  members: pd.DataFrame, part: str, arm: str
) -> dict[str, dict[int, object]]:
  """Each cell's stored structures of ``arm`` in ``part``, by member.

  A structure is parsed from its JSON, so two matrices agree when their
  entries do, however the JSON was spaced.
  """
  rows = members[
    (members["part"] == part)
    & (members["decomposition"].astype(str) == arm)
    & members["structure"].notna()
  ]
  return {
    str(cell): {
      int(m): json.loads(s)
      for m, s in zip(group["member"], group["structure"], strict=True)
    }
    for cell, group in rows.groupby("cell")
  }


def compare(
  s4: Path,
  s1: list[Path],
  supersede: list[tuple[Path, Path]],
  s4_arm: str = "svine-folds10",
  s1_arm: str = "vine-folds10",
) -> pd.DataFrame:
  """One row per S4 cell and member: whether S1's copy stores its structure.

  Parameters
  ----------
  s4 : pathlib.Path
      S4's simplified-vine output folder.
  s1 : list of pathlib.Path
      S1's output folders.
  supersede : list of (pathlib.Path, pathlib.Path)
      Pairs ``(old, new)`` of S1's folders: a key finished in both is read
      from ``new``.
  s4_arm, s1_arm : str
      The arms whose structures are compared.

  Returns
  -------
  pandas.DataFrame
      The rows of ``structures.csv``, in :data:`COLUMNS`.
  """
  collected = collect(
    [*s1, s4],
    tables=("cells", "members"),
    labels=[S1] * len(s1) + [S4],
    arms=(s4_arm, s1_arm),
    supersede=supersede,
  )
  members = collected.tables["members"]
  if members.empty:
    raise SystemExit(f"--s4 must hold finished cells; got none in {s4}")
  ours, theirs = (
    structures(members, S4, s4_arm),
    structures(members, S1, s1_arm),
  )
  if not ours:
    raise SystemExit(
      f"--s4-arm must name an arm of --s4 with stored structures; got none "
      f"for {s4_arm} in {s4}"
    )
  unheld = sorted(set(ours) - set(theirs))
  if unheld:
    raise SystemExit(
      f"--s1 must hold {s1_arm} for every cell of --s4; got none for {unheld}"
    )
  sources = collected.sources.set_index(["cell", "part"])["source"]
  cells = collected.tables["cells"]
  axes = cells[cells["part"] == S4].set_index("cell")
  rows = []
  for cell in sorted(ours):
    a, b = ours[cell], theirs[cell]
    agree = {m: m in a and m in b and a[m] == b[m] for m in sorted({*a, *b})}
    for m, same in agree.items():
      rows.append(
        {
          "cell": cell,
          "dgp": axes.loc[cell, "dgp"],
          "rep": int(axes.loc[cell, "rep"]),
          "member": m,
          "s4_arm": s4_arm,
          "s1_arm": s1_arm,
          "s4_source": str(sources[cell, S4]),
          "s1_source": str(sources[cell, S1]),
          "agree": same,
          "agreeing": sum(agree.values()),
          "members": len(agree),
        }
      )
  return pd.DataFrame(rows, columns=COLUMNS)


def agreeing_cells(table: pd.DataFrame) -> set[str]:
  """The cells of ``structures.csv`` whose members all agree."""
  agree = table.groupby("cell")["agree"].all()
  return {str(cell) for cell in agree[agree].index}


def keep_cells(
  collected: Collected, part: str, keys: Collection[str]
) -> Collected:
  """``collected`` with the cells of ``part`` limited to ``keys``.

  Every other part keeps all its cells. The cells left out are dropped from
  each table and from the sources, so nothing read later through a cell's
  folder reaches them either.
  """
  wanted = set(keys)

  def kept(frame: pd.DataFrame) -> pd.DataFrame:
    if (
      frame.empty or "cell" not in frame.columns or "part" not in frame.columns
    ):
      return frame
    out = (frame["part"] == part) & ~frame["cell"].isin(wanted)
    return cast("pd.DataFrame", frame[~out]).reset_index(drop=True)

  return replace(
    collected,
    tables={name: kept(frame) for name, frame in collected.tables.items()},
    sources=kept(collected.sources),
    superseded=kept(collected.superseded),
  )


def same_structures_table(
  s4: Path,
  s1: list[Path],
  supersede: list[tuple[Path, Path]],
  keys: Collection[str],
) -> pd.DataFrame:
  """Table S4-c on the simplified run's cells ``keys`` alone.

  Parameters
  ----------
  s4 : pathlib.Path
      S4's simplified-vine output folder.
  s1 : list of pathlib.Path
      S1's output folders.
  supersede : list of (pathlib.Path, pathlib.Path)
      Pairs ``(old, new)`` of S1's folders.
  keys : collection of str
      The simplified run's cells to keep.

  Returns
  -------
  pandas.DataFrame
      ``table_s4c`` of :func:`npcc.experiments.summary.simulation.s4_tables`
      on those cells and S1's copies of them.
  """
  collected = collect(
    [*s1, s4],
    STUDY_TABLES,
    labels=[S1] * len(s1) + [S4],
    supersede=supersede,
    adopt=ADOPT,
  )
  tables = s4_tables(keep_cells(collected, S4, keys))
  # No cell agreeing leaves the part empty, and the summary no Table S4-c.
  return tables.get("table_s4c", pd.DataFrame())


def main(argv: list[str] | None = None) -> int:
  """Write ``structures.csv`` and ``table_s4c_same_structures.csv``."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--s4", type=Path, required=True)
  parser.add_argument("--s1", type=Path, action="append", required=True)
  parser.add_argument("--supersede", action="append", default=[])
  parser.add_argument("--s4-arm", default="svine-folds10")
  parser.add_argument("--s1-arm", default="vine-folds10")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  for name in (STRUCTURES, TABLE):
    if (args.out / name).exists():
      raise SystemExit(
        f"--out must not hold a {name} already; got {args.out / name}. "
        "Write into a new folder."
      )
  pairs = []
  for pair in args.supersede:
    old, sep, new = pair.partition("=")
    if not sep or not old or not new:
      raise SystemExit(f"--supersede must read OLD=NEW; got {pair}")
    pairs.append((Path(old), Path(new)))
  table = compare(args.s4, args.s1, pairs, args.s4_arm, args.s1_arm)
  keys = agreeing_cells(table)
  s4c = same_structures_table(args.s4, args.s1, pairs, keys)
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(args.out / STRUCTURES, index=False)
  s4c.to_csv(args.out / TABLE, index=False)
  per_cell = table.drop_duplicates("cell")[
    ["dgp", "rep", "agreeing", "members"]
  ]
  print(per_cell.to_string(index=False))
  agreeing = int(table["agree"].sum())
  print(f"{agreeing} of {len(table)} members agree, in {len(per_cell)} cells")
  print(f"wrote {args.out / TABLE} on the {len(keys)} cells that agree")
  return 0


if __name__ == "__main__":
  sys.exit(main())
