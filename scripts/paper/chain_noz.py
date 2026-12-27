r"""The chain without covariates less the chain, paired, as Table S1-d reads.

``chain-noz`` is the cell's chain with the covariates left out of its
factors alone: the same orders, seeds and transforms. It is added to
finished cells with ``npcc-study --add-arm chain:noz --into <NEW>``, so
each ``--into`` folder holds that arm alone, and its ``manifest.json``
names the root it was added from, which holds the cell's chain. Every cell
finished (``DONE``) in an ``--into`` folder is paired with the chain of the
same key in that root; a cell the root has not finished, or whose two arms
were drawn in other orders, is refused.

It writes ``chain_noz.csv`` into ``--out``, a folder that must not hold
one: by DGP, ``d``, ``n``, margin backend and metric (``kl``, the joint
divergence, and ``copula_kl``, the copula's alone at the true transforms),
the mean over replicates of ``chain-noz``'s divergence less the chain's,
then pooled over ``n`` and the DGPs by ``d`` (``dgp = n = all``), then over
``d`` as well (:func:`~npcc.experiments.summary.simulation.paired_arm_table`).
A positive value says the covariates help the chain. ``cells.csv`` lists
each cell paired and the root its chain was read from. Only counts are
printed, so the table of a study not yet read can be written unseen.

Usage::

    python scripts/paper/chain_noz.py --into $R/chain-noz-s1-20261227/s1 \
      --into $R/chain-noz-s1-20261227/s1-vm2 --out summaries/s1_chain_noz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from npcc.experiments.summary.simulation import full_scores, paired_arm_table

#: The arm read, and the arm it is read against.
ARM, VERSUS = "chain-noz", "chain"


def read_table(cell: Path, name: str) -> pd.DataFrame:
  """A cell's table, parquet or CSV; empty where it holds neither."""
  if (cell / f"{name}.parquet").exists():
    return pd.read_parquet(cell / f"{name}.parquet")
  if (cell / f"{name}.csv").exists():
    return pd.read_csv(cell / f"{name}.csv")
  return pd.DataFrame()


def source_of(into: Path) -> Path:
  """The root an ``--into`` folder's arms were added from."""
  manifest = into / "manifest.json"
  if not manifest.exists():
    raise SystemExit(
      f"--into must name a folder written by npcc-study --into, holding "
      f"manifest.json; got {into}"
    )
  return Path(json.loads(manifest.read_text())["source"])


def orders(members: pd.DataFrame, label: str) -> dict[str, list[str]]:
  """Each copula backend's member orders of the arm ``label``, in order."""
  mine = members[members["decomposition"] == label].sort_values("member")
  return {
    str(backend): frame["order"].astype(str).tolist()
    for backend, frame in mine.groupby("copula_backend", sort=True)
  }


def pair_cell(added: Path, stored: Path) -> pd.DataFrame:
  """Both arms' ``scores`` rows of one cell, the chain's from ``stored``."""
  if not (stored / "DONE").exists():
    raise SystemExit(
      f"the chain of {added.name} must be finished in its source root; "
      f"got no DONE in {stored}"
    )
  noz = orders(read_table(added, "members"), ARM)
  chain = orders(read_table(stored, "members"), VERSUS)
  if not noz or noz != {b: chain.get(b) for b in noz}:
    raise SystemExit(
      f"{ARM} of cell {added.name} must draw the chain's orders; got "
      f"{noz} against {chain}"
    )
  mine = read_table(added, "scores")
  theirs = read_table(stored, "scores")
  frame = pd.concat(
    [
      mine[mine["decomposition"] == ARM],
      theirs[
        (theirs["decomposition"] == VERSUS)
        & theirs["copula_backend"].isin(list(noz))
      ],
    ],
    ignore_index=True,
  )
  return frame


def collect(intos: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Both arms' scores over every ``--into`` folder, and the cells paired."""
  frames: list[pd.DataFrame] = []
  cells: list[dict[str, str]] = []
  for into in intos:
    source = source_of(into)
    for added in sorted((into / "cells").glob("*")):
      if not (added / "DONE").exists():
        continue
      if added.name in {c["cell"] for c in cells}:
        raise SystemExit(
          f"cell {added.name} must be in one --into folder; got another copy "
          f"in {into}"
        )
      frames.append(pair_cell(added, source / "cells" / added.name))
      cells.append(
        {"cell": added.name, "into": str(into), "source": str(source)}
      )
  if not frames:
    raise SystemExit("--into must hold a finished cell; got none")
  return pd.concat(frames, ignore_index=True), pd.DataFrame(cells)


def main(argv: list[str] | None = None) -> int:
  """Write ``chain_noz.csv`` and ``cells.csv`` into ``--out``; print counts."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--into", type=Path, action="append", required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  target = args.out / "chain_noz.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a chain_noz.csv already; got {target}. Write "
      "into a new folder."
    )
  scores, cells = collect(args.into)
  table = paired_arm_table(full_scores(scores), ARM, VERSUS)
  entries = table[table["dgp"] != "all"]
  if entries.empty:
    raise SystemExit("--into must hold a cell whose chain-noz pairs; got none")
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(target, index=False)
  cells.to_csv(args.out / "cells.csv", index=False)
  print(
    f"{len(cells)} cells paired; {len(entries)} entries of "
    f"{int(entries['units'].min())} to {int(entries['units'].max())} "
    f"replicates; written to {target}"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
