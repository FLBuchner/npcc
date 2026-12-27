r"""The constant vine told S4-d's true structure: a reference, no estimator.

S4-d's truth is a simplified vine that does not move with the covariates.
This fits, in each of its cells, one simplified vine on the TRUE structure,
which no estimator knows, and everything else as the constant vine's members
are fitted (:func:`npcc.experiments.constant.fit_mixture`): the cell's stored
cross-fitted training transforms, the same candidate families, criterion and
clamp. There is no mixture. Its divergence says what a conditional estimator
loses to a well-specified constant copula fitted on the same transforms.

``fit`` writes it. ``--constant`` names the constant pass's folder and
``--run`` the run it was made from, whose cells hold ``copula_data.npz``.
Before anything of a cell is written, the same call on Dissmann's structure
must give the pair copulas the pass stored for its first member, and its log
ratios at every test point, bit for bit; otherwise the script stops. The truth
is drawn again from ``--config`` and ``--base-seed`` and checked as
``s4d_constant.py`` checks it. ``--out``, a new folder, gets per cell
``cells/<key>/scores`` (the arm ``constant-vine-true-structure``, at the full
test design), ``pointwise`` (its log ratios at every test point),
``members`` (the structure, as every cell's ``members`` stores one),
``constant_pairs`` and ``shared_pairs`` (every pair, fitted against true), and
``true_structure.json``: the inputs, the commit and the cells.

``table`` reads that folder and the ``units.csv`` of ``s4d_constant.py``, and
writes into ``--out``, beside it: ``true_structure_levels.csv``, the
reference's mean divergence and SE by ``d`` and metric beside those of the
arms it is read against; ``true_structure_paired.csv``, the reference less the
chain, ``chain-noz``, ``constant-vine`` and ``constant-vine-member-0``, paired
within a replicate (``constant-vine`` is a mixture of five vines and the
reference is one, so the row against member ``0``, one vine on Dissmann's
structure fitted by the same call, is the one that changes the structure alone; a
positive value says the other arm is the closer to the truth), in the columns
of ``paired.csv``; ``true_structure_units.csv``, its value in
each cell; ``true_structure_matrices.csv``, the structure in each cell; and
``true_structure_edges.csv``, its pair copulas against the true ones, in the
columns of ``edges.csv``.

Usage::

    python scripts/paper/s4d_true_structure.py fit \
      --constant ~/rx/npcc/results/constant-s4d-20261227 \
      --run ~/rx/npcc/results/s4d \
      --config configs/study_s4d.toml --base-seed 317 --out NEW
    python scripts/paper/s4d_true_structure.py table --fit NEW \
      --units summaries/s4d_constant/units.csv --out summaries/s4d_constant
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from s4d_constant import (
  MEMBER,
  NOZ,
  VERSUS,
  CellRead,
  any_table,
  finished_cells,
  paired,
  shared_pairs,
)

from npcc.experiments._study import code_provenance, write_table
from npcc.experiments.constant import (
  SELECTION_CRITERION,
  TreeVine,
  fit_mixture,
  structure_from_json,
  structure_json,
)
from npcc.experiments.study.constant import cell_transforms
from npcc.experiments.summary.simulation import describe, full_scores

#: The copula backend of the arm, whose decomposition is ``constant``.
BACKEND = "vine-true-structure"
#: The reference's name, as the summaries read it.
ARM = f"constant-{BACKEND}"
#: The arms it is read against.
AGAINST = (VERSUS, NOZ, "constant-vine", f"{MEMBER}0")
#: What tells one stored pair copula from another.
PAIR_COLUMNS = ("tree", "edge", "family", "rotation", "npars", "p1", "p2", "p3")


def log_ratios(read: CellRead, vine: TreeVine) -> dict[str, np.ndarray]:
  """A vine's log ratios to the truth at the test points, by metric."""
  return {
    "kl": vine.logpdf(read.u_fit) + read.margin_ratio,
    "copula_kl": vine.logpdf(read.u_true) - read.true_logs,
  }


def check_first_member(read: CellRead, vine: TreeVine) -> None:
  """Refuse a refit of the first member that is not the stored one."""
  key = read.cell.key
  columns = list(PAIR_COLUMNS)
  stored = read.pairs[read.pairs["member"] == 0]
  stored = stored.sort_values(["tree", "edge"])[columns]
  mine = vine.pairs()[columns]
  same = mine.reset_index(drop=True).equals(
    stored.reset_index(drop=True).astype(mine.dtypes.to_dict())
  )
  ratios = log_ratios(read, vine)
  gap = max(
    float(np.abs(ratios["kl"] - read.member_ratios(0, "log_ratio")).max()),
    float(
      np.abs(
        ratios["copula_kl"] - read.member_ratios(0, "copula_log_ratio")
      ).max()
    ),
  )
  if not same or gap != 0.0:
    raise SystemExit(
      f"the constant vine refitted on Dissmann's structure must be the "
      f"stored first member of cell {key}; got pair copulas "
      f"{'equal' if same else 'that differ'} and a log ratio {gap} away. Run "
      "it on the machine and environment of the constant pass."
    )


def cell_tables(read: CellRead, run: Path) -> dict[str, pd.DataFrame]:
  """The reference's tables of one cell, its Dissmann check passed."""
  cell = read.cell
  stored = cell_transforms(run / "cells" / cell.key)
  if not np.array_equal(stored.test, read.u_fit):
    raise SystemExit(
      f"--run must be the run --constant was made from; cell {cell.key}'s "
      "test transforms differ"
    )
  # The structure written is the one fitted, as the constant pass reads its
  # members' from their stored matrices.
  text = structure_json(read.truth.structure)
  structure = structure_from_json(text)
  first, true = (
    fit_mixture(stored.train, [s], criterion=SELECTION_CRITERION)[0]
    for s in (read.structures[0], structure)
  )
  check_first_member(read, first)
  ratios = log_ratios(read, true)
  arm = {"decomposition": "constant", "copula_backend": BACKEND}
  scores = pd.DataFrame(
    [
      {
        **cell.axes(),
        **arm,
        "k": 1,
        "metric": metric,
        "n_test": len(values),
        "value": -float(values.mean()),
        "se": float(values.std(ddof=1) / np.sqrt(len(values))),
      }
      for metric, values in ratios.items()
    ]
  )
  pointwise = pd.DataFrame(
    {
      "cell": cell.key,
      **arm,
      "member": 0,
      "test_index": np.arange(len(read.u_fit)),
      "log_ratio": ratios["kl"],
      "copula_log_ratio": ratios["copula_kl"],
    }
  )
  pairs = true.pairs().assign(cell=cell.key, member=0, **arm)
  shared = shared_pairs(read.truth, {0: structure}, pairs)
  members = pd.DataFrame(
    [{"cell": cell.key, **arm, "member": 0, "structure": text}]
  )
  return {
    "scores": scores,
    "pointwise": pointwise,
    "members": members,
    "constant_pairs": pairs,
    "shared_pairs": shared,
  }


def fit(args: argparse.Namespace) -> None:
  """Fit the reference in every cell of ``--constant``."""
  if args.out.exists():
    raise SystemExit(f"--out must be a new folder; got {args.out}")
  torch.set_num_threads(1)
  config, done = finished_cells(args.constant, args.config, args.base_seed)
  for folder, cell in done:
    read = CellRead(folder, config, cell, args.base_seed)
    dest = args.out / "cells" / cell.key
    tables = cell_tables(read, args.run)
    dest.mkdir(parents=True)
    for name, table in tables.items():
      write_table(table, dest / name, "parquet")
    (dest / "DONE").touch()
  record = {
    "constant": str(args.constant),
    "run": str(args.run),
    "criterion": SELECTION_CRITERION,
    "written": [cell.key for _, cell in done],
    "first_member_reproduced": len(done),
    "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    **code_provenance(),
  }
  text = json.dumps(record, indent=2)
  (args.out / "true_structure.json").write_text(text)
  print(
    f"{len(done)} cells: Dissmann's member reproduced bit for bit, the "
    f"reference on the true structure written to {args.out}"
  )


def table(args: argparse.Namespace) -> None:
  """Summarize a fitted folder beside the units of ``s4d_constant.py``."""
  target = args.out / "true_structure_levels.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a true_structure_levels.csv already; got {target}"
    )
  units = pd.read_csv(args.units)
  keys = units[["cell", "d", "rep"]].drop_duplicates()
  done = sorted(p.parent for p in (args.fit / "cells").glob("*/DONE"))
  if sorted(keys["cell"]) != [p.name for p in done]:
    raise SystemExit(
      f"--fit must hold the {len(keys)} cells of --units, finished; got "
      f"{len(done)} cells in {args.fit}"
    )
  scores = pd.concat([any_table(p, "scores") for p in done], ignore_index=True)
  mine = full_scores(scores)[["cell", "d", "rep", "arm", "metric", "value"]]
  if set(mine["arm"]) != {ARM}:
    raise SystemExit(
      f"--fit must hold the arm {ARM} alone; got {sorted(set(mine['arm']))}"
    )
  both = pd.concat([units, mine], ignore_index=True)
  kept = both[both["arm"].isin([ARM, *AGAINST])]
  edges = pd.concat(
    [any_table(p, "shared_pairs").assign(cell=p.name) for p in done],
    ignore_index=True,
  )
  edges = keys.merge(edges, on="cell").drop(columns="member")
  members = pd.concat([any_table(p, "members") for p in done])
  matrices = keys.merge(members[["cell", "structure"]], on="cell")
  order = ["d", "rep"]
  tables = {
    "levels": describe(kept, ["d", "metric", "arm"]),
    "paired": paired(both, [(ARM, versus) for versus in AGAINST]),
    "units": mine.sort_values(order, kind="stable"),
    "matrices": matrices.sort_values(order, kind="stable"),
    "edges": edges.sort_values(order, kind="stable"),
  }
  args.out.mkdir(parents=True, exist_ok=True)
  for name, frame in tables.items():
    frame.to_csv(args.out / f"true_structure_{name}.csv", index=False)
  print(f"{len(done)} cells read; tables written to {args.out}")


def main(argv: list[str] | None = None) -> int:
  """Fit the reference, or summarize it; print counts alone."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  modes = parser.add_subparsers(dest="mode", required=True)
  fitting = modes.add_parser("fit")
  fitting.add_argument("--constant", type=Path, required=True)
  fitting.add_argument("--run", type=Path, required=True)
  fitting.add_argument("--config", type=Path, required=True)
  fitting.add_argument("--base-seed", type=int, required=True)
  summing = modes.add_parser("table")
  summing.add_argument("--fit", type=Path, required=True)
  summing.add_argument("--units", type=Path, required=True)
  for mode, call in ((fitting, fit), (summing, table)):
    mode.add_argument("--out", type=Path, required=True)
    mode.set_defaults(call=call)
  args = parser.parse_args(argv)
  args.call(args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
