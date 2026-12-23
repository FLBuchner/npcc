"""Command-line entry point: ``npcc-summary STUDY --in DIR ... --out OUT``.

Reads the finished cells of one study from its output directories, which
it never writes to, and writes the study's tables and figure inputs as CSV
files to ``OUT``, with the sanity checks of a simulation study, the progress
against the study's configurations where they are given, and a
``manifest.json`` naming the inputs. It runs on a CPU and on a partial set
of cells, and every entry says how many units it holds, so it can be run as
often as cells finish.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast

import pandas as pd

from npcc.experiments._study import code_provenance
from npcc.experiments.study.config import load_study
from npcc.experiments.summary.application import A1_TABLES, a1_tables
from npcc.experiments.summary.collect import STUDY_TABLES, Collected, collect
from npcc.experiments.summary.sanity import CHECK_AXES, check_cells
from npcc.experiments.summary.simulation import (
  cell_costs,
  s1_tables,
  s2_tables,
  s3_tables,
  s4_tables,
  s5_tables,
)

__all__ = ["BUILDERS", "main", "progress"]

logger = logging.getLogger("npcc.experiments")

#: Each study's table builder.
BUILDERS: dict[str, Callable[[Collected], dict[str, pd.DataFrame]]] = {
  "s1": s1_tables,
  "s2": s2_tables,
  "s3": s3_tables,
  "s4": s4_tables,
  "s5": s5_tables,
  "a1": a1_tables,
}


def progress(collected: Collected, configs: Sequence[Path]) -> pd.DataFrame:
  """Replicates finished against replicates configured, per cell.

  Parameters
  ----------
  collected : Collected
      The finished cells.
  configs : sequence of pathlib.Path
      Study configurations whose cells, together, are the study's.

  Returns
  -------
  pandas.DataFrame
      One row per cell of the checks' axes: ``expected`` and ``done``
      replicates.
  """
  expected = pd.DataFrame(
    [
      {k: v for k, v in cell.axes().items() if k != "cell"}
      for path in configs
      for cell in load_study(path).cells()
    ]
  ).drop_duplicates()
  if expected.empty:
    return expected
  axes = [c for c in CHECK_AXES if c in expected.columns]
  wanted = expected.groupby(axes, dropna=False).size().rename("expected")
  cells = collected.tables.get("cells", pd.DataFrame())
  if cells.empty:
    done = pd.Series(0, index=wanted.index, name="done")
  else:
    finished = cells[cells["cell"].isin(collected.sources["cell"])]
    done = finished.groupby(axes, dropna=False).size().rename("done")
  table = pd.concat([wanted, done], axis=1).fillna(0).astype(int)
  return cast("pd.DataFrame", table.reset_index())


def _projections(path: Path | None) -> pd.DataFrame | None:
  """Read a projections file, CSV or tab-separated by its suffix."""
  if path is None:
    return None
  return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def main(argv: list[str] | None = None) -> int:
  """Summarize a study's finished cells.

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
    prog="npcc-summary",
    description=(
      "Write a study's tables and figure inputs from its finished cells."
    ),
  )
  parser.add_argument("study", choices=sorted(BUILDERS))
  parser.add_argument(
    "--in",
    dest="inputs",
    type=Path,
    action="append",
    required=True,
    help=(
      "An output directory of the study, read only; repeat for the parts "
      "run elsewhere. A cell in two of them is read from the first."
    ),
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--config",
    dest="configs",
    type=Path,
    action="append",
    default=[],
    help="A study configuration, for progress.csv; repeat for its parts.",
  )
  parser.add_argument(
    "--projections",
    type=Path,
    default=None,
    help=(
      "Projected seconds per cell for the cost rule: a CSV or TSV with a "
      "seconds column and any of dgp, d, n and backend."
    ),
  )
  parser.add_argument("--format", dest="fmt", default="parquet")
  parser.add_argument(
    "--log-level",
    default="INFO",
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
  )
  args = parser.parse_args(argv)
  logging.basicConfig(
    level=args.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
  )
  inputs = [p.resolve() for p in args.inputs]
  if any(
    args.out.resolve() == p or p in args.out.resolve().parents for p in inputs
  ):
    parser.error("--out must lie outside every --in directory")
  application = args.study == "a1"
  collected = collect(
    inputs, A1_TABLES if application else STUDY_TABLES, args.fmt
  )
  logger.info(
    "%s: %d finished cells from %d directories",
    args.study,
    len(collected.sources),
    len(inputs),
  )
  tables = BUILDERS[args.study](collected)
  if not application:
    tables.update(check_cells(collected, _projections(args.projections)))
    tables["cells"] = cell_costs(collected)
    if args.configs:
      tables["progress"] = progress(collected, args.configs)
  args.out.mkdir(parents=True, exist_ok=True)
  for name, frame in tables.items():
    frame.to_csv(args.out / f"{name}.csv", index=False)
  manifest = {
    "study": args.study,
    "written": datetime.now().astimezone().isoformat(timespec="seconds"),
    "inputs": [str(p) for p in inputs],
    "configs": [str(p) for p in args.configs],
    "cells": len(collected.sources),
    "duplicates": collected.duplicates,
    "tables": sorted(tables),
    **code_provenance(),
  }
  (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
  logger.info("Wrote %d tables to %s", len(tables), args.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
