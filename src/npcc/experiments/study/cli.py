"""Command-line entry point: ``npcc-study --config study.toml --out out/``.

Loads a study from a TOML file, sweeps its cells, and writes the collected
tables, their summaries and an echo of the resolved configuration to the
output directory. Run-level flags are the other study commands':
``--resume`` reuses finished cells, and ``--shard I/K`` computes every K-th
cell only, so K processes -- one per GPU, each with its own
``CUDA_VISIBLE_DEVICES`` or ``--device`` -- can share one output directory;
the same command without ``--shard`` then collects the tables.

Two flags are this command's own. ``--reps`` computes only some replicates'
cells, so a study can be split between machines by replicate, and
``--list-cells`` prints the cells a command would compute, with their
positions for ``--shard``, and computes none.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import TYPE_CHECKING

from npcc.experiments._study import start, study_parser, write_tables
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import (
  resolve_cells,
  run_study,
  summarize_study,
)

if TYPE_CHECKING:
  from npcc.experiments.study.config import StudyConfig

logger = logging.getLogger("npcc.experiments")


def parse_reps(text: str) -> tuple[int, ...]:
  """Parse ``--reps``: replicates and inclusive ranges, comma-separated.

  Parameters
  ----------
  text : str
      Such as ``3-12`` or ``0-4,7``.

  Returns
  -------
  tuple of int
      The replicates, ascending, each once.

  Raises
  ------
  argparse.ArgumentTypeError
      If a part is not a whole number or an upward range.
  """
  reps: set[int] = set()
  for part in text.split(","):
    first, sep, last = part.strip().partition("-")
    if not first.isdigit() or (sep and not last.isdigit()):
      raise argparse.ArgumentTypeError(
        f"reps must be whole numbers or ranges such as 0-4,7; got {text!r}"
      )
    stop = int(last) if sep else int(first)
    if stop < int(first):
      raise argparse.ArgumentTypeError(
        f"reps ranges must run upward, such as 0-4; got {part.strip()!r}"
      )
    reps.update(range(int(first), stop + 1))
  return tuple(sorted(reps))


def list_cells(config: StudyConfig, args: argparse.Namespace) -> list[str]:
  """The lines ``--list-cells`` prints: the cells a command would compute.

  Parameters
  ----------
  config : StudyConfig
      The study.
  args : argparse.Namespace
      The parsed command line; its ``reps``, ``shard``, ``base_seed`` and
      ``out`` are read.

  Returns
  -------
  list of str
      One tab-separated line per cell, in the order they would run: the
      cell's position among the cells ``--reps`` keeps, which with that
      count ``K`` makes ``--reps ... --shard position/K`` compute that cell
      alone; its replicate; its key, the directory under ``out/cells``; and
      ``done`` or ``pending``, from that directory's ``DONE`` marker.
  """
  cells = resolve_cells(config, args.base_seed, reps=args.reps)
  lines: list[str] = []
  for position, cell in enumerate(cells):
    if args.shard is not None and position % args.shard[1] != args.shard[0]:
      continue
    done = (args.out / "cells" / cell.key / "DONE").exists()
    status = "done" if done else "pending"
    lines.append(f"{position}\t{cell.rep}\t{cell.key}\t{status}")
  return lines


def main(argv: list[str] | None = None) -> int:
  """Run a study from the command line.

  Parameters
  ----------
  argv : list of str, optional
      The arguments; ``None`` reads them from ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  parser = study_parser(
    "npcc-study",
    "Run an npcc simulation study: margins once per cell, every copula on "
    "them.",
  )
  parser.add_argument(
    "--reps",
    type=parse_reps,
    default=None,
    metavar="R",
    help=(
      "Compute only these replicates' cells, such as 0-4 or 5,7, and stop "
      "before aggregating, as --shard does; --shard then splits these cells "
      "alone. Parts of a study split by replicate share one --out once "
      "their cells are copied together."
    ),
  )
  parser.add_argument(
    "--list-cells",
    action="store_true",
    help=(
      "Print the cells this command would compute, after --reps and "
      "--shard, one per line: position for --shard, replicate, key, and "
      "done or pending in --out. Computes and writes nothing."
    ),
  )
  args = parser.parse_args(argv)
  config = load_study(args.config)
  if args.list_cells:
    for line in list_cells(config, args):
      print(line)
    return 0
  run = start(args)
  tables, wall = run_study(config, run, resume=args.resume, reps=args.reps)
  if run.shard is not None or args.reps is not None:
    logger.info(
      "Computed this part's cells; run again without --shard or --reps to "
      "write the tables"
    )
    return 0
  write_tables(tables, run.out, run.fmt)
  write_tables(
    summarize_study(tables, config, out=run.out, fmt=run.fmt), run.out, run.fmt
  )
  echo = {
    "study": config.echo(),
    "run": {
      "device": run.device or config.device,
      "workers": run.workers,
      "base_seed": run.base_seed,
      "format": run.fmt,
    },
    "wall_seconds": wall,
  }
  (run.out / "config.json").write_text(json.dumps(echo, indent=2))
  logger.info("Wrote the %s study's tables to %s", config.name, run.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
