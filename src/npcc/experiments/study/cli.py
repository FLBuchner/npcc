"""Command-line entry point: ``npcc-study --config study.toml --out out/``.

Loads a study from a TOML file, sweeps its cells, and writes the collected
tables, their summaries and an echo of the resolved configuration to the
output directory. Run-level flags are the other study commands':
``--resume`` reuses finished cells, and ``--shard I/K`` computes every K-th
cell only, so K processes -- one per GPU, each with its own
``CUDA_VISIBLE_DEVICES`` or ``--device`` -- can share one output directory;
the same command without ``--shard`` then collects the tables.

Four flags are this command's own. ``--reps`` computes only some
replicates' cells, so a study can be split between machines by replicate,
and ``--list-cells`` prints the cells a command would compute, with their
positions for ``--shard``, and computes none.

``--skip-arms vine`` computes each cell without that decomposition's arm and
records it as pending in the cell's ``arms`` table; the cell is finished
otherwise, its other arms identical to a run without the flag's.
``--add-arm vine`` later fits the arm on every finished cell that lacks it,
on the cell's stored margins (:func:`~npcc.experiments.study.runner.add_arms`),
and ``--add-arm vine:<training>`` adds a variant beside it, labeled
``vine-<training>``. ``--add-arm vine:<training>:onedir`` adds the vine's
one-direction density, ``vine-<training>-onedir``: given with
``--add-arm vine:<training>``, both come from one fit; given alone on a cell
that holds the vine, the vine is rebuilt and written beside it as
``vine-<training>-refit``. ``--add-arm vine:<training>:orders`` adds the
mean over the vine's drawing orders of their one-direction densities,
``vine-<training>-orders``, the same way, and given with the onedir output
is read off the same fit. A ``--resume`` without ``--skip-arms`` adds every
pending arm the same way before computing the cells not yet finished.
A cell computed before arms could be added stored no margins, and
``--add-arm`` refuses it unless ``--refit-margins`` fits them again, within
``--refit-tolerance``. ``--into DIR`` writes the added arms into a new root
of the same cell keys and leaves ``--out`` as it is. None of these flags
enters the study's signature.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from npcc.experiments._study import (
  replace_text,
  start,
  study_parser,
  write_tables,
)
from npcc.experiments.study.config import DECOMPOSITIONS, load_study
from npcc.experiments.study.runner import (
  REFIT_TOLERANCE,
  add_arms,
  parse_arm,
  pending_arms,
  resolve_cells,
  run_study,
  summarize_study,
)

if TYPE_CHECKING:
  from npcc.experiments.study.config import StudyConfig
  from npcc.experiments.study.runner import ArmSpec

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


def _skip(text: str) -> tuple[str, ...]:
  """Parse ``--skip-arms``: decompositions, comma-separated."""
  names = tuple(part.strip() for part in text.split(","))
  unknown = [n for n in names if n not in DECOMPOSITIONS]
  if unknown:
    raise argparse.ArgumentTypeError(
      f"skip-arms must name decompositions among {list(DECOMPOSITIONS)}; "
      f"got {unknown}"
    )
  return names


def _arm(text: str) -> ArmSpec:
  """Parse ``--add-arm``: a decomposition, optionally ``:<training>``."""
  try:
    return parse_arm(text)
  except ValueError as error:
    raise argparse.ArgumentTypeError(str(error)) from error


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
      ``done`` or ``pending``, from that directory's ``DONE`` marker, or
      ``partial:<arms>`` for a finished cell whose arms, comma-separated,
      are pending.
  """
  cells = resolve_cells(config, args.base_seed, reps=args.reps)
  lines: list[str] = []
  for position, cell in enumerate(cells):
    if args.shard is not None and position % args.shard[1] != args.shard[0]:
      continue
    done = (args.out / "cells" / cell.key / "DONE").exists()
    status = "done" if done else "pending"
    waiting = pending_arms(args.out, cell.key, args.fmt) if done else []
    if waiting:
      status = "partial:" + ",".join(waiting)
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
  parser.add_argument(
    "--skip-arms",
    type=_skip,
    default=(),
    metavar="DECOMPOSITIONS",
    help=(
      "Fit no arm of these decompositions, such as vine or vine,svine, in "
      "the cells computed now, and record them as pending in each cell. "
      "With --resume, pending arms of these decompositions stay pending; "
      "a --resume without this flag adds them first. Every other arm is "
      "computed as without the flag."
    ),
  )
  parser.add_argument(
    "--add-arm",
    type=_arm,
    action="append",
    default=[],
    metavar="ARM",
    help=(
      "Add this arm, such as vine, vine:<training> or "
      "vine:<training>:onedir or vine:<training>:orders, to every finished "
      "cell that lacks it, and "
      "every arm a cell holds as pending, on the cell's stored margins; "
      "computes no other cell. Repeat for several; a vine and its onedir "
      "and orders outputs given together are fitted once. Run again with --resume and "
      "without this flag to write the tables."
    ),
  )
  parser.add_argument(
    "--refit-margins",
    action="store_true",
    help=(
      "With --add-arm: fit the margins again for a cell computed before "
      "arms could be added, which stored none, rather than refuse. The "
      "refit is checked against the stored margin log densities first."
    ),
  )
  parser.add_argument(
    "--into",
    type=Path,
    default=None,
    metavar="DIR",
    help=(
      "With --add-arm: write every cell's added arms into DIR/cells/<key>, "
      "a new root of the same keys, and nothing under --out. An arm is "
      "fitted unless DIR's folder holds it; one --out's cell holds already "
      "is fitted again and checked against it. Refit margins beyond the "
      "tolerance leave the cell out, with a REFUSED file, and go on."
    ),
  )
  parser.add_argument(
    "--refit-tolerance",
    type=float,
    default=REFIT_TOLERANCE,
    help=(
      "With --refit-margins: the largest change in the summed margin KL "
      f"refit margins may make; {REFIT_TOLERANCE} by default."
    ),
  )
  args = parser.parse_args(argv)
  if args.refit_margins and not args.add_arm:
    parser.error("--refit-margins applies to --add-arm alone")
  if args.into is not None and not args.add_arm:
    parser.error("--into applies to --add-arm alone")
  config = load_study(args.config)
  if args.list_cells:
    for line in list_cells(config, args):
      print(line)
    return 0
  run = start(args, record_in=args.into)
  if args.add_arm:
    added = add_arms(
      config,
      run,
      args.add_arm,
      skip=args.skip_arms,
      reps=args.reps,
      refit_margins=args.refit_margins,
      into=args.into,
      refit_tolerance=args.refit_tolerance,
    )
    logger.info(
      "Added %d arms; run again with --resume and without --add-arm to "
      "write the tables",
      added,
    )
    return 0
  tables, wall = run_study(
    config, run, resume=args.resume, reps=args.reps, skip=args.skip_arms
  )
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
      "skip_arms": list(args.skip_arms),
    },
    "wall_seconds": wall,
  }
  replace_text(run.out / "config.json", json.dumps(echo, indent=2))
  logger.info("Wrote the %s study's tables to %s", config.name, run.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
