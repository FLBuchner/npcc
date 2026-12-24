"""Command-line entry point: ``npcc-application <stage> --config app.toml``.

``fetch`` downloads and verifies the data; ``preflight`` checks every cell's
data and warm-up and fits nothing; ``run`` sweeps the cells
(:mod:`npcc.experiments.application.runner`) and, unless it runs one shard,
writes the collected tables, their summaries and an echo of the resolved
configuration to ``--out``. ``--backend`` replaces the configured backend,
``--stations`` and ``--context-lengths`` narrow the sweep.

``run --add-arm recal`` adds the recalibrated independence copula to every
finished cell of ``--out`` that lacks it, from the PITs the cell stored
(:func:`~npcc.experiments.application.runner.add_arms`), and computes no
other cell; ``--shard`` splits those cells too. The same command with
``--resume`` and without ``--add-arm`` then writes the tables, the added arm
among the others. The flag does not enter the run's signature.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from npcc.experiments._study import _shard, replace_text, start, write_tables
from npcc.experiments.application.config import load_config
from npcc.experiments.application.data import fetch_data
from npcc.experiments.application.runner import (
  ADDABLE,
  add_arms,
  preflight,
  run_application,
  summarize_timing,
)
from npcc.experiments.application.scores import summarize

logger = logging.getLogger("npcc.experiments")


def _ids(values: list[str] | None, name: str) -> tuple[int, ...] | None:
  """Integer ids from the command line, ``None`` for the configured ones."""
  if values is None:
    return None
  try:
    ids = tuple(int(v) for v in values)
  except ValueError as exc:
    raise argparse.ArgumentTypeError(
      f"{name} must be integers; got {values}"
    ) from exc
  if any(i < 0 for i in ids):
    raise argparse.ArgumentTypeError(f"{name} must be >= 0; got {list(ids)}")
  return ids


def build_parser() -> argparse.ArgumentParser:
  """The ``npcc-application`` argument parser.

  Returns
  -------
  argparse.ArgumentParser
      One subcommand per stage.
  """
  parser = argparse.ArgumentParser(
    prog="npcc-application",
    description="Run the weather application: daily one-step forecasts.",
  )
  stages = parser.add_subparsers(dest="stage", required=True)
  fetch = stages.add_parser("fetch", help="download and verify the data")
  check = stages.add_parser("preflight", help="check every cell's warm-up")
  run = stages.add_parser("run", help="fit and score every cell")
  for sub in (fetch, check, run):
    sub.add_argument(
      "--config", required=True, type=Path, help="The application TOML."
    )
    sub.add_argument(
      "--log-level",
      default="INFO",
      choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
  fetch.add_argument(
    "--verify-only",
    action="store_true",
    help="Check the files already in the data folder; download nothing.",
  )
  for sub in (check, run):
    sub.add_argument(
      "--backend",
      default=None,
      help="The one-step forecaster of every regression, over the config's.",
    )
    sub.add_argument(
      "--stations",
      nargs="+",
      default=None,
      help="Station ids, from the configured ones; all by default.",
    )
    sub.add_argument(
      "--context-lengths",
      nargs="+",
      default=None,
      help="Context lengths L, over the configured ones.",
    )
  run.add_argument("--out", required=True, type=Path, help="The run folder.")
  run.add_argument(
    "--device", default=None, help="The device, over the configuration's."
  )
  run.add_argument(
    "--workers",
    type=int,
    default=1,
    help="Cells run concurrently (threads).",
  )
  run.add_argument(
    "--shard",
    type=_shard,
    default=None,
    metavar="I/K",
    help=(
      "Compute only every K-th cell, from the I-th, and stop before the "
      "tables; the same command without --shard then collects them."
    ),
  )
  run.add_argument(
    "--resume",
    action="store_true",
    help="Reuse the finished cells in --out and run only the rest.",
  )
  run.add_argument(
    "--add-arm",
    action="append",
    default=[],
    choices=ADDABLE,
    metavar="ARM",
    help=(
      f"Add this arm, one of {', '.join(ADDABLE)}, to every finished cell "
      "of --out that lacks it, from the PITs the cell stored; computes no "
      "other cell. Run again with --resume and without this flag to write "
      "the tables."
    ),
  )
  run.add_argument(
    "--gpu-mem-fraction",
    type=float,
    default=None,
    help="Cap this process's CUDA memory to a fraction of total VRAM.",
  )
  run.add_argument(
    "--format",
    dest="fmt",
    default="parquet",
    choices=["csv", "parquet"],
    help="Output table format.",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  """Run one stage from the command line.

  Parameters
  ----------
  argv : list of str, optional
      The arguments; ``None`` reads them from ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  parser = build_parser()
  args = parser.parse_args(argv)
  cfg = load_config(args.config)
  if args.stage == "fetch":
    logging.basicConfig(level=args.log_level)
    try:
      digests = fetch_data(cfg.data_dir, verify_only=args.verify_only)
    except (OSError, RuntimeError, ValueError) as exc:
      print(f"npcc-application fetch: {exc}", file=sys.stderr)
      return 1
    for name, digest in digests.items():
      print(f"{cfg.data_dir / name}: sha256 {digest} (verified)")
    return 0
  try:
    stations = _ids(args.stations, "stations")
    lengths = _ids(args.context_lengths, "context lengths")
  except argparse.ArgumentTypeError as exc:
    parser.error(str(exc))
  if args.backend is not None:
    cfg = cfg.with_backend(args.backend)
  if lengths is not None:
    cfg = cfg.with_context_lengths(lengths)
  if args.stage == "preflight":
    logging.basicConfig(level=args.log_level)
    for line in preflight(cfg, stations):
      print(line)
    print("preflight passed")
    return 0
  args.base_seed = cfg.base_seed
  run = start(args)
  if args.add_arm:
    added = add_arms(
      cfg, run, tuple(dict.fromkeys(args.add_arm)), stations=stations
    )
    logger.info(
      "Added %d arms; run again with --resume and without --add-arm to "
      "write the tables",
      added,
    )
    return 0
  tables, wall = run_application(
    cfg, run, stations=stations, resume=args.resume
  )
  if run.shard is not None:
    logger.info(
      "Shard %d/%d done; run again without --shard to write the tables",
      *run.shard,
    )
    return 0
  write_tables(tables, run.out, run.fmt)
  write_tables(
    {
      **summarize(
        tables["log_scores"], tables["draw_scores"], tables["margins"]
      ),
      "summary_timing": summarize_timing(tables["timing"]),
    },
    run.out,
    run.fmt,
  )
  echo = {
    "application": cfg.echo(),
    "run": {
      "device": run.device or cfg.device,
      "workers": run.workers,
      "stations": None if stations is None else list(stations),
      "format": run.fmt,
    },
    "wall_seconds": wall,
  }
  replace_text(run.out / "config.json", json.dumps(echo, indent=2))
  logger.info("Wrote the application's tables to %s", run.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
