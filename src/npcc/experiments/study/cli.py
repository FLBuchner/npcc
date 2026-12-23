"""Command-line entry point: ``npcc-study --config study.toml --out out/``.

Loads a study from a TOML file, sweeps its cells, and writes the collected
tables, their summaries and an echo of the resolved configuration to the
output directory. Run-level flags are the other study commands':
``--resume`` reuses finished cells, and ``--shard I/K`` computes every K-th
cell only, so K processes -- one per GPU, each with its own
``CUDA_VISIBLE_DEVICES`` or ``--device`` -- can share one output directory;
the same command without ``--shard`` then collects the tables.
"""

from __future__ import annotations

import json
import logging

from npcc.experiments._study import start, study_parser, write_tables
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import run_study, summarize_study

logger = logging.getLogger("npcc.experiments")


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
  args = parser.parse_args(argv)
  config = load_study(args.config)
  run = start(args)
  tables, wall = run_study(config, run, resume=args.resume)
  if run.shard is not None:
    logger.info(
      "Shard %d/%d done; run again without --shard to write the tables",
      *run.shard,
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
