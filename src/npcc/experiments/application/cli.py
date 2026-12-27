"""Command-line entry point: ``npcc-application <stage> --config app.toml``.

``fetch`` downloads and verifies the data; ``preflight`` checks every cell's
data and warm-up and fits nothing; ``run`` sweeps the cells
(:mod:`npcc.experiments.application.runner`) and, unless it runs one shard,
writes the collected tables, their summaries and an echo of the resolved
configuration to ``--out``. ``--backend`` replaces the configured backend,
``--vine-draws`` the configured vine sampler, and ``--stations`` and
``--context-lengths`` narrow the sweep.

``run --add-arm recal`` adds the recalibrated independence copula to every
finished cell of ``--out`` that lacks it, from the PITs the cell stored
(:func:`~npcc.experiments.application.runner.add_arms`), and computes no
other cell; ``--shard`` splits those cells too. The same command with
``--resume`` and without ``--add-arm`` then writes the tables, the added arm
among the others. The flag does not enter the run's signature.

``collect --run RUN --out OUT`` writes the same tables and summaries for the
finished cells of a selection -- ``--stations`` and ``--context-lengths`` --
of the run in ``RUN``, before every cell is done, into ``OUT``, writing
nothing in ``RUN`` (:func:`~npcc.experiments.application.runner.
collect_cells`). ``OUT/selection.json`` lists the cells and arms read; the
recalibrated independence copula enters where every cell read holds it and
is left out, with a warning, where only some do; with ``--require-complete``
the command refuses, before computing any summary, unless every selected
cell is finished and holds it.

``onedir --run RUN --out OUT`` writes the vine mixture's one-direction log
score, the normalized density of its draws, for every finished cell of
``RUN`` into ``OUT``, which mirrors the run's cell names, from the PITs the
cells stored (:mod:`npcc.experiments.application.onedir`); it writes nothing
in ``RUN``, never computes a cell done in ``OUT`` again, and ``--shard``
splits the cells. ``collect --onedir OUT`` then gives the vine arms the
one-direction log scores, the averaged vine's going to ``*-averaged`` arms.

``constant --run RUN --out OUT`` adds the constant copulas to the finished
cells of a selection, from the arrays they stored, on a CPU
(:mod:`npcc.experiments.application.constant`), and writes their tables and
summaries into ``OUT``, every fitted pair copula of its vines among them
(``constant_pairs``, and the parametric ones as
``constant_pairs_parametric.csv``), writing nothing in ``RUN``; ``--criterion`` is the
vine's selection criterion, recorded in ``OUT/constant.json``, and
``--knots`` the margins' knot levels where the backend's package is not
installed. With ``--require-complete`` it refuses, before any fit, unless
every selected cell is finished. ``constant --check-only --run RUN`` runs
only the read-out checks the stage refuses a cell by, on every selected
cell, reading no score and writing nothing, and exits with status 1 unless
every cell is finished and passes.

``ready --run RUN`` computes nothing: it checks the run's signature against
the configuration and counts, per context length, the selected cells that
are finished and hold every added arm, and exits with status 1 unless all
do.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from npcc.experiments._study import (
  _shard,
  code_provenance,
  replace_text,
  start,
  write_tables,
)
from npcc.experiments.application.config import VINE_DRAWS, load_config
from npcc.experiments.application.constant import (
  QUANTILE_TOLERANCE,
  constant_cells,
  readout_checks,
  summarize_constant,
)
from npcc.experiments.application.data import fetch_data
from npcc.experiments.application.onedir import (
  add_onedir,
  check_outside,
  with_onedir,
)
from npcc.experiments.application.rescore import (
  rescore_cells,
  summarize_rescored,
)
from npcc.experiments.application.runner import (
  ADDABLE,
  add_arms,
  application_cells,
  case_counts,
  check_signature,
  collect_cells,
  humidity_on_test_days,
  preflight,
  readiness,
  run_application,
  summarize_members,
  summarize_timing,
)
from npcc.experiments.application.scores import (
  summarize,
  summarize_recal,
  summarize_unsaturated,
)
from npcc.experiments.application.series import MODELED
from npcc.experiments.constant import (
  CRITERIA,
  SELECTION_CRITERION,
  pair_table_csv,
)

if TYPE_CHECKING:
  from collections.abc import Sequence

  import pandas as pd

  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.runner import Cell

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
  gather = stages.add_parser(
    "collect", help="write the tables of a run's finished cells elsewhere"
  )
  ready = stages.add_parser(
    "ready", help="check that every cell of a run is finished; score nothing"
  )
  onedir = stages.add_parser(
    "onedir",
    help="write the one-direction vine's log scores of a run's cells elsewhere",
  )
  constant = stages.add_parser(
    "constant", help="add the constant copulas to a run's finished cells"
  )
  for sub in (fetch, check, run, gather, ready, onedir, constant):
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
  for sub in (check, run, gather, ready, onedir, constant):
    sub.add_argument(
      "--backend",
      default=None,
      help="The one-step forecaster of every regression, over the config's.",
    )
    sub.add_argument(
      "--vine-draws",
      default=None,
      choices=VINE_DRAWS,
      help=(
        "How the vine mixture's members draw, over the config's: along "
        "their sampler's one order, or along an order drawn per scenario."
      ),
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
  for sub in (gather, ready, onedir, constant):
    sub.add_argument(
      "--run",
      dest="run_dir",
      required=True,
      type=Path,
      help="The run folder to read; nothing is written in it.",
    )
    sub.add_argument(
      "--format",
      dest="fmt",
      default="parquet",
      choices=["csv", "parquet"],
      help="The format of the run's tables, which the output keeps.",
    )
  gather.add_argument(
    "--require-complete",
    action="store_true",
    help=(
      "Refuse, before any summary, unless every selected cell is finished "
      "and holds the recal arm."
    ),
  )
  gather.add_argument(
    "--out",
    required=True,
    type=Path,
    help="The folder the tables go to, outside the run folder.",
  )
  gather.add_argument(
    "--onedir",
    type=Path,
    default=None,
    help=(
      "The one-direction pass's folder for this run: the vine arms take its "
      "log scores, and the averaged vine's go to *-averaged arms."
    ),
  )
  onedir.add_argument(
    "--out",
    required=True,
    type=Path,
    help="The folder the one-direction cells go to, outside the run folder.",
  )
  constant.add_argument(
    "--out",
    type=Path,
    default=None,
    help=(
      "The folder the tables go to, outside the run folder; needed unless "
      "--check-only."
    ),
  )
  constant.add_argument(
    "--check-only",
    action="store_true",
    help=(
      "Only check every selected cell's read-out, as the stage does before "
      "any fit (the stored quantiles rebuilt within 1e-9, the independence "
      "draws given back), reading no score and writing nothing; exit 1 "
      "unless every selected cell is finished and passes."
    ),
  )
  constant.add_argument(
    "--require-complete",
    action="store_true",
    help="Refuse, before any fit, unless every selected cell is finished.",
  )
  constant.add_argument(
    "--criterion",
    default=SELECTION_CRITERION,
    choices=[*CRITERIA, "none"],
    help=(
      "The constant vine's selection criterion; 'none' fits the Gaussian "
      f"copula and the TLL vine alone. Default: {SELECTION_CRITERION}."
    ),
  )
  constant.add_argument(
    "--knots",
    nargs="+",
    type=float,
    default=None,
    help=(
      "The margins' quantile-table knot levels, such as TimesFM's 0.1 ... "
      "0.9; by default the backend's own, which needs its package. A wrong "
      "one fails the check against the stored quantiles."
    ),
  )
  constant.add_argument(
    "--workers",
    type=int,
    default=1,
    help="Cells computed at once, one process each.",
  )
  for sub in (run, onedir):
    sub.add_argument(
      "--device", default=None, help="The device, over the configuration's."
    )
    sub.add_argument(
      "--shard",
      type=_shard,
      default=None,
      metavar="I/K",
      help=(
        "Compute only every K-th cell, from the I-th, and stop before the "
        "tables; the same command without --shard then collects them."
      ),
    )
    sub.add_argument(
      "--gpu-mem-fraction",
      type=float,
      default=None,
      help="Cap this process's CUDA memory to a fraction of total VRAM.",
    )
  run.add_argument(
    "--workers",
    type=int,
    default=1,
    help="Cells run concurrently (threads).",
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
  if args.vine_draws is not None:
    cfg = cfg.with_vine_draws(args.vine_draws)
  if lengths is not None:
    cfg = cfg.with_context_lengths(lengths)
  if args.stage == "preflight":
    logging.basicConfig(level=args.log_level)
    for line in preflight(cfg, stations):
      print(line)
    print("preflight passed")
    return 0
  if args.stage == "collect":
    return _collect(args, cfg, stations)
  if args.stage == "ready":
    return _ready(args, cfg, stations)
  if args.stage == "onedir":
    return _onedir(args, cfg, stations)
  if args.stage == "constant":
    return _constant(args, cfg, stations)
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
  cells = application_cells(cfg, stations)
  write_tables(
    _summaries(tables, cfg, run.out / "cells", cells), run.out, run.fmt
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


def _summaries(
  tables: dict[str, pd.DataFrame],
  cfg: ApplicationConfig,
  cells_root: Path,
  cells: Sequence[Cell],
) -> dict[str, pd.DataFrame]:
  """The summary tables of collected cells, and their rescored draws.

  The recal tables come where the arm is in; those read from the stored
  draws, ``rescored_draws`` among them, where the cells stored them. The
  case counts, the log score without the saturated test days and the list
  of those days, which ``npcc-summary a1`` reads to leave them out of every
  arm's log score, the constant copulas' among them, read the published
  data.
  """
  rescored, training = rescore_cells(cfg, cells_root, cells)
  out = {
    **summarize(
      tables["log_scores"],
      tables["draw_scores"],
      tables["margins"],
      rescored=rescored,
    ),
    "summary_timing": summarize_timing(tables["timing"]),
    "summary_case_counts": case_counts(cfg, cells),
    "summary_added_after_l365_members": summarize_members(
      tables["members"], cfg.k, len(MODELED)
    ),
  }
  for name, frame in summarize_recal(tables["log_scores"]).items():
    if not frame.empty:
      out[name] = frame
  humidity = humidity_on_test_days(cfg, cells)
  out.update(summarize_unsaturated(tables["log_scores"], humidity))
  saturated = humidity.loc[
    humidity["saturated"], ["station", "context_length", "issue"]
  ]
  out["summary_added_after_l365_saturated_days"] = cast(
    "pd.DataFrame", saturated
  ).assign(added_after_l365=True)
  out.update(summarize_rescored(rescored, training, tables["draw_scores"]))
  if not rescored.empty:
    out["rescored_draws"] = rescored.assign(added_after_l365=True)
  return out


#: How :func:`collect_cells` records a recal arm every cell read holds.
RECAL_IN = "included"


def _ready(
  args: argparse.Namespace,
  cfg: ApplicationConfig,
  stations: tuple[int, ...] | None,
) -> int:
  """Check a run's signature and count its finished cells; score nothing."""
  run_dir = args.run_dir.resolve()
  try:
    digest = check_signature(cfg, run_dir)
  except ValueError as exc:
    print(f"npcc-application ready: {exc}", file=sys.stderr)
    return 1
  print(f"signature {digest} matches {run_dir / 'manifest.json'}")
  counts = readiness(cfg, run_dir, stations=stations, fmt=args.fmt)
  for row in counts.to_dict("records"):
    print(
      f"L = {row['context_length']}: {row['finished']} of {row['selected']} "
      f"cells finished, {row['ready']} of them holding {', '.join(ADDABLE)}"
    )
  ready, selected = int(counts["ready"].sum()), int(counts["selected"].sum())
  if ready < selected:
    print(
      f"npcc-application ready: every selected cell must be finished and "
      f"hold {', '.join(ADDABLE)}; got {ready} of {selected} cells ready",
      file=sys.stderr,
    )
    return 1
  print(
    f"ready: all {selected} cells finished and holding {', '.join(ADDABLE)}"
  )
  return 0


def _collect(
  args: argparse.Namespace,
  cfg: ApplicationConfig,
  stations: tuple[int, ...] | None,
) -> int:
  """Write a selection's finished cells' tables to ``--out``."""
  logging.basicConfig(
    level=args.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
  )
  run_dir, out = args.run_dir.resolve(), args.out.resolve()
  if out == run_dir or run_dir in out.parents:
    raise ValueError(
      f"--out must lie outside the run folder {run_dir}; got {out}"
    )
  tables, selection = collect_cells(
    cfg, run_dir, stations=stations, fmt=args.fmt
  )
  unfinished = cast("list[str]", selection["cells_unfinished"])
  if args.require_complete and (unfinished or selection["recal"] != RECAL_IN):
    print(
      f"npcc-application collect: every selected cell must be finished and "
      f"hold the recal arm; got {len(unfinished)} unfinished, such as "
      f"{unfinished[:3]}, and recal {selection['recal']} "
      f"({selection['recal_cells']} cells). Nothing was written.",
      file=sys.stderr,
    )
    return 1
  read = set(cast("list[str]", selection["cells_read"]))
  cells = [c for c in application_cells(cfg, stations) if c.key in read]
  selection["vine_log_score"] = "averaged"
  if args.onedir is not None:
    tables = with_onedir(
      tables,
      args.onedir.resolve(),
      cells,
      run_dir=run_dir,
      signature=cast("str", selection["signature"]),
      fmt=args.fmt,
    )
    selection["vine_log_score"] = "one-direction"
    selection["onedir"] = str(args.onedir.resolve())
    selection["arms"] = [str(a) for a in tables["log_scores"]["arm"].unique()]
  summaries = _summaries(tables, cfg, run_dir / "cells", cells)
  out.mkdir(parents=True, exist_ok=True)
  write_tables(tables, out, args.fmt)
  write_tables(summaries, out, args.fmt)
  record = {
    "written": datetime.now().astimezone().isoformat(timespec="seconds"),
    **selection,
    "stations": None if stations is None else list(stations),
    "backend": cfg.backend,
    **code_provenance(),
  }
  replace_text(out / "selection.json", json.dumps(record, indent=2))
  logger.info(
    "Wrote the tables of %d cells to %s; the recal arm is %s",
    len(cast("list[str]", selection["cells_read"])),
    out,
    selection["recal"],
  )
  return 0


def _onedir(
  args: argparse.Namespace,
  cfg: ApplicationConfig,
  stations: tuple[int, ...] | None,
) -> int:
  """Write the one-direction log scores of a run's cells to ``--out``."""
  check_outside(args.out, args.run_dir)
  args.base_seed = cfg.base_seed
  args.workers = 1
  run = start(args)
  computed = add_onedir(cfg, args.run_dir.resolve(), run, stations=stations)
  logger.info("Computed %d one-direction cells into %s", computed, run.out)
  return 0


def _constant(
  args: argparse.Namespace,
  cfg: ApplicationConfig,
  stations: tuple[int, ...] | None,
) -> int:
  """Add the constant copulas to a selection's finished cells, in ``--out``."""
  logging.basicConfig(
    level=args.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
  )
  if args.check_only:
    return _check_readout(args, cfg, stations)
  if args.out is None:
    print(
      "npcc-application constant: --out must name the output folder; got "
      "none. Pass --out, or --check-only to check the read-out alone.",
      file=sys.stderr,
    )
    return 2
  check_outside(args.out, args.run_dir)
  run_dir, out = args.run_dir.resolve(), args.out.resolve()
  tables, selection = collect_cells(
    cfg, run_dir, stations=stations, fmt=args.fmt
  )
  unfinished = cast("list[str]", selection["cells_unfinished"])
  if args.require_complete and unfinished:
    print(
      f"npcc-application constant: every selected cell must be finished; "
      f"got {len(unfinished)} unfinished, such as {unfinished[:3]}. Nothing "
      "was written.",
      file=sys.stderr,
    )
    return 1
  read = set(cast("list[str]", selection["cells_read"]))
  cells = [c for c in application_cells(cfg, stations) if c.key in read]
  criterion = None if args.criterion == "none" else args.criterion
  added = constant_cells(
    cfg,
    run_dir / "cells",
    cells,
    args.fmt,
    criterion=criterion,
    knots=None if args.knots is None else np.asarray(args.knots),
    workers=args.workers,
  )
  summaries = summarize_constant(added, tables["log_scores"])
  out.mkdir(parents=True, exist_ok=True)
  write_tables(added, out, args.fmt)
  write_tables(summaries, out, args.fmt)
  pair_table_csv(added["constant_pairs"]).to_csv(
    out / "constant_pairs_parametric.csv", index=False
  )
  record = {
    "written": datetime.now().astimezone().isoformat(timespec="seconds"),
    "criterion": criterion,
    "knots": None if args.knots is None else list(args.knots),
    **selection,
    "stations": None if stations is None else list(stations),
    "backend": cfg.backend,
    **code_provenance(),
  }
  replace_text(out / "constant.json", json.dumps(record, indent=2))
  logger.info(
    "Wrote the constant copulas of %d cells to %s, criterion %s",
    len(cells),
    out,
    criterion,
  )
  return 0


def _check_readout(
  args: argparse.Namespace,
  cfg: ApplicationConfig,
  stations: tuple[int, ...] | None,
) -> int:
  """``constant --check-only``: every selected cell's read-out, no score."""
  run_dir = args.run_dir.resolve()
  check_signature(cfg, run_dir)
  cells = application_cells(cfg, stations)
  unfinished = [
    c.key for c in cells if not (run_dir / "cells" / c.key / "DONE").exists()
  ]
  if unfinished:
    print(
      f"npcc-application constant --check-only: every selected cell must be "
      f"finished; got {len(unfinished)} unfinished, such as {unfinished[:3]}",
      file=sys.stderr,
    )
    return 1
  checks = readout_checks(
    cfg,
    run_dir / "cells",
    cells,
    knots=None if args.knots is None else np.asarray(args.knots),
    workers=args.workers,
  )
  for length, group in checks.groupby("context_length"):
    print(
      f"L = {length}: {int(group['passed'].sum())} of {len(group)} cells "
      f"pass; largest quantile gap {group['quantile_max_rel_diff'].max():.3g} "
      f"relative (limit {QUANTILE_TOLERANCE}), largest independence-draw "
      f"excess {group['independence_draw_max_excess'].max():.3g} (limit 0)"
    )
  failed = checks.loc[~checks["passed"].astype(bool)]
  if not failed.empty:
    keys = [
      f"s{int(r.station):03d}_L{int(r.context_length)}"
      for r in failed.itertuples(index=False)
    ]
    print(
      f"npcc-application constant --check-only: {len(keys)} cells fail the "
      f"read-out checks: {', '.join(keys)}",
      file=sys.stderr,
    )
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
