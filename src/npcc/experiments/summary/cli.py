"""Command-line entry point: ``npcc-summary STUDY --in DIR ... --out OUT``.

Reads the finished cells of one study from its output directories, which
it never writes to, and writes the study's tables and figure inputs as CSV
files to ``OUT``, with the sanity checks of a simulation study, the progress
against the study's configurations where they are given, and a
``manifest.json`` naming the inputs. It runs on a CPU and on a partial set
of cells, and every entry says how many units it holds, so it can be run as
often as cells finish.

``--pseudo-obs`` writes, in place of the tables, each cell's
pseudo-observations under ``OUT``
(:func:`~npcc.experiments.summary.pseudo_obs.write_pseudo_obs`): the cells
are chosen by the same ``--in``, ``--supersede``, ``--adopt`` and
``--reps``, so each is read from the copy whose scores the summary reports.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

from npcc.experiments._study import code_provenance
from npcc.experiments.study.cli import parse_reps
from npcc.experiments.study.config import load_study
from npcc.experiments.summary.application import (
  A1_TABLES,
  a1_tables,
  a1_with_onedir,
)
from npcc.experiments.summary.collect import (
  SELECTION_TABLES,
  STUDY_TABLES,
  Adopted,
  Collected,
  cell_commits,
  collect,
  pending_arms,
)
from npcc.experiments.summary.pseudo_obs import write_pseudo_obs
from npcc.experiments.summary.sanity import CHECK_AXES, check_cells
from npcc.experiments.summary.simulation import (
  cell_costs,
  s1_tables,
  s2_tables,
  s3_tables,
  s4_tables,
  s4d_tables,
  s5_tables,
)

__all__ = ["BUILDERS", "S2_CONTROL_TABLES", "main", "progress"]

logger = logging.getLogger("npcc.experiments")

#: Each study's table builder.
BUILDERS: dict[str, Callable[[Collected], dict[str, pd.DataFrame]]] = {
  "s1": s1_tables,
  "s2": s2_tables,
  "s3": s3_tables,
  "s4": s4_tables,
  "s4d": s4d_tables,
  "s5": s5_tables,
  "a1": a1_tables,
}


def progress(
  collected: Collected,
  configs: Sequence[Path],
  reps: Collection[int] | None = None,
) -> pd.DataFrame:
  """Replicates finished against replicates configured, per cell.

  Parameters
  ----------
  collected : Collected
      The finished cells.
  configs : sequence of pathlib.Path
      Study configurations whose cells, together, are the study's.
  reps : collection of int, or None, default=None
      The replicates expected; ``None`` expects every one a configuration
      runs.

  Returns
  -------
  pandas.DataFrame
      One row per cell of the checks' axes: ``expected`` and ``done``
      replicates, and ``partial``, those of the done that hold an arm
      pending.
  """
  expected = pd.DataFrame(
    [
      {k: v for k, v in cell.axes().items() if k != "cell"}
      for path in configs
      for cell in load_study(path).cells()
      if reps is None or cell.rep in reps
    ]
  ).drop_duplicates()
  if expected.empty:
    return expected
  axes = [c for c in CHECK_AXES if c in expected.columns]
  wanted = pd.Series(
    expected.groupby(axes, dropna=False).size(), name="expected"
  )
  cells = collected.tables.get("cells", pd.DataFrame())
  if cells.empty:
    done = pd.Series(0, index=wanted.index, name="done")
    partial = pd.Series(0, index=wanted.index, name="partial")
  else:
    finished = cells[cells["cell"].isin(collected.sources["cell"])]
    done = finished.groupby(axes, dropna=False).size().rename("done")
    waiting = pending_arms(collected)
    held = set() if waiting.empty else set(waiting["cell"])
    partial = (
      finished[finished["cell"].isin(held)]
      .groupby(axes, dropna=False)
      .size()
      .rename("partial")
    )
  table = pd.concat([wanted, done, partial], axis=1).fillna(0).astype(int)
  return table.reset_index()


def _labeled(text: str) -> tuple[str, Path]:
  """Parse ``--in [LABEL=]DIR``: a label is a word before ``=``."""
  label, sep, path = text.partition("=")
  if sep and label.isidentifier():
    return label, Path(path)
  return "", Path(text)


def _superseding(text: str) -> tuple[Path, Path]:
  """Parse ``--supersede OLD=NEW`` into the two directories, resolved."""
  old, sep, new = text.partition("=")
  if not sep or not old or not new:
    raise argparse.ArgumentTypeError(
      f"--supersede must read OLD=NEW; got {text!r}"
    )
  return Path(old).resolve(), Path(new).resolve()


def _adopting(text: str) -> Adopted:
  """Parse ``--adopt [PART:][D=]LABEL`` into the training it adopts."""
  part, sep, rest = text.rpartition(":")
  if sep and not part.isidentifier():
    raise argparse.ArgumentTypeError(
      f"--adopt must read [PART:][D=]LABEL, PART a label; got {text!r}"
    )
  head, sep, label = rest.partition("=")
  if sep and not head.isdigit():
    raise argparse.ArgumentTypeError(
      f"--adopt must read [PART:][D=]LABEL, D an integer; got {text!r}"
    )
  try:
    return Adopted(
      label if sep else rest,
      d=int(head) if sep else None,
      part=part or None,
    )
  except ValueError as error:
    raise argparse.ArgumentTypeError(str(error)) from error


def _projections(path: Path | None) -> pd.DataFrame | None:
  """Read a projections file, CSV or tab-separated by its suffix."""
  if path is None:
    return None
  return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


#: The tables of S2's summary that S1's control reads.
S2_CONTROL_TABLES: tuple[str, ...] = ("table_s2_constant", "table_s2_unclipped")


def _s2_summary(folder: Path) -> dict[str, pd.DataFrame]:
  """The tables of S2's summary folder that S1's control reads, by name."""
  return {
    name: pd.read_csv(folder / f"{name}.csv")
    for name in S2_CONTROL_TABLES
    if (folder / f"{name}.csv").exists()
  }


def _s2_manifest(folder: Path) -> dict[str, object]:
  """Where S1's control came from: S2's folder and its summary's commit."""
  path = folder / "manifest.json"
  written = json.loads(path.read_text()) if path.exists() else {}
  return {
    "dir": str(folder.resolve()),
    "npcc_commit": written.get("npcc_commit"),
    "written": written.get("written"),
  }


def _commit_groups(commits: pd.DataFrame) -> list[dict[str, object]]:
  """The manifest's commits, per part, backend, ``d`` and ``n``.

  Each group maps the commits that computed its cells (``cell``) and that
  added arms to them (``added``) to how many cells each wrote. A group
  computed at more than one commit is logged, so a study that takes one
  backend's cells from two commits says so where it is read.
  """
  axes = [c for c in ("part", "backend", "d", "n") if c in commits.columns]
  groups: list[dict[str, object]] = []
  if commits.empty:
    return groups
  for _, frame in commits.groupby(axes, dropna=False, sort=True):
    entry: dict[str, object] = json.loads(
      frame[axes].iloc[[0]].to_json(orient="records")
    )[0]
    by_source = {
      source: dict(
        zip(
          frame.loc[frame["source"] == source, "commit"].astype(str).tolist(),
          frame.loc[frame["source"] == source, "cells"].astype(int).tolist(),
          strict=True,
        )
      )
      for source in ("cell", "added")
    }
    entry.update(by_source)
    if len(by_source["cell"]) > 1:
      logger.info(
        "cells computed at %d commits: %s", len(by_source["cell"]), entry
      )
    groups.append(entry)
  return groups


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
    type=_labeled,
    action="append",
    required=True,
    metavar="[LABEL=]DIR",
    help=(
      "An output directory of the study, read only; repeat for the parts "
      "run elsewhere. A cell finished in two directories of one label is "
      "refused unless --supersede says which copy is read. Runs that reuse "
      "another's cell keys under other settings take their own label: S4's "
      "are s1, k, svine and pit."
    ),
  )
  parser.add_argument(
    "--constant",
    dest="constants",
    type=_labeled,
    action="append",
    default=[],
    metavar="[LABEL=]DIR",
    help=(
      "A constant copulas' pass folder, read only: its copies' constant "
      "rows are read beside the cell the --in folders give, never in its "
      "place, so an arm added to the cell later is still read. A copy "
      "made from other margins (its chain or independence scores differ) "
      "is not read, with a warning; constant_overlays.csv lists each copy. "
      "Repeat for several; --supersede names which of two is read for a "
      "key both hold. Use with --arm constant."
    ),
  )
  parser.add_argument(
    "--supersede",
    type=_superseding,
    action="append",
    default=[],
    metavar="OLD=NEW",
    help=(
      "Two --in directories of one label, NEW a rerun of cells of OLD under "
      "the same keys: a cell finished in both is read from NEW alone, and "
      "OLD's other cells are still read. Repeat for several pairs."
    ),
  )
  parser.add_argument(
    "--adopt",
    type=_adopting,
    action="append",
    default=[],
    metavar="[PART:][D=]LABEL",
    help=(
      "Read the arm LABEL, <decomposition>-<training> (vine or svine), as "
      "its decomposition at d = D in part PART; D or PART left out covers "
      "every d or part without an entry of its own: such as --adopt "
      "vine-folds10 --adopt 20=vine-folds20, or --adopt s1:vine-folds10. "
      "The decomposition's other trainings and the study's own are left "
      "out there (the TLL vine is kept), and a cell holding it without the "
      "adopted label is left out and listed in adoption_refused.csv, never "
      "read with another training."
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
  parser.add_argument(
    "--arm",
    dest="arms",
    action="append",
    default=[],
    metavar="LABEL",
    help=(
      "Read the arm of another training than the study's with this label, "
      "such as vine-ranks, as an arm of its own; repeat for several. Every "
      "other such arm is left out."
    ),
  )
  parser.add_argument(
    "--reps",
    type=parse_reps,
    default=None,
    help=(
      "Summarize only these replicates, such as 3-12: a study whose first "
      "replicates chose one of its settings is scored on the others. "
      "Restricts progress.csv the same way. Not for a1."
    ),
  )
  parser.add_argument(
    "--allow-partial-s1",
    action="store_true",
    help=(
      "s4 and s4d only: where S1 lacks replicates an S4 part ran, pair "
      "the replicates both hold, named in s4_reps.csv (s4d_reps.csv) and "
      "the manifest, instead of refusing."
    ),
  )
  parser.add_argument(
    "--accept-refit",
    dest="accept_refits",
    metavar="KEY",
    action="append",
    default=[],
    help=(
      "s1 only, repeatable: read the cell KEY's refit-averaged vine although "
      "it failed its rebuild check; every other such cell is left out of "
      "both one-direction tables. Each key is recorded in the manifest."
    ),
  )
  parser.add_argument(
    "--s2-summary",
    type=Path,
    default=None,
    metavar="DIR",
    help=(
      "s1 only: S2's summary folder (npcc-summary s2 --out), whose "
      "table_s2_constant.csv is the control of Table S1-d: "
      "table_s1d_s2.csv sets S1's differences beside S2's at d = 5, "
      "and the check without the clipped points repeats it."
    ),
  )
  parser.add_argument(
    "--pseudo-obs",
    action="store_true",
    help=(
      "Write each cell's pseudo-observations -- training, test and true "
      "test transforms -- under --out instead of the tables, from the cells "
      "the same --in, --supersede, --adopt and --reps choose. Needs every "
      "part's --config; fits nothing. Exits with an error if a cell's truth "
      "drawn again differs from the stored one."
    ),
  )
  parser.add_argument(
    "--base-seed",
    type=int,
    default=317,
    help="With --pseudo-obs: the runs' base seed (default 317).",
  )
  parser.add_argument(
    "--onedir",
    type=Path,
    default=None,
    help=(
      "a1 only: the one-direction pass's folder for the run read; the vine "
      "arms take its log scores, the averaged vine's going to *-averaged "
      "arms. A cell at L = 730 must be in it; at another L, a cell it lacks "
      "leaves the vine's log score blank."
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
  labels = [label for label, _ in args.inputs]
  inputs = [path.resolve() for _, path in args.inputs]
  constant_labels = [label for label, _ in args.constants]
  constants = [path.resolve() for _, path in args.constants]
  if any(
    args.out.resolve() == p or p in args.out.resolve().parents
    for p in (*inputs, *constants)
  ):
    parser.error("--out must lie outside every --in directory")
  application = args.study == "a1"
  if application and args.reps is not None:
    parser.error("--reps must be left out for a1, whose units are stations")
  if args.pseudo_obs and (application or not args.configs):
    parser.error("--pseudo-obs needs a simulation study and its --config")
  if args.pseudo_obs:
    tables_read = SELECTION_TABLES
  else:
    tables_read = A1_TABLES if application else STUDY_TABLES
  try:
    collected = collect(
      inputs,
      tables_read,
      args.fmt,
      labels,
      arms=args.arms,
      supersede=args.supersede,
      adopt=args.adopt,
      constant=constants,
      constant_labels=constant_labels,
    )
  except ValueError as error:
    parser.error(str(error))
  if args.reps is not None:
    collected = collected.restrict(args.reps)
  logger.info(
    "%s: %d finished cells from %d directories",
    args.study,
    len(collected.sources),
    len(inputs),
  )
  if args.pseudo_obs:
    checks = write_pseudo_obs(
      collected,
      [load_study(path) for path in args.configs],
      args.out,
      base_seed=args.base_seed,
    )
    failed = checks[checks["status"] == "fail"]
    logger.info(
      "Pseudo-observations of %d cells under %s: %s",
      len(checks),
      args.out,
      checks["status"].value_counts().to_dict(),
    )
    if not failed.empty:
      logger.error(
        "%d cells failed their check, listed in %s: %s",
        len(failed),
        args.out / "pseudo_obs_check.csv",
        ", ".join(failed["cell"].astype(str)),
      )
      return 1
    return 0
  if args.allow_partial_s1 and args.study not in ("s4", "s4d"):
    parser.error("--allow-partial-s1 is for s4 and s4d alone")
  if args.accept_refits and args.study != "s1":
    parser.error("--accept-refit is for s1 alone")
  if args.s2_summary is not None and args.study != "s1":
    parser.error("--s2-summary is for s1 alone")
  s2 = None if args.s2_summary is None else _s2_summary(args.s2_summary)
  if s2 is not None and "table_s2_constant" not in s2:
    parser.error(
      "--s2-summary must name a folder holding table_s2_constant.csv, "
      "written by npcc-summary s2 --arm constant; got "
      f"{args.s2_summary}"
    )
  if args.onedir is not None and not application:
    parser.error("--onedir is for a1 alone")
  try:
    if args.onedir is not None:
      logger.warning(
        "the vine arms' log scores are the one-direction vines' of %s; the "
        "summary_* tables of a run or of a collect without --onedir name "
        "the averaged vine's *-averaged",
        args.onedir,
      )
      tables = a1_tables(a1_with_onedir(collected, args.onedir.resolve()))
    elif args.study == "s4":
      tables = s4_tables(collected, partial_s1=args.allow_partial_s1)
    elif args.study == "s4d":
      tables = s4d_tables(collected, partial_s1=args.allow_partial_s1)
    elif args.study == "s1":
      tables = s1_tables(collected, accept_refits=args.accept_refits, s2=s2)
    else:
      tables = BUILDERS[args.study](collected)
  except ValueError as error:
    parser.error(str(error))
  if not application:
    projections = _projections(args.projections)
    checks: dict[str, list[pd.DataFrame]] = {}
    for label in collected.labels():
      part = check_cells(collected.part(label), projections)
      for name, frame in part.items():
        checks.setdefault(name, []).append(frame.assign(part=label))
    tables.update(
      {
        name: pd.concat(frames, ignore_index=True)
        for name, frames in checks.items()
      }
    )
    tables["cells"] = cell_costs(collected)
    tables["cell_commits"] = cell_commits(collected)
    waiting = pending_arms(collected)
    if not waiting.empty:
      logger.warning(
        "%d cells hold arms still pending, listed in pending_arms.csv; "
        "they enter no difference with those arms",
        waiting["cell"].nunique(),
      )
      tables["pending_arms"] = waiting
    if args.configs:
      tables["progress"] = progress(collected, args.configs, args.reps)
  if collected.adopt:
    for name, frame in tables.items():
      if "d" in frame.columns and not frame.empty:
        d = pd.to_numeric(frame["d"], errors="coerce")
        trained = [
          "" if pd.isna(v) else collected.training_at(int(v)) for v in d
        ]
        tables[name] = frame.assign(vine_training=trained)
    tables["adoption_refused"] = collected.refused
  if not collected.overlays.empty:
    tables["constant_overlays"] = collected.overlays
  if not application:
    tables["hidden_arms"] = collected.hidden
  args.out.mkdir(parents=True, exist_ok=True)
  for name, frame in tables.items():
    frame.to_csv(args.out / f"{name}.csv", index=False)
  manifest = {
    "study": args.study,
    "written": datetime.now().astimezone().isoformat(timespec="seconds"),
    "inputs": [
      {"label": label, "dir": str(p)}
      for label, p in zip(labels, inputs, strict=True)
    ],
    "configs": [str(p) for p in args.configs],
    "cells": len(collected.sources),
    "supersede": [
      {"old": str(old), "new": str(new)} for old, new in args.supersede
    ],
    "superseded": collected.superseded.to_dict(orient="records"),
    "constant": [
      {"label": label, "dir": str(p)}
      for label, p in zip(constant_labels, constants, strict=True)
    ],
    "constant_overlays": (
      collected.overlays["status"].value_counts().to_dict()
      if not collected.overlays.empty
      else {}
    ),
    "hidden": collected.hidden.to_dict(orient="records"),
    "adopt": [
      {"label": e.label, "d": e.d, "part": e.part} for e in collected.adopt
    ],
    "refused": collected.refused.to_dict(orient="records"),
    **(
      {"commits": _commit_groups(tables["cell_commits"])}
      if "cell_commits" in tables
      else {}
    ),
    **({"accept_refit": args.accept_refits} if args.study == "s1" else {}),
    **(
      {"s2_summary": _s2_manifest(args.s2_summary)}
      if args.s2_summary is not None
      else {}
    ),
    **(
      {"onedir": None if args.onedir is None else str(args.onedir.resolve())}
      if application
      else {}
    ),
    **(
      {
        "allow_partial_s1": args.allow_partial_s1,
        "s4_reps": tables["s4_reps"].to_dict(orient="records"),
      }
      if "s4_reps" in tables
      else {}
    ),
    **(
      {
        "allow_partial_s1": args.allow_partial_s1,
        "s4d_reps": tables["s4d_reps"].to_dict(orient="records"),
      }
      if "s4d_reps" in tables
      else {}
    ),
    "tables": sorted(tables),
    **code_provenance(),
  }
  (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
  logger.info("Wrote %d tables to %s", len(tables), args.out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
