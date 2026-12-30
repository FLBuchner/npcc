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

``--paper-vine`` names the vine the paper reads, ``onedir`` (the default)
or ``orders``: every table that reads the paper's vine reads that one,
under the same file name, and ``paper_vine.csv`` lists those tables with
the vine each read, so a reader tells the two versions apart without a
column in the tables themselves. The other vines stay arms of their own.
In S1, S2 and S3 ``chain_vine.csv`` is the chain less that vine, its label
in the column ``vine``; the tables of the chain less the averaged vine the
runs stored have ``stored_vine`` in their names.

S1 holds back a ``d`` whose cells are not all in: a ``d`` some cell of
the design (its ``--config``, after ``--reps``) lacks, or holds with an
arm pending, is left out of every result table, which are built from the
other ``d`` alone, so no table pooled over ``d`` reads it either. The
progress and process tables, ``mass_reporting`` among them, still list
it, ``held_d.csv`` gives each ``d``'s cells expected and done, and
``--include-incomplete-d`` writes it anyway, recorded in
``manifest.json``. S1 without ``--config`` is refused unless
``--include-incomplete-d`` says every ``d`` is to be written unchecked.

``--cpu-rule-cells`` and ``--cpu-rule-limit`` name S1's cells whose vine was
fitted with another number of CPUs and a limit: ``table_s1_cpu_rule.csv``
sets each comparison ``clear`` judges on such a vine beside the same with
the vine moved by the limit, up and down.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast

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
  FALLBACK_TABLES,
  PAPER_VINE,
  PAPER_VINES,
  CpuRule,
  cell_costs,
  paper_suffix,
  s1_mass_reporting,
  s1_masses,
  s1_tables,
  s2_tables,
  s3_tables,
  s4_tables,
  s4_vine,
  s4d_tables,
  s5_tables,
)

__all__ = [
  "BUILDERS",
  "HOLDING_STUDIES",
  "S2_CONTROL_TABLES",
  "completeness",
  "main",
  "progress",
]

logger = logging.getLogger("npcc.experiments")

#: The tables of each study that read the paper's vine (``--paper-vine``),
#: listed in ``paper_vine.csv`` where written.
PAPER_VINE_TABLES: Mapping[str, tuple[str, ...]] = {
  "s1": (
    "chain_vine",
    "table_s1b_s2",
    "table_s1b_paper_vine",
    "table_s1b_paper_vine_averaged",
    "table_s1_paper_vine_averaged_cv",
    "table_s1_paper_vine_averaged_cv_pooled",
    "table_s1c",
    "table_s1c_n",
    "table_s1d",
    "table_s1d_s2",
    "table_s1_unclipped",
    "table_s1_cpu_rule",
    "table_s1_test_points",
    "table_s1_test_points_entries",
    "table_s1_vines",
    "table_s4b_s1",
    "paper_vine_missing",
  ),
  "s2": (
    "chain_vine",
    "table_s2",
    "table_s2_constant",
    "table_s2_unclipped",
    "table_s2_vines",
    "paper_vine_missing",
  ),
  "s3": (
    "chain_vine",
    "table_s3a",
    "table_s3a_constant",
    "table_s3a_constant_pooled",
    "table_s3a_backends",
    "table_s3a_backends_pooled",
    "table_s3_unclipped",
    "table_s3_vines",
    "paper_vine_missing",
  ),
  "s4": (
    "paper_vine_fallback",
    "table_s4a",
    "table_s4a_unclipped",
    "table_s4a_trainings",
    "table_s4a_units",
    "figure_s4b",
    "table_s4c",
    "table_s4c_mass_corrected",
    "table_s4c_mass_cv_corrected",
    "table_s4_vines",
  ),
  "s4d": (
    "table_s4d",
    "table_s4d_arms",
    "table_s4d_unclipped",
    "table_s4d_vines",
    "paper_vine_missing",
  ),
  "a1": (
    "table_a1a",
    "table_a1a_rh_lt100",
    "table_a1a_supplement",
    "table_a1_vines",
  ),
}

#: Tables written with their builder's columns alone, without the
#: ``vine_training`` of the others: their ``vine`` names the training.
OWN_COLUMNS: frozenset[str] = frozenset({"chain_vine_densities"})

#: Tables whose rows follow the order the cells were read in, sorted by
#: their key columns (every column not of floats) before they are written,
#: so two runs on the same cells write the same file.
UNORDERED_TABLES: tuple[str, ...] = ("check_units", "s4b_agreement")

#: The studies whose result tables leave out a ``d`` whose cells are not all
#: in (``--include-incomplete-d`` to write it). S5's and the others' tables
#: keep every ``d`` they read.
HOLDING_STUDIES: frozenset[str] = frozenset({"s1"})

#: The sanity checks' tables that hold scores, held back with the study's
#: own tables; ``check_costs`` and ``check_flags`` are process tables.
CHECK_RESULTS: tuple[str, ...] = ("check_table", "check_units")

#: The tables a holding study's builder writes that count cells and units
#: and hold no score: they list a held ``d`` too.
BUILT_PROCESS: tuple[str, ...] = ("mass_reporting",)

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
  reps: Mapping[int | None, Sequence[int]] | None = None,
) -> pd.DataFrame:
  """Replicates finished against replicates configured, per cell.

  Parameters
  ----------
  collected : Collected
      The finished cells.
  configs : sequence of pathlib.Path
      Study configurations whose cells, together, are the study's.
  reps : mapping of int or None to sequence of int, or None, default=None
      The replicates expected, by ``d`` (``None`` for every ``d``), as
      ``--reps`` reads them; ``None`` expects every one a configuration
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
      if _kept(reps, cell.d, cell.rep)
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


def completeness(table: pd.DataFrame) -> pd.DataFrame:
  """Whether each ``d`` holds every cell its design asks for, done.

  Parameters
  ----------
  table : pandas.DataFrame
      :func:`progress`'s table: ``d``, ``expected``, ``done`` and
      ``partial`` per cell of the checks' axes.

  Returns
  -------
  pandas.DataFrame
      One row per ``d``: the cells ``expected`` and ``done``, ``partial``,
      those done that hold an arm pending, and ``complete``, true where
      the design asks for a cell there, every one it asks for is done and
      none holds an arm pending. A ``d`` whose cells the design does not
      ask for at all is never complete.
  """
  columns = ["d", "expected", "done", "partial", "complete"]
  if table.empty:
    return pd.DataFrame(columns=columns)
  missing = (table["expected"] - table["done"]).clip(lower=0)
  frame = table.assign(missing=missing)
  by_d = frame.groupby("d")[["expected", "done", "partial", "missing"]].sum()
  complete = (
    (by_d["expected"] > 0) & (by_d["missing"] == 0) & (by_d["partial"] == 0)
  )
  out = by_d.drop(columns="missing").assign(complete=complete)
  return cast("pd.DataFrame", out.reset_index()[columns])


def _kept(
  reps: Mapping[int | None, Sequence[int]] | None, d: int, rep: int
) -> bool:
  """Whether ``--reps`` keeps the replicate ``rep`` at ``d``."""
  if reps is None:
    return True
  return all(rep in kept for at, kept in reps.items() if at in (None, d))


def _dim_reps(text: str) -> dict[int | None, tuple[int, ...]]:
  """Parse ``--reps [D=]REPS[,[D=]REPS...]``: replicates, by ``d``.

  A token with ``D=`` starts the replicates of that ``d``; a token without
  extends the last one named, or those of every ``d`` before any is.
  """
  groups: dict[int | None, tuple[int, ...]] = {}
  at: int | None = None
  for token in text.split(","):
    head, sep, rest = token.partition("=")
    if sep:
      if not head.strip().isdigit():
        raise argparse.ArgumentTypeError(
          f"--reps must read [D=]REPS, D an integer; got {text!r}"
        )
      at = int(head)
      token = rest
    groups[at] = tuple(sorted({*groups.get(at, ()), *parse_reps(token)}))
  return groups


def _merged_reps(
  given: Sequence[Mapping[int | None, tuple[int, ...]]],
) -> dict[int | None, tuple[int, ...]] | None:
  """The ``--reps`` given, one entry per ``d``; a ``d`` named twice errs."""
  if not given:
    return None
  merged: dict[int | None, tuple[int, ...]] = {}
  for entry in given:
    for at, kept in entry.items():
      if at in merged:
        where = "every d" if at is None else f"d = {at}"
        raise ValueError(f"--reps must name {where} once; got it twice")
      merged[at] = kept
  return merged


def _with_held_masses(
  tables: dict[str, pd.DataFrame], collected: Collected, held: Sequence[int]
) -> dict[str, pd.DataFrame]:
  """S1's ``tables`` with ``mass_reporting`` listing the ``d`` held too.

  The masses of the held ``d``'s cells are worked out from those cells
  alone and set beside the masses the tables were built from, so the
  bookkeeping reads every ``d`` as if none were held.
  """
  cells = collected.tables.get("cells", pd.DataFrame())
  only = collected
  if not cells.empty:
    for d in set(pd.to_numeric(cells["d"]).astype(int)) - set(held):
      only = only.restrict((), d)
  frames = [tables.get("mass", pd.DataFrame()), s1_masses(only)]
  frames = [frame for frame in frames if not frame.empty]
  if not frames:
    return tables
  mass = pd.concat(frames, ignore_index=True)
  return {**tables, "mass_reporting": s1_mass_reporting(mass)}


def _on_scored(
  rule: CpuRule | None, collected: Collected, held: Sequence[int]
) -> CpuRule | None:
  """``rule`` without its cells at the ``d`` held, ``None`` if none is left.

  Their comparisons are in no table yet. A listed cell that was not read at
  all stays, for :func:`s1_tables` to refuse.
  """
  cells = collected.tables.get("cells", pd.DataFrame())
  if rule is None or not held or cells.empty:
    return rule
  d = pd.to_numeric(cells["d"]).astype(int)
  waiting = set(cells.loc[d.isin(list(held)), "cell"].astype(str))
  kept = tuple(cell for cell in rule.cells if cell not in waiting)
  if len(kept) < len(rule.cells):
    logger.warning(
      "%d of the %d cells of --cpu-rule-cells are at a d held; "
      "table_s1_cpu_rule reads the others",
      len(rule.cells) - len(kept),
      len(rule.cells),
    )
  return CpuRule(kept, rule.limit) if kept else None


def _without_d(frame: pd.DataFrame, held: Sequence[int]) -> pd.DataFrame:
  """``frame`` without its rows at the ``d`` held; as is without ``d``."""
  if "d" not in frame.columns or frame.empty:
    return frame
  d = pd.to_numeric(frame["d"], errors="coerce")
  kept = frame[~d.isin(list(held))]
  return cast("pd.DataFrame", kept.reset_index(drop=True))


def _fallback(text: str) -> tuple[str, str]:
  """Parse ``--paper-vine-fallback TABLE=VINE``."""
  table, sep, vine = text.partition("=")
  if not sep or table not in FALLBACK_TABLES or vine not in PAPER_VINES:
    raise argparse.ArgumentTypeError(
      f"--paper-vine-fallback must read TABLE=VINE, TABLE among "
      f"{list(FALLBACK_TABLES)} and VINE among {list(PAPER_VINES)}; got "
      f"{text!r}"
    )
  return table, vine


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


def _by_key(frame: pd.DataFrame) -> pd.DataFrame:
  """``frame`` sorted by every column not of floats, stably."""
  keys = [c for c in frame.columns if not pd.api.types.is_float_dtype(frame[c])]
  if frame.empty or not keys:
    return frame
  ordered = frame.astype({c: str for c in keys}).sort_values(
    keys, kind="mergesort"
  )
  return cast("pd.DataFrame", frame.loc[ordered.index].reset_index(drop=True))


def _projections(path: Path | None) -> pd.DataFrame | None:
  """Read a projections file, CSV or tab-separated by its suffix."""
  if path is None:
    return None
  return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def _cpu_rule(path: Path | None, limit: float | None) -> CpuRule | None:
  """``--cpu-rule-cells`` and ``--cpu-rule-limit``, both given or neither.

  The file is a CSV whose ``cell`` column holds the keys; its other columns
  are for its reader.
  """
  if path is None and limit is None:
    return None
  if path is None or limit is None:
    raise ValueError(
      "--cpu-rule-cells and --cpu-rule-limit must be given together; got "
      f"{path} and {limit}"
    )
  listed = pd.read_csv(path)
  if "cell" not in listed.columns:
    raise ValueError(
      "--cpu-rule-cells must name a CSV with a cell column; got "
      f"{path} with {', '.join(map(str, listed.columns))}"
    )
  return CpuRule(tuple(listed["cell"].astype(str)), limit)


#: The tables of S2's summary that S1's controls read.
S2_CONTROL_TABLES: tuple[str, ...] = (
  "table_s2_constant",
  "chain_vine_densities",
  "table_s2_unclipped",
)


def _s2_summary(folder: Path) -> dict[str, pd.DataFrame]:
  """The tables of S2's summary folder that S1's controls read, by name."""
  return {
    name: pd.read_csv(folder / f"{name}.csv")
    for name in S2_CONTROL_TABLES
    if (folder / f"{name}.csv").exists()
  }


def _s2_manifest(folder: Path) -> dict[str, object]:
  """Where S1's controls came from: S2's folder, commit and paper's vine."""
  path = folder / "manifest.json"
  written = json.loads(path.read_text()) if path.exists() else {}
  return {
    "dir": str(folder.resolve()),
    "npcc_commit": written.get("npcc_commit"),
    "written": written.get("written"),
    "paper_vine": written.get("paper_vine", {}).get("named"),
  }


def _refuse_other_vine(
  folder: Path, s2: Mapping[str, pd.DataFrame], paper_vine: str
) -> None:
  """Refuse a summary of S2 whose paper's vine is not ``paper_vine``.

  The vine it was written for is the one its manifest names, and its
  ``chain_vine_densities`` must hold it. A folder without either was
  written when S2's only vine was the averaged one.
  """
  named = _s2_manifest(folder)["paper_vine"]
  densities = s2.get("chain_vine_densities", pd.DataFrame(columns=["vine"]))
  held = sorted(set(densities["vine"].astype(str)))
  suffix = paper_suffix(paper_vine)
  if named == paper_vine and any(vine.endswith(suffix) for vine in held):
    return
  raise ValueError(
    "--s2-summary must name a summary of S2 on the vine S1 reads, written "
    f"with --paper-vine {paper_vine} and the --arm ending in {suffix}; got "
    f"{folder}, whose manifest names {named or 'no vine'} and whose "
    f"chain_vine_densities.csv holds {', '.join(held) or 'none'}"
  )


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
    type=_dim_reps,
    action="append",
    default=[],
    metavar="[D=]REPS",
    help=(
      "Summarize only these replicates, such as 3-12: a study whose first "
      "replicates chose one of its settings is scored on the others. "
      "D= restricts that d alone, every arm alike, such as 20=5-9; repeat "
      "or comma-separate for several d (20=5-9,10=0-4). Restricts "
      "progress.csv the same way; s1 shows chain less vine only where an "
      "entry holds exactly these, 0-9 where a d has none named. Not for a1."
    ),
  )
  parser.add_argument(
    "--include-incomplete-d",
    action="store_true",
    help=(
      "s1 only: write every d into the result tables, those whose cells "
      "are not all in too. By default a d some cell of the design "
      "(--config, after --reps) lacks or holds with an arm pending is "
      "left out of them, the progress and process tables still listing "
      "it; held_d.csv and the manifest say which d were held or, with "
      "this flag, written anyway. s1 without --config needs this flag."
    ),
  )
  parser.add_argument(
    "--paper-vine",
    choices=PAPER_VINES,
    default=PAPER_VINE,
    help=(
      "The vine the paper reads: onedir, the one-direction vine (the "
      "default), or orders, the order mixture. Every table that reads the "
      "paper's vine reads this one, under the same file name, "
      "chain_vine.csv of s1, s2 and s3 among them; paper_vine.csv lists "
      "them. "
      "Ask for the arms with --arm."
    ),
  )
  parser.add_argument(
    "--paper-vine-fallback",
    dest="fallbacks",
    type=_fallback,
    action="append",
    default=[],
    metavar="TABLE=VINE",
    help=(
      "s4 only, repeatable: where a unit of TABLE (s4a) lacks the paper's "
      "vine in some training, read VINE in all its trainings instead, "
      "such as s4a=onedir with --paper-vine orders; such units are listed "
      "in paper_vine_fallback.csv and each S4-a table says which vine its rows "
      "read (vine_kind). Never a default; every other table never falls "
      "back."
    ),
  )
  parser.add_argument(
    "--added",
    type=_labeled,
    action="append",
    default=[],
    metavar="[LABEL=]DIR",
    help=(
      "A root arms were added into (npcc-study add-arms --into), read "
      "only: its rows of the added arms, such as a vine's -refit, -onedir "
      "and -orders, are read beside the cell the --in folders give, in "
      "place of the cell's rows of the same labels; added_arms.csv lists "
      "each copy. LABEL is the part, as for --in."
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
      "Repeatable: read the arms of the cell KEY's rebuilt vine although "
      "its rebuild check failed; every other such cell loses its -refit, "
      "-onedir and -orders arms, listed in dropped_arms.csv. Each key is "
      "recorded in the manifest. Not for a1."
    ),
  )
  parser.add_argument(
    "--s2-summary",
    type=Path,
    default=None,
    metavar="DIR",
    help=(
      "s1 only: S2's summary folder (npcc-summary s2 --out), whose "
      "table_s2_constant.csv is the control of Table S1-d and whose "
      "chain_vine_densities.csv is chain_vine.csv's: table_s1d_s2.csv and "
      "table_s1b_s2.csv set S1's differences beside S2's at d = 5, and "
      "the check without the clipped points repeats them. Refused where "
      "S1 reads the paper's vine and S2's summary was written for "
      "another --paper-vine or does not hold it."
    ),
  )
  parser.add_argument(
    "--cpu-rule-cells",
    type=Path,
    default=None,
    metavar="FILE",
    help=(
      "s1 only, with --cpu-rule-limit: a CSV whose cell column lists the "
      "cells whose vine was fitted with another number of CPUs than the "
      "others. table_s1_cpu_rule.csv sets every comparison that clear "
      "judges and that reads one of those vines beside the same with the "
      "vines moved by the limit, up and down, at every combination of "
      "signs. Left out while the cells' d is held."
    ),
  )
  parser.add_argument(
    "--cpu-rule-limit",
    type=float,
    default=None,
    metavar="L",
    help=(
      "s1 only, with --cpu-rule-cells: how far each listed cell's vine is "
      "moved, in its joint and in its copula divergence."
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
  added_labels = [label for label, _ in args.added]
  added = [path.resolve() for _, path in args.added]
  try:
    reps = _merged_reps(args.reps)
  except ValueError as error:
    parser.error(str(error))
  if any(
    args.out.resolve() == p or p in args.out.resolve().parents
    for p in (*inputs, *constants, *added)
  ):
    parser.error("--out must lie outside every --in directory")
  application = args.study == "a1"
  if application and reps is not None:
    parser.error("--reps must be left out for a1, whose units are stations")
  if application and args.accept_refits:
    parser.error("--accept-refit must be left out for a1, which has no rebuild")
  if args.pseudo_obs and (application or not args.configs):
    parser.error("--pseudo-obs needs a simulation study and its --config")
  if args.s2_summary is not None and args.study != "s1":
    parser.error("--s2-summary is for s1 alone")
  s2 = None if args.s2_summary is None else _s2_summary(args.s2_summary)
  if s2 is not None and "table_s2_constant" not in s2:
    parser.error(
      "--s2-summary must name a folder holding table_s2_constant.csv, "
      "written by npcc-summary s2 --arm constant; got "
      f"{args.s2_summary}"
    )
  try:
    cpu_rule = _cpu_rule(args.cpu_rule_cells, args.cpu_rule_limit)
  except ValueError as error:
    parser.error(str(error))
  if cpu_rule is not None and args.study != "s1":
    parser.error("--cpu-rule-cells is for s1 alone")
  # Without the arm asked for, S1's tables read no paper's vine to compare.
  asked = any(a.endswith(paper_suffix(args.paper_vine)) for a in args.arms)
  if s2 is not None and asked:
    try:
      _refuse_other_vine(args.s2_summary, s2, args.paper_vine)
    except ValueError as error:
      parser.error(str(error))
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
      added=added,
      added_labels=added_labels,
      accept_rebuilds=args.accept_refits,
    )
  except ValueError as error:
    parser.error(str(error))
  for at, kept in (reps or {}).items():
    collected = collected.restrict(kept, at)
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
  holding = args.study in HOLDING_STUDIES
  if args.include_incomplete_d and not holding:
    parser.error("--include-incomplete-d is for s1 alone")
  if holding and not args.configs and not args.include_incomplete_d:
    parser.error(
      f"{args.study} must be given its design with --config, so that a d "
      "whose cells are not all in is held out of the result tables, or "
      "--include-incomplete-d, to write every d unchecked; got neither"
    )
  progressed = (
    progress(collected, args.configs, reps)
    if args.configs and not application
    else None
  )
  dims = None if progressed is None else completeness(progressed)
  held: list[int] = []
  if holding and dims is not None:
    dims = dims.assign(
      held=~dims["complete"].astype(bool) & (not args.include_incomplete_d)
    )
    held = [int(d) for d in dims.loc[dims["held"], "d"]]
    incomplete = [int(d) for d in dims.loc[~dims["complete"], "d"]]
    if held:
      logger.warning(
        "d = %s: cells not all in, left out of the result tables (listed "
        "in held_d.csv); --include-incomplete-d writes them",
        ", ".join(map(str, held)),
      )
    elif incomplete:
      logger.warning(
        "d = %s: cells not all in, written by --include-incomplete-d",
        ", ".join(map(str, incomplete)),
      )
  scored = collected
  for d in held:
    scored = scored.restrict((), d)
  fallback = dict(args.fallbacks)
  if len(fallback) != len(args.fallbacks):
    parser.error("--paper-vine-fallback must name each table once")
  if fallback and args.study != "s4":
    parser.error("--paper-vine-fallback is for s4 alone")
  for table, vine in fallback.items():
    if vine == args.paper_vine:
      parser.error(
        "--paper-vine-fallback must name another vine than --paper-vine; "
        f"got {table}={vine} with --paper-vine {args.paper_vine}"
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
      read = a1_with_onedir(collected, args.onedir.resolve(), args.paper_vine)
      tables = a1_tables(read, paper_vine=args.paper_vine)
    elif args.study == "a1":
      tables = a1_tables(collected, paper_vine=args.paper_vine)
    elif args.study == "s4":
      tables = s4_tables(
        collected,
        partial_s1=args.allow_partial_s1,
        paper_vine=args.paper_vine,
        fallback=fallback,
      )
    elif args.study == "s4d":
      tables = s4d_tables(
        collected,
        partial_s1=args.allow_partial_s1,
        paper_vine=args.paper_vine,
      )
    elif args.study == "s1":
      tables = s1_tables(
        scored,
        s2=s2,
        paper_vine=args.paper_vine,
        reps=reps,
        cpu_rule=_on_scored(cpu_rule, collected, held),
      )
    elif args.study == "s2":
      tables = s2_tables(collected, paper_vine=args.paper_vine)
    elif args.study == "s3":
      tables = s3_tables(collected, paper_vine=args.paper_vine)
    else:
      tables = BUILDERS[args.study](collected)
  except ValueError as error:
    parser.error(str(error))
  if held:
    tables = _with_held_masses(tables, collected, held)
  built = [n for n in tables if n not in BUILT_PROCESS]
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
    if held:
      results = [*built, *(n for n in CHECK_RESULTS if n in tables)]
      tables.update({name: _without_d(tables[name], held) for name in results})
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
    if progressed is not None:
      tables["progress"] = progressed
    if holding and dims is not None:
      tables["held_d"] = dims
  if collected.adopt:
    for name, frame in tables.items():
      if name in OWN_COLUMNS:
        continue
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
    tables["dropped_arms"] = collected.dropped
  if not collected.added.empty:
    tables["added_arms"] = collected.added
  vine = args.paper_vine
  if args.study == "s4":
    vine = s4_vine(collected, args.paper_vine)
  reading = [n for n in PAPER_VINE_TABLES.get(args.study, ()) if n in tables]
  if reading:
    tables["paper_vine"] = pd.DataFrame(
      {"table": reading, "paper_vine": args.paper_vine, "vine": vine}
    )
  for name in UNORDERED_TABLES:
    if name in tables:
      tables[name] = _by_key(tables[name])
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
    **({"accept_refit": args.accept_refits} if not application else {}),
    "paper_vine": {"named": args.paper_vine, "read": vine},
    **({"paper_vine_fallback": fallback} if fallback else {}),
    "reps": None
    if reps is None
    else [{"d": at, "reps": list(kept)} for at, kept in reps.items()],
    "added": collected.added.to_dict(orient="records"),
    "dropped": collected.dropped.to_dict(orient="records"),
    **(
      {
        "held_d": {
          "checked": dims is not None,
          "include_incomplete_d": args.include_incomplete_d,
          "held": held,
          "by_d": [] if dims is None else dims.to_dict(orient="records"),
        }
      }
      if holding
      else {}
    ),
    **(
      {
        "cpu_rule": {
          "file": str(args.cpu_rule_cells.resolve()),
          "cells": list(cpu_rule.cells),
          "limit": cpu_rule.limit,
        }
      }
      if cpu_rule is not None
      else {}
    ),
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
