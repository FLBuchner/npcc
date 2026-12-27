r"""Write the paper's tables from the committed summary tables.

Each command reads one committed folder of tables that ``npcc-summary``
wrote, and writes one LaTeX ``tabular`` into the folder ``--out``, for the
paper to ``\input`` inside a ``table`` that has the caption::

    python scripts/paper/tables.py iid --summary S1 --out TABLES
    python scripts/paper/tables.py iid-all --summary S1 --out TABLES
    python scripts/paper/tables.py learners --summary S1 --out TABLES
    python scripts/paper/tables.py forecasting --summary S3 --out TABLES
    python scripts/paper/tables.py application --summary A1 --out TABLES

``iid`` compares the estimators of the i.i.d. simulations for one learner
and one ``n``, ``iid-all`` for all of them; ``learners`` compares the
learners; ``forecasting`` is the table of the simulated series and
``application`` that of the weather stations.

No number is typed here and no standard error is computed. Every difference
is an estimator's score less the chain rule's, so that a positive one favors
the chain rule; between learners, it is a learner's less TabPFN-3's. The
summary takes some of them the other way around, so each is checked against
the two levels it is the difference of. What a table lacks stops the script,
with the name of the table and of the row, and so does a level or a difference
over other than ``--units`` repetitions: rows of an unfinished run do not
reach the paper. A vine that was never fitted by design is a dash, but only
where ``--left-out`` names it and the summary lacks it. ``application`` writes
the number of stations in its file.

A file starts with its source, the last commit that changed the source, and
the command. The command is written with the short options, because the
paper's prose check refuses two hyphens in a row.
"""

from __future__ import annotations

import argparse
import math
import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd
from paper_labels import ESTIMATORS, LEARNERS, PROCESSES, SERIES_LEARNERS

#: The learner that the others are compared with.
FIRST_LEARNER = "tabpfn-quantiles"

#: What stands for a number that no committed table holds yet.
TODO = "TODO"

#: A cell without a score by design.
DASH = r"\textendash{}"

#: The short form of every option, in the order the command is written in.
SHORT: dict[str, str] = {
  "summary": "-s",
  "out": "-o",
  "learner": "-l",
  "n": "-n",
  "d": "-d",
  "context_length": "-c",
  "metric": "-m",
  "vine_arm": "-v",
  "structure_arm": "-b",
  "vine_name": "-w",
  "vine_table": "-t",
  "references": "-r",
  "units": "-u",
  "left_out": "-x",
  "allow_missing": "-a",
}

#: The columns of Table S1-c. Any other column tells its references apart.
S1C_COLUMNS = {
  "dgp",
  "d",
  "backend",
  "arm",
  "metric",
  "units",
  "mean",
  "se",
  "cells",
  "vine_training",
}

#: The application's scores and their headers.
SCORES: dict[str, str] = {
  "joint_nll": "Log score",
  "energy": "Energy score",
  "variogram_centered": "Variogram score",
  "crps_dew_point_temperature": "CRPS $T_d$",
  "crps_water_vapor_mixing_ratio": "CRPS $w$",
}

#: The two divergences, as a file's note names them.
METRICS: dict[str, str] = {
  "kl": "Joint divergence",
  "copula_kl": "Divergence of the copula at the true PITs",
}


@dataclass(frozen=True)
class Table:
  """A committed CSV file, with its name for the messages."""

  name: str
  rows: pd.DataFrame

  def has(self, **key: object) -> bool:
    """Whether some row holds every value of ``key``."""
    return not self._select(key).empty

  def entry(self, **key: object) -> pd.Series:
    """The one row at ``key``; a list stands for any of its values."""
    rows = self._select(key)
    if len(rows) != 1:
      count = "no row" if rows.empty else f"{len(rows)} rows"
      raise SystemExit(f"{self.name} has {count} with {spell(key)}")
    return rows.iloc[0]

  def read(self, *columns: str, **key: object) -> tuple[float, ...]:
    """The numbers in ``columns`` of the one row at ``key``."""
    row = self.entry(**key)
    numbers = []
    for column in columns:
      if column not in row.index:
        raise SystemExit(f"{self.name} has no column {column}")
      if not math.isfinite(float(row[column])):
        raise SystemExit(f"{self.name} has no {column} with {spell(key)}")
      numbers.append(float(row[column]))
    return tuple(numbers)

  def _select(self, key: dict[str, object]) -> pd.DataFrame:
    rows = self.rows
    for column, wanted in key.items():
      if column not in rows.columns:
        raise SystemExit(f"{self.name} has no column {column}")
      values = wanted if isinstance(wanted, list) else [wanted]
      rows = rows[rows[column].isin(values)]
    return rows


@dataclass(frozen=True)
class Difference:
  """An estimator's score less the chain rule's, as the summary holds it."""

  arm: object
  mean: float
  se: float | None
  units: float


@dataclass(frozen=True)
class Tabular:
  """A LaTeX table: its file, its columns, its lines, what its numbers are."""

  name: str
  columns: str
  lines: list[str]
  note: str


def spell(key: dict[str, object]) -> str:
  """``key`` as a message names it."""
  return ", ".join(
    f"{column} = {' or '.join(map(str, v)) if isinstance(v, list) else v}"
    for column, v in key.items()
  )


@cache
def load(folder: Path, name: str) -> Table:
  """The table ``name`` of ``folder``."""
  path = folder / name
  if not path.exists():
    raise SystemExit(f"{folder} has no {name}")
  return Table(name, pd.read_csv(path))


def number(value: float) -> str:
  """``value`` at three decimals in math mode, without a negative zero."""
  text = f"{value:.3f}"
  return f"${text.lstrip('-') if float(text) == 0.0 else text}$"


def upper(label: str) -> str:
  """``label`` with a capital, the rest as it is."""
  return label[0].upper() + label[1:]


def row(cells: Sequence[str]) -> str:
  """One row of a table."""
  return " & ".join(cells) + r" \\"


def stacked(labels: Sequence[str]) -> list[str]:
  """Two header rows, each label split at its last space."""
  parts = [label.rpartition(" ") for label in labels]
  return [row([p[0] for p in parts]), row([p[2] for p in parts])]


def spanning(label: str, first: int, last: int) -> list[str]:
  """A header over the columns ``first`` to ``last``, with its rule."""
  over = rf"\multicolumn{{{last - first + 1}}}{{c}}{{{label}}} \\"
  return [
    " & ".join([""] * (first - 1) + [over]),
    rf"\cmidrule(l){{{first}-{last}}}",
  ]


def body(rows: Sequence[Sequence[str]], labels: int, space: str) -> list[str]:
  """The rows, each of the first ``labels`` cells only where it changes.

  ``space`` is set between two rows whose first cells differ.
  """
  lines: list[str] = []
  before: list[str] = []
  for cells in rows:
    if before and cells[0] != before[0]:
      lines.append(space)
    shown = [
      "" if before[: i + 1] == list(cells[: i + 1]) else cells[i]
      for i in range(labels)
    ]
    lines.append(row([*shown, *cells[labels:]]))
    before = list(cells)
  return lines


def needed(args: argparse.Namespace, d: object) -> int:
  """The repetitions of every entry at the dimension ``d`` (``--units``)."""
  counts = dict(
    text.split("=") if "=" in text else ("", text) for text in args.units
  )
  return int(counts.get(str(d), counts.get("", "10")))


def enough(
  args: argparse.Namespace,
  units: float,
  key: dict[str, object],
  what: str = "",
) -> None:
  """Stop at an entry over other than the repetitions it needs."""
  if units != needed(args, key["d"]):
    raise SystemExit(
      f"{units:g} repetitions instead of {needed(args, key['d'])} with "
      f"{what}{spell(key)} (option --units)"
    )


def omitted(args: argparse.Namespace, key: dict[str, object]) -> bool:
  """Whether ``--left-out`` names the vine at ``key``.

  Stops if the summary holds this vine after all, so that no result is
  hidden behind a dash.
  """
  at = f"{key['backend']}:{key['d']}"
  if not {at, f"{at}:{key['n']}"} & set(args.left_out):
    return False
  levels = load(args.summary, "figure_s1a.csv")
  own = {**key, "arm": args.vine_arm}
  if levels.has(**own) and levels.entry(**own)["units"] > 0:
    raise SystemExit(f"the summary holds what --left-out names: {spell(own)}")
  return True


def level(
  args: argparse.Namespace, table: Table, column: str, **key: object
) -> float:
  """The number in ``column`` of the one row at ``key``, if it is finished."""
  value, units = table.read(column, "units", **key)
  enough(args, units, key)
  return value


def cell(
  args: argparse.Namespace,
  found: Difference,
  gap: float | None,
  key: dict[str, object],
) -> str:
  """The cell of one difference, unless it is not that of the levels.

  ``gap`` is the difference of the two levels, or None if they are over
  other repetitions than ``found``, which only an unfinished run has.
  """
  enough(args, found.units, key, "the difference of ")
  if gap is not None and abs(gap - found.mean) > 1e-6:
    raise SystemExit(
      f"the summary's difference is {found.mean:g} with {spell(key)}, and "
      f"that of its levels {gap:g}"
    )
  se = TODO if found.se is None else f"{found.se:.3f}"
  return rf"{number(found.mean)} \se{{{se}}}"


def differences(
  args: argparse.Namespace,
  levels: Table,
  key: dict[str, object],
  found: Sequence[Difference],
) -> list[str]:
  """The cells of ``found``, each less the chain rule's level at ``key``."""
  chain, chain_units = levels.read("mean", "units", **key, arm="chain")
  cells = []
  for one in found:
    own, units = levels.read("mean", "units", **key, arm=one.arm)
    same = units == chain_units == one.units
    gap = own - chain if same else None
    cells.append(cell(args, one, gap, {**key, "arm": one.arm}))
  return cells


def independence(
  args: argparse.Namespace, levels: Table, key: dict[str, object]
) -> Difference:
  """The independence copula less the chain rule, in the i.i.d. simulations.

  Summaries made before December 28, 2026 lack its rows in Table S1-d.
  """
  paired = load(args.summary, "table_s1d.csv")
  own = {**key, "arm": "independence", "versus": "chain"}
  if args.allow_missing and not paired.has(**own):
    mean, units = levels.read("mean", "units", **key, arm="independence")
    (chain,) = levels.read("mean", **key, arm="chain")
    return Difference("independence", mean - chain, None, units)
  return Difference("independence", *paired.read("mean", "se", "units", **own))


def iid_cells(args: argparse.Namespace, key: dict[str, object]) -> list[str]:
  """The chain rule's divergence, then the differences from it."""
  levels = load(args.summary, "figure_s1a.csv")
  if omitted(args, key):
    vine = [DASH]
  else:
    # The summary takes the chain rule less the vine.
    mean, se, units = load(args.summary, args.vine_table).read(
      "mean", "se", "units", **key, arm=args.vine_arm
    )
    own = Difference(args.vine_arm, -mean, se, units)
    vine = differences(args, levels, key, [own])
  found = []
  constant = load(args.summary, "table_s1d.csv")
  for arm in ("constant-vine", "constant-gaussian"):
    at = {**key, "arm": arm, "versus": "chain"}
    found.append(Difference(arm, *constant.read("mean", "se", "units", **at)))
  found.append(independence(args, levels, key))
  chain = level(args, levels, "mean", **key, arm="chain")
  return [number(chain), *vine, *differences(args, levels, key, found)]


def iid_header(args: argparse.Namespace, labels: Sequence[str]) -> list[str]:
  """The header of ``iid`` and ``iid-all``, whose first cells are ``labels``."""
  estimators = [
    ESTIMATORS["chain"],
    args.vine_name,
    ESTIMATORS["constant-vine"],
    ESTIMATORS["constant-gaussian"],
    ESTIMATORS["independence"],
  ]
  first = len(labels) + 2
  return [
    *spanning("Difference from the chain rule", first, first + 3),
    *stacked([*labels, *map(upper, estimators)]),
  ]


def iid_note(args: argparse.Namespace) -> str:
  """What the numbers of ``iid`` and ``iid-all`` are."""
  return (
    f"{METRICS[args.metric]}: the chain rule's, then every other estimator's "
    "less the chain rule's, paired, with its standard error."
  )


def iid(args: argparse.Namespace) -> Tabular:
  """Process by dimension, for one learner and one ``n``."""
  rows = []
  for process, name in PROCESSES.items():
    for d in args.d:
      key = {
        "dgp": process,
        "d": d,
        "n": args.n,
        "backend": args.learner,
        "metric": args.metric,
      }
      rows.append([name, f"${d}$", *iid_cells(args, key)])
  return Tabular(
    f"iid_{args.learner}_n{args.n}_{args.metric}",
    "@{}lrrrrrr@{}",
    [
      *iid_header(args, ["Process", "$d$"]),
      r"\midrule",
      *body(rows, 1, r"\addlinespace"),
    ],
    iid_note(args),
  )


def iid_all(args: argparse.Namespace) -> Tabular:
  """Process by dimension by ``n``, one block per learner."""
  lines = iid_header(args, ["Process", "$d$", "$n$"])
  for learner in args.learner:
    rows = []
    for process, name in PROCESSES.items():
      for d in args.d:
        for n in args.n:
          key = {
            "dgp": process,
            "d": d,
            "n": n,
            "backend": learner,
            "metric": args.metric,
          }
          rows.append([name, f"${d}$", f"${n}$", *iid_cells(args, key)])
    lines += [
      r"\midrule",
      rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{LEARNERS[learner]}}}}} \\",
      *body(rows, 2, r"\addlinespace[2pt]"),
    ]
  some = [] if args.learner == list(LEARNERS) else args.learner
  return Tabular(
    "_".join(["iid_all", *some, args.metric]),
    "@{}lrrrrrrr@{}",
    lines,
    iid_note(args),
  )


def referenced(
  args: argparse.Namespace, d: int, arm: list[str]
) -> Table | None:
  """The rows of Table S1-c whose reference is ``arm`` with TabPFN-3.

  A reference less itself is zero, with standard error zero, which tells the
  references apart whatever column or file separates them. None if ``arm``
  is no reference at ``d``.
  """
  whole = "table_s1c.csv" if len(args.n) > 1 else "table_s1c_n.csv"
  for name in args.references or [whole]:
    rows = load(args.summary, name).rows
    if "n" in rows.columns:
      rows = rows[rows["n"].isin(args.n)]
    extra = [column for column in rows.columns if column not in S1C_COLUMNS]
    parts = (
      [part for _, part in rows.groupby(extra, dropna=False)]
      if extra
      else [rows]
    )
    for part in parts:
      own = part[
        (part["dgp"] == "all")
        & (part["d"] == d)
        & (part["backend"] == FIRST_LEARNER)
        & (part["metric"] == args.metric)
        & part["arm"].isin(arm)
      ]
      if len(own) == 1 and not own[["mean", "se"]].to_numpy().any():
        return Table(name, part)
  return None


def pooled(
  args: argparse.Namespace, d: int, learner: str, arm: list[str]
) -> float:
  """A level over the processes and ``n``.

  It is the mean of the committed means, which all have as many repetitions.
  """
  levels = load(args.summary, "figure_s1a.csv")
  read = [
    levels.read(
      "mean",
      "units",
      dgp=process,
      d=d,
      n=n,
      backend=learner,
      metric=args.metric,
      arm=arm,
    )
    for process in PROCESSES
    for n in args.n
  ]
  for _, units in read:
    enough(args, units, {"backend": learner, "d": d, "arm": arm})
  return sum(mean for mean, _ in read) / len(read)


def learners(args: argparse.Namespace) -> Tabular:
  """TabPFN-3's level by dimension and decomposition, and the others' less it."""
  rows = []
  for d in args.d:
    for arm, name in (
      (["chain"], ESTIMATORS["chain"]),
      (args.vine_arm, args.vine_name),
    ):
      level = pooled(args, d, FIRST_LEARNER, arm)
      cells = len(PROCESSES) * len(args.n) * needed(args, d)
      table = referenced(args, d, arm)
      if table is None and not args.allow_missing:
        raise SystemExit(
          f"no difference from the {name} with {LEARNERS[FIRST_LEARNER]} at "
          f"d = {d}: the summary needs it as a reference (--allow-missing "
          "takes the difference of the levels, with TODO for its standard "
          "error)"
        )
      shown = [f"${d}$", upper(name), number(level)]
      for learner in LEARNERS:
        if learner == FIRST_LEARNER:
          continue
        if arm != ["chain"]:
          at = {"d": d, "backend": learner, "metric": args.metric}
          gone = {
            omitted(args, {"dgp": process, "n": n, **at})
            for process in PROCESSES
            for n in args.n
          }
          if gone == {True}:
            shown.append(DASH)
            continue
          if len(gone) > 1:
            raise SystemExit(
              f"--left-out names a part of the sample sizes of "
              f"{LEARNERS[learner]} at d = {d}, over which this table is a mean"
            )
        own = pooled(args, d, learner, arm)
        key = {
          "dgp": "all",
          "d": d,
          "backend": learner,
          "metric": args.metric,
          "arm": arm,
        }
        if table is None:
          found = Difference(arm, own - level, None, needed(args, d))
        else:
          mean, se, units, count = table.read(
            "mean", "se", "units", "cells", **key
          )
          if count != cells:
            raise SystemExit(
              f"{table.name} pools {count:g} cells instead of {cells} with "
              f"{spell(key)}: it is not over the processes and n of the levels"
            )
          found = Difference(arm, mean, se, units)
        shown.append(cell(args, found, own - level, key))
      rows.append(shown)
  others = [name for key, name in LEARNERS.items() if key != FIRST_LEARNER]
  first = LEARNERS[FIRST_LEARNER]
  size = [f"n{n}" for n in args.n] if len(args.n) == 1 else []
  return Tabular(
    "_".join(["learners", *size, args.metric]),
    "@{}rlrrr@{}",
    [
      *spanning(f"Difference from {first}", 4, 5),
      row(["$d$", "Decomposition", first, *others]),
      r"\midrule",
      *body(rows, 1, r"\addlinespace"),
    ],
    f"{METRICS[args.metric]}, over the processes and n = "
    f"{', '.join(map(str, args.n))}: {first}'s, then every other learner's "
    f"less {first}'s with the same decomposition, paired, with its standard "
    "error.",
  )


def forecasting(args: argparse.Namespace) -> Tabular:
  """Learner by context length, for one dimension.

  The divergence of the margins is a part of the joint one only, so that the
  table at the true PITs has no such column.
  """
  levels = load(args.summary, "table_s3a.csv")
  split = load(args.summary, "table_s3_split.csv")
  paired = load(args.summary, "table_s3a_constant.csv")
  margins = args.metric == "kl"
  over, _, under = upper(args.vine_name).rpartition(" ")
  # The columns before those of independence.
  left = 2 if margins else 1
  lines = [
    " & " * left
    + r"\multicolumn{2}{c}{Independence} & & "
    + r"\multicolumn{4}{c}{Difference from the chain rule} \\",
    rf"\cmidrule(lr){{{left + 1}-{left + 2}}}",
    rf"\cmidrule(l){{{left + 4}-{left + 7}}}",
    " & " * (left + 2)
    + rf"Chain & {over} & Constant & "
    + r"\multicolumn{2}{c}{Constant, recalibrated} \\",
    rf"\cmidrule(l){{{left + 6}-{left + 7}}}",
    row(
      [
        "Learner",
        *(["Margins"] if margins else []),
        "plain",
        "recal.",
        "rule",
        under,
        "vine",
        "vine",
        "Gaussian",
      ]
    ),
  ]
  for length in args.context_length:
    lines += [
      r"\midrule",
      rf"\multicolumn{{{left + 7}}}{{@{{}}l}}{{\emph{{$L = {length}$}}}} \\",
    ]
    for learner, name in SERIES_LEARNERS.items():
      cells = {
        "d": args.d,
        "context_length": length,
        "native_levels": "native",
        "backend": learner,
      }
      key = {**cells, "metric": args.metric}
      shown = [
        level(args, levels, "mean", **key, arm=arm)
        for arm in ("independence", "recal", "chain")
      ]
      if margins:
        margin = level(args, split, "margin_kl", **cells, arm="chain")
        shown.insert(0, margin)
      # The summary takes the chain rule less the vine.
      mean, se, units = paired.read(
        "mean", "se", "units", **key, quantity=f"chain - {args.vine_arm}"
      )
      found = [Difference(args.vine_arm, -mean, se, units)]
      for arm in (
        "constant-vine",
        "constant-recal-vine",
        "constant-recal-gaussian",
      ):
        at = {**key, "quantity": f"{arm} - chain"}
        found.append(Difference(arm, *paired.read("mean", "se", "units", **at)))
      lines.append(
        row([name, *map(number, shown), *differences(args, levels, key, found)])
      )
  first = "that of the margins alone, that" if margins else "that"
  return Tabular(
    f"forecasting_d{args.d}_{args.metric}",
    "@{}l" + "r" * (left + 6) + "@{}",
    lines,
    f"{METRICS[args.metric]}: {first} of both forms of independence and of "
    "the chain rule, then every other estimator's less the chain rule's, "
    "paired, with its standard error.",
  )


def application(args: argparse.Namespace) -> Tabular:
  """Estimator by score, for one context length."""
  table = load(args.summary, "table_a1a_supplement.csv")
  arms = {
    args.vine_arm: args.vine_name,
    "chain": "single order",
    args.structure_arm: "single structure",
    "constant-vine": ESTIMATORS["constant-vine"],
    "constant-gaussian": ESTIMATORS["constant-gaussian"],
    "recal": ESTIMATORS["recal"],
    "independence": ESTIMATORS["independence"],
  }
  # Nothing is drawn from these, so that they have a log score only.
  undrawn = {"chain", args.structure_arm, "recal"}
  key = {"context_length": args.context_length}
  chain = {
    score: table.read("mean", "units", **key, score=score, arm="chain-mixture")
    for score in SCORES
  }
  lines = [
    *stacked(["", *SCORES.values()]),
    r"\midrule",
    row([upper(ESTIMATORS["chain"]), *(number(m) for m, _ in chain.values())]),
    r"\addlinespace",
    r"\multicolumn{6}{@{}l}{\emph{Difference from the chain rule}} \\",
  ]
  for i, (arm, name) in enumerate(arms.items()):
    means, intervals = [upper(name)], [""]
    for score, (level, stations) in chain.items():
      at = {**key, "score": score, "arm": arm}
      absent = score != "joint_nll" and arm in undrawn
      if absent or table.entry(**at).get("note") == "not computed":
        means.append(DASH)
        intervals.append("")
        continue
      own, units, mean, low, high = table.read(
        "mean",
        "chain_pairs",
        "diff_chain_mean",
        "diff_chain_low",
        "diff_chain_high",
        **at,
      )
      if units != stations:
        raise SystemExit(f"{units:g} of {stations:g} stations with {spell(at)}")
      if abs(own - level - mean) > 1e-6:
        raise SystemExit(
          f"the summary's difference is {mean:g} with {spell(at)}, and that "
          f"of its levels {own - level:g}"
        )
      means.append(number(mean))
      # A bound keeps the sign of a zero, which says on which side it is.
      intervals.append(rf"{{\scriptsize$[{low:.3f}, {high:.3f}]$}}")
    if i:
      lines.append(r"\addlinespace[2pt]")
    lines.append(row(means))
    if any(intervals):
      lines.append(row(intervals))
  counts = " or ".join(f"{n:g}" for n in sorted({n for _, n in chain.values()}))
  return Tabular(
    f"application_L{args.context_length}",
    "@{}lccccc@{}",
    lines,
    f"Mean score of the chain rule over {counts} stations, then every other "
    "estimator's less the chain rule's, with its 95% interval; negatively "
    "oriented scores.",
  )


COMMANDS: dict[str, Callable[[argparse.Namespace], Tabular]] = {
  "iid": iid,
  "iid-all": iid_all,
  "learners": learners,
  "forecasting": forecasting,
  "application": application,
}


def source(folder: Path) -> tuple[str, str]:
  """The folder's path in its repository and the last commit that changed it.

  A folder that differs from its last commit is refused, since the paper's
  numbers come from committed outputs.
  """

  def git(*command: str) -> str:
    done = subprocess.run(
      ["git", "-C", str(folder), *command],
      capture_output=True,
      text=True,
      check=False,
    )
    if done.returncode:
      raise SystemExit(f"git fails in {folder}: {done.stderr.strip()}")
    return done.stdout.strip()

  if not folder.is_dir():
    raise SystemExit(f"{folder} is not a folder")
  if git("status", "--porcelain", "--", "."):
    raise SystemExit(f"{folder} differs from its last commit")
  commit = git("log", "-1", "--abbrev=7", "--format=%h", "--", ".")
  if not commit:
    raise SystemExit(f"no commit holds {folder}")
  return git("rev-parse", "--show-prefix").rstrip("/"), commit


def spelled(args: argparse.Namespace, folder: str) -> str:
  """The command, with every option, run from the root of the repository."""
  words = ["python", "scripts/paper/tables.py", args.command]
  given = {**vars(args), "summary": folder, "out": "TABLES"}
  for name, short in SHORT.items():
    value = given.get(name)
    if value is None or value is False or value == []:
      continue
    values = value if isinstance(value, list) else [value]
    words += [short, *([] if value is True else map(str, values))]
  return shlex.join(words)


def write(args: argparse.Namespace) -> Path:
  """Write the table of ``args`` and return its file."""
  folder, commit = source(args.summary)
  table = COMMANDS[args.command](args)
  lines = [
    f"% Source: npcc {folder} (commit {commit}).",
    f"% Command: {spelled(args, folder)}",
    f"% {table.note}",
    rf"\begin{{tabular}}{{{table.columns}}}",
    *(f"  {line}".rstrip() for line in (r"\toprule", *table.lines)),
    r"  \bottomrule",
    r"\end{tabular}%",
  ]
  path = Path(args.out) / f"{table.name}.tex"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text("\n".join(lines) + "\n")
  return path


def flags(name: str) -> tuple[str, str]:
  """The two spellings of the option ``name``."""
  return SHORT[name], "--" + name.replace("_", "-")


def units(text: str) -> str:
  """A value of ``--units``: ``10``, or ``20=5`` for d = 20 alone."""
  if not re.fullmatch(r"(\d+=)?\d+", text):
    raise argparse.ArgumentTypeError(f"{text!r} is neither N nor D=N")
  return text


def setting(text: str) -> str:
  """A value of ``--left-out``: ``nori:10``, or ``nori:10:500`` for one n."""
  learner, *sizes = text.split(":")
  if learner not in LEARNERS or not re.fullmatch(
    r"\d+(:\d+)?", ":".join(sizes)
  ):
    raise argparse.ArgumentTypeError(
      f"{text!r} is neither LEARNER:D nor LEARNER:D:N"
    )
  return text


def parse(argv: list[str] | None) -> argparse.Namespace:
  """The command and its options."""
  parser = argparse.ArgumentParser(
    description="Write the paper's tables from the committed summary tables.",
    allow_abbrev=False,
  )
  commands = parser.add_subparsers(dest="command", required=True)
  helps = {
    "iid": "i.i.d. simulations, one learner and one n",
    "iid-all": "i.i.d. simulations, every learner and n",
    "learners": "the learners of the i.i.d. simulations",
    "forecasting": "forecasting simulations, one dimension",
    "application": "weather stations, one context length",
  }
  made = {
    name: commands.add_parser(name, help=text, allow_abbrev=False)
    for name, text in helps.items()
  }
  some, single = made["iid-all"], made["iid"]
  learner, series = made["learners"], made["forecasting"]
  weather = made["application"]
  iid_ones = (single, some, learner)

  for command in made.values():
    command.add_argument(
      *flags("summary"),
      type=Path,
      required=True,
      help="the committed folder of summary tables",
    )
    command.add_argument(
      *flags("out"),
      type=Path,
      required=True,
      help="the folder to write the table into",
    )
    command.add_argument(
      *flags("vine_name"),
      default=ESTIMATORS["onedir"],
      help="the paper's name of the vine",
    )
  single.add_argument(
    *flags("learner"), choices=list(LEARNERS), default=FIRST_LEARNER
  )
  some.add_argument(
    *flags("learner"),
    choices=list(LEARNERS),
    nargs="+",
    default=list(LEARNERS),
  )
  single.add_argument(*flags("n"), type=int, default=1000)
  for command in (some, learner):
    command.add_argument(
      *flags("n"), type=int, nargs="+", default=[500, 1000, 2000]
    )
  for command in (single, some):
    command.add_argument(
      *flags("vine_table"),
      default="table_s1b_onedir.csv",
      help="the table of the chain rule less the vine",
    )
  learner.add_argument(
    *flags("references"),
    nargs="+",
    default=[],
    help="the tables of the differences from TabPFN-3 (default: table_s1c.csv, "
    "or table_s1c_n.csv for a single n)",
  )
  for command in (some, learner):
    command.add_argument(
      *flags("left_out"),
      type=setting,
      nargs="+",
      default=[],
      help="where no vine was fitted by design: LEARNER:D or LEARNER:D:N",
    )
  single.set_defaults(left_out=[])
  for command in iid_ones:
    command.add_argument(*flags("d"), type=int, nargs="+", default=[5, 10])
    command.add_argument(
      *flags("vine_arm"),
      nargs="+",
      default=["vine-folds10-onedir"],
      help="the vine's label, one per training if it changes with d",
    )
    command.add_argument(
      *flags("allow_missing"),
      action="store_true",
      help="write TODO for a standard error that no table holds",
    )
  series.add_argument(*flags("d"), type=int, default=3)
  series.add_argument(
    *flags("context_length"), type=int, nargs="+", default=[365, 730]
  )
  series.add_argument(*flags("vine_arm"), default="vine-onedir")
  for command in (*iid_ones, series):
    command.add_argument(
      *flags("metric"),
      choices=list(METRICS),
      default="kl",
      help="at the fitted PITs (kl) or at the true ones (copula_kl)",
    )
    command.add_argument(
      *flags("units"),
      type=units,
      nargs="+",
      default=["10"],
      help="the repetitions of every entry, with D=N for another number at d",
    )
  weather.add_argument(*flags("context_length"), type=int, default=730)
  weather.add_argument(*flags("vine_arm"), default="vine-mixture")
  weather.add_argument(
    *flags("structure_arm"),
    default="vine",
    help="the label of the vine on a single structure",
  )
  args = parser.parse_args(argv)
  for text in getattr(args, "left_out", []):
    learner_name, d, *n = text.split(":")
    shown = getattr(args, "learner", list(LEARNERS))
    if (
      learner_name not in shown
      or int(d) not in args.d
      or not {int(size) for size in n} <= set(args.n)
    ):
      parser.error(f"--left-out names no entry of the table: {text}")
  return args


def main(argv: list[str] | None = None) -> int:
  """Write one table and print its path."""
  print(write(parse(argv)))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
