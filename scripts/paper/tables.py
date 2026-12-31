r"""Write the paper's tables from the committed summary tables.

Each command reads the committed tables of one summary, from one folder or
several, and writes one LaTeX ``tabular`` into the folder ``--out``, for the
paper to ``\input`` inside a ``table`` that has the caption::

    python scripts/paper/tables.py iid --summary S1 --out TABLES
    python scripts/paper/tables.py iid-all --summary S1 --out TABLES
    python scripts/paper/tables.py learners --summary S1 --out TABLES
    python scripts/paper/tables.py vines --summary S1 --out TABLES
    python scripts/paper/tables.py covariates --summary NOZ --out TABLES
    python scripts/paper/tables.py pseudo-observations --summary S4 --out TABLES
    python scripts/paper/tables.py unconditional --summary S2 --out TABLES
    python scripts/paper/tables.py corrected --summary S3/d3 S3/d5 --out TABLES
    python scripts/paper/tables.py versions --summary P/d3 P/d5 --out TABLES
    python scripts/paper/tables.py forecasting --summary S3 --out TABLES
    python scripts/paper/tables.py application --summary A1 --out TABLES
    python scripts/paper/tables.py same-margins --summary A1 --out TABLES
    python scripts/paper/tables.py tau-change --summary TAU --out TABLES
    python scripts/paper/tables.py tau-checks --summary TAU --out TABLES
    python scripts/paper/tables.py confirmation --summary A B --out TABLES
    python scripts/paper/tables.py confirmation-tau --summary A B --out TABLES
    python scripts/paper/tables.py confirmation-draws --summary A B --out TABLES

``iid`` compares the estimators of the i.i.d. simulations for one learner
and one ``n``, ``iid-all`` for all of them; ``learners`` compares the
learners, ``vines`` the versions of the vine, and ``covariates`` the chain rule
without covariates with the one that has them. ``pseudo-observations`` compares
in-sample ones, and for the vine fewer folds, with those of the main design.
``unconditional`` is the table of the simulations whose covariates are fixed.
``corrected`` is the table of the simulated series, and
``application`` that of the weather stations, where ``same-margins`` compares
the copulas on the same draws of each variable, ``tau-change`` the change of
Kendall's tau that they predict between days with the change observed, and
``tau-checks`` what becomes of that comparison under four variations. In all,
TabPFN-3 corrects the margins of a time series learner and fits the copulas.
In the first version of
that estimator, the margins' own learner fitted the copulas: ``forecasting`` is
its table of the simulated series, ``application`` gives that of the stations
from the first version's folder, and ``versions`` compares the copula steps
between the two.

No number is typed here and no standard error is computed. Every difference
is an estimator's score less the chain rule's, so that a positive one favors
the chain rule; between learners, it is a learner's less TabPFN-3's, and
between versions, a version's less that of the first one's chain rule, or, in
``vines``, that of the paper's vine. The summary takes some of them the other way around, so each is checked against
the two levels it is the difference of. ``application --from-vine`` takes the
differences from the vine, and ``same-margins`` between the estimators that its
blocks name. The inputs of ``versions``, ``covariates`` and ``same-margins``
hold no levels: the versions are checked through a third estimator, and the
others' differences are taken as they are. What a table
lacks stops the script, with the name of the table and of the row, and so does
a level or a difference over other than ``--units`` repetitions: rows of an
unfinished run do not reach the paper. A vine or a version that was never
fitted by design is a dash, but only where ``--left-out`` names it and the
summary lacks it. So is a vine whose repetitions are not all in yet, where
``--pending`` names it, and the file then says so in a TODO comment.
``application`` writes the number of stations in its file.

The three ``confirmation`` commands set January to September 2021 (A) beside
the same months of 2022 (B), whose five claims were fixed before any forecast
of 2022. Their differences are improvements: how much lower the score of the
estimator that a block names is than that of the row's. ``confirmation
--readings FILE`` also writes, for every comparison, whether its interval is
above zero with each of the bootstrap's three seeds, and prints whether each
claim holds, so that nobody judges this by eye.

A file starts with its sources, the last commit that changed each, and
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
from itertools import product
from pathlib import Path

import pandas as pd
from paper_labels import (
  CONSTANT_PROCESS,
  ESTIMATORS,
  LEARNERS,
  PROCESSES,
  SERIES_LEARNERS,
)

#: The learner that the others are compared with.
FIRST_LEARNER = "tabpfn-quantiles"

#: The independence copula on margins that TabPFN-3 has not corrected.
UNCORRECTED = "independence-uncorrected"

#: The constant vine on the margins that TabPFN-3 corrects, in the pilot.
CORRECTED_VINE = "constant-recal-vine-tabpfn"

#: The copula steps that the pilot compares, all but the constant vine a chain
#: rule fitted by TabPFN-3: by what they do to the margins, then by the label
#: in the pilot's tables, the letter that the paper gives them and what their
#: regressions read beside copula variables.
VERSIONS: dict[str, dict[str, str]] = {
  "Margins as they are forecast": {
    "pilot-a": "(a) Covariates",
    "pilot-b": "(b) Covariates, last seven days",
    "pilot-c": "(c) No covariates",
  },
  "Margins corrected by their own learner": {
    "pilot-d-stored": "(d) Covariates",
    "pilot-e-stored": "(e) No covariates",
  },
  "Margins corrected by TabPFN-3": {
    "pilot-d-tabpfn": "(d) Covariates",
    "pilot-e-tabpfn": "(e) No covariates",
    CORRECTED_VINE: "Constant vine",
  },
  "Margins corrected by TabPFN-3, copula features untransformed": {
    "pilot-d-tabpfn-raw": "(d) Covariates",
    "pilot-e-tabpfn-raw": "(e) No covariates",
  },
}

#: The paper's names of the vines, by the end of their labels.
VINES = {end: ESTIMATORS[end] for end in ("orders", "onedir")}

#: The application's pairs of variables, by their names in its tables.
PAIRS: dict[str, str] = {
  "obs:air_temperature-obs:relative_humidity": r"$T$, $\mathit{RH}$",
  "obs:air_temperature-obs:surface_air_pressure": "$T$, $p$",
  "obs:relative_humidity-obs:surface_air_pressure": r"$\mathit{RH}$, $p$",
}

#: The checks of the comparison of Kendall's tau, as the paper names them, and
#: whether the observations are simulated.
TAU_CHECKS: dict[str, tuple[str, bool]] = {
  "within months": ("Days ordered within months", False),
  "own margins": ("PITs under own margins", False),
  "constant copula": ("Days from a constant copula", True),
  "own copula": ("Days from the estimator", True),
}

#: The application's context lengths, the main text's first.
CONTEXT_LENGTHS = (730, 365)

#: The first version's table of the application, which no other run writes.
FIRST_APPLICATION = "table_a1a_supplement.csv"

#: The sizes (d, n) of the design with constant dependence.
CONSTANT_SIZES = ((5, 1000), (10, 1000))

#: The constant copulas of the i.i.d. simulations in the main text, and those
#: in the supplement.
REFERENCES = ("constant-vine", "constant-gaussian")
ALL_REFERENCES = (*REFERENCES, "constant-tll-vine")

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
  "pending": "-p",
  "noz": "-z",
  "members": "-k",
  "from_vine": "-f",
  "allow_missing": "-a",
  "margins": "-g",
  "readings": "-e",
}

#: The two periods of the confirmation, in the order of its two folders, and
#: the stride of the days whose draws give Kendall's tau in each.
PERIODS: dict[str, int] = {
  "January to September 2021": 7,
  "January to September 2022": 1,
}

#: The seeds of the bootstrap. The first gives the intervals that are shown.
SEEDS = (2026, 1, 2)

#: What the confirmation compares by the log score: the claim that needs the
#: comparison, if one does, the estimator and what it has to improve on.
CLAIMS: tuple[tuple[int | None, str, str], ...] = (
  (1, "chain", "constant-vine"),
  (1, "chain", "constant-gaussian"),
  (1, "chain", "chain-noz"),
  (None, "chain", "independence"),
  (2, "vine", "constant-vine"),
  (2, "vine", "constant-gaussian"),
  (2, "vine", "chain-noz"),
  (None, "vine", "independence"),
  (None, "vine", "chain"),
  (3, "independence", UNCORRECTED),
)

#: The claims on Kendall's tau of the first of the pairs, by the comparison
#: that decides each of them. The chain rule decides, the vine is beside it.
TAU_CLAIMS = {"all days": 4, "within months": 5}

#: What a comparison's interval says. The last one stands for seeds that do not
#: agree, which counts as not clear.
ABOVE, BELOW, UNCLEAR, LIMIT = (
  "above zero",
  "below zero",
  "not clear",
  "at the limit",
)

#: The days of the comparisons that decide a claim in 2022.
EVERY_DAY = "every day"

#: What marks a difference that is not clear, and the space of the mark where
#: something follows it on the line.
NOT_CLEAR = r"$^{\ast}$"
NO_MARK = r"$\phantom{^{\ast}}$"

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

#: The application's scores and their headers: the log score, then those of the
#: draws.
SCORES: dict[str, str] = {
  "joint_nll": "Log score",
  "energy": "Energy",
  "variogram_centered": "Variogram",
  "crps_dew_point_temperature": "CRPS $T_d$",
  "crps_water_vapor_mixing_ratio": "CRPS $w$",
}

#: What the scores of the draws are multiplied by, to be shown at two decimals:
#: copulas on the same margins differ by less than one percent of them.
DRAWN_TIMES = 100

#: The versions of the vine that ``vines`` compares with the paper's, by their
#: names in Table S1-vines, beside the chain rule.
VERSIONS_OF_VINE: dict[str, str] = {
  "chain": ESTIMATORS["chain"],
  "averaged": ESTIMATORS["averaged"],
  "averaged_cv": "same, normalized",
  "onedir": ESTIMATORS["onedir"],
}

#: The comparisons of the ablation of the pseudo-observations, each with those of
#: the main design: the decomposition, the comparison's name in Table S4-a and
#: its header.
PSEUDO_OBSERVATIONS = (
  ("chain", "insample-folds10", "Chain rule, in-sample"),
  ("vine", "insample-folds10", "Vine, in-sample"),
  ("vine", "folds5-folds10", "Vine, five folds"),
)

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


def gather(args: argparse.Namespace, name: str) -> Table:
  """The table ``name`` of every folder of ``--summary``, put together."""
  parts = [load(folder, name).rows for folder in args.summary]
  return Table(name, pd.concat(parts, ignore_index=True))


def number(value: float, decimals: int = 3) -> str:
  """``value`` in math mode, without a negative zero."""
  text = f"{value:.{decimals}f}"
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


def grouped(
  labels: Sequence[str], groups: Sequence[str], names: Sequence[str]
) -> list[str]:
  """A header of the columns ``names`` under each of ``groups``.

  ``labels`` are the headers of the columns before them.
  """
  size = len(names)
  over, rules = [""] * len(labels), []
  for i, group in enumerate(groups):
    over.append(rf"\multicolumn{{{size}}}{{c}}{{{group}}}")
    trim = "lr" if i + 1 < len(groups) else "l"
    first = len(labels) + 1 + i * size
    rules.append(rf"\cmidrule({trim}){{{first}-{first + size - 1}}}")
  under = [*labels, *(name for _ in groups for name in names)]
  return [row(over), " ".join(rules), row(under)]


def by_learner(dims: Sequence[int]) -> list[str]:
  """The header of one column per learner of the margins under each ``d``."""
  groups = [f"$d = {d}$" for d in dims]
  return grouped([""], groups, list(SERIES_LEARNERS.values()))


def broken(label: str) -> tuple[str, str]:
  """``label`` over the two lines of a row, the second empty if it is short.

  It breaks after its comma or before "without".
  """
  if found := re.search(r"(?<=,) | (?=without )", label):
    return label[: found.start()], label[found.end() :]
  return label, ""


def apart(cells: Sequence[str]) -> tuple[list[str], list[str]]:
  """The numbers of ``cells`` and their standard errors, for the line below.

  Six columns with both on one line are wider than the paper's text.
  """
  parts = [cell.partition(" ") for cell in cells]
  return [part[0] for part in parts], [part[2] for part in parts]


def two_lines(label: str, cells: Sequence[str]) -> list[str]:
  """A row with each standard error below its number."""
  first, second = broken(label)
  numbers, errors = apart(cells)
  return [row([first, *numbers]), row([second, *errors])]


def block(title: str, columns: int) -> str:
  """A line over all ``columns`` that names the rows below it."""
  return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"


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
  """Whether ``--left-out`` or ``--pending`` names the vine at ``key``.

  Stops if the summary holds this vine after all, or all repetitions of a
  pending one, so that no result is hidden behind a dash.
  """
  at = f"{key['backend']}:{key['d']}"
  names = {at, f"{at}:{key['n']}"}
  gone, pending = names & set(args.left_out), names & set(args.pending)
  if not gone and not pending:
    return False
  levels = load(args.summary, "figure_s1a.csv")
  own = {**key, "arm": args.vine_arm}
  units = levels.entry(**own)["units"] if levels.has(**own) else 0
  if gone and units > 0:
    raise SystemExit(f"the summary holds what --left-out names: {spell(own)}")
  if pending and units >= needed(args, key["d"]):
    raise SystemExit(
      f"the summary holds all that --pending names: {spell(own)}"
    )
  return True


def agree(
  mean: float,
  other: float,
  key: dict[str, object],
  origin: str = "that of its levels",
) -> None:
  """Stop at a difference that other numbers of the summary contradict."""
  if abs(other - mean) > 1e-6:
    raise SystemExit(
      f"the summary's difference is {mean:g} with {spell(key)}, and "
      f"{origin} {other:g}"
    )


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
  if gap is not None:
    agree(found.mean, gap, key)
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


def iid_cells(
  args: argparse.Namespace,
  key: dict[str, object],
  references: Sequence[str] = REFERENCES,
) -> list[str]:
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
  for arm in references:
    at = {**key, "arm": arm, "versus": "chain"}
    found.append(Difference(arm, *constant.read("mean", "se", "units", **at)))
  found.append(independence(args, levels, key))
  chain = level(args, levels, "mean", **key, arm="chain")
  return [number(chain), *vine, *differences(args, levels, key, found)]


def iid_header(
  args: argparse.Namespace,
  labels: Sequence[str],
  references: Sequence[str] = REFERENCES,
) -> list[str]:
  """The header of ``iid`` and ``iid-all``, whose first cells are ``labels``."""
  estimators = [
    ESTIMATORS["chain"],
    args.vine_name,
    *(ESTIMATORS[arm] for arm in references),
    ESTIMATORS["independence"],
  ]
  first = len(labels) + 2
  return [
    *spanning(
      "Difference from the chain rule", first, first + len(references) + 1
    ),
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
  """Process by dimension by ``n``, one block per learner.

  It also has the nonparametric vine, which the main text leaves out.
  """
  lines = iid_header(args, ["Process", "$d$", "$n$"], ALL_REFERENCES)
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
          cells = iid_cells(args, key, ALL_REFERENCES)
          rows.append([name, f"${d}$", f"${n}$", *cells])
    lines += [
      r"\midrule",
      block(LEARNERS[learner], 6 + len(ALL_REFERENCES)),
      *body(rows, 2, r"\addlinespace[2pt]"),
    ]
  some = [] if args.learner == list(LEARNERS) else args.learner
  return Tabular(
    "_".join(["iid_all", *some, args.metric]),
    "@{}lrr" + "r" * (3 + len(ALL_REFERENCES)) + "@{}",
    lines,
    iid_note(args),
  )


def vines(args: argparse.Namespace) -> Tabular:
  """The versions of the vine and the chain rule, less the paper's vine.

  One row per learner and dimension, over the processes and ``n``, and one
  block per divergence. A version whose number the summary withholds, with a
  note that says why, is a dash: the normalization needs an estimate of the
  integral that is not usable in enough samples.
  """
  table = load(args.summary, "table_s1_vines.csv")
  own_name = ESTIMATORS["orders"]
  lines = [
    *spanning(f"Difference from the {own_name}", 4, 3 + len(VERSIONS_OF_VINE)),
    *stacked(
      [
        "Learner",
        "$d$",
        *map(upper, [own_name, *VERSIONS_OF_VINE.values()]),
      ]
    ),
  ]
  for metric, title in METRICS.items():
    rows = []
    for learner in args.learner:
      for d in args.d:
        key = {"backend": learner, "d": d, "metric": metric}
        own = {**key, "vine_version": "orders"}
        if f"{learner}:{d}" in args.left_out:
          # The other versions may be there: all of them are compared with it.
          if table.has(**own) and pd.notna(table.entry(**own)["mean"]):
            raise SystemExit(
              f"the summary holds what --left-out names: {spell(own)}"
            )
          continue
        paper = level(args, table, "mean", **own)
        whole = table.entry(**own)["cells"]
        cells = [LEARNERS[learner], f"${d}$", number(paper)]
        for name in VERSIONS_OF_VINE:
          at = {**key, "vine_version": name}
          one = table.entry(**at)
          if pd.isna(one["mean"]) and isinstance(one["note"], str):
            cells.append(DASH)
            continue
          mean, se, units, value = table.read(
            "diff_mean", "diff_se", "diff_units", "mean", **at
          )
          same = one["cells"] == one["diff_cells"] == whole
          found = Difference(name, mean, se, units)
          cells.append(cell(args, found, value - paper if same else None, at))
        rows.append(cells)
    lines += [
      r"\midrule",
      block(title, 3 + len(VERSIONS_OF_VINE)),
      *body(rows, 1, r"\addlinespace[2pt]"),
    ]
  return Tabular(
    "vines",
    "@{}lr" + "r" * (1 + len(VERSIONS_OF_VINE)) + "@{}",
    lines,
    f"Both divergences over the processes and n: the {own_name}'s, then "
    "the chain rule's and every other version's less it, paired, with its "
    "standard error.",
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


def unconditional(args: argparse.Namespace) -> Tabular:
  """Process by ``n``, one block per learner, in the unconditional setting.

  The constant copulas and the nonparametric vine estimate the target itself
  there. The table has the paper's vine and its one-direction version.
  """
  levels = load(args.summary, "table_s2.csv")
  vines = load(args.summary, "chain_vine_densities.csv")
  constant = load(args.summary, "table_s2_constant.csv")
  references = ("constant-vine", "constant-gaussian", "constant-tll-vine")
  names = [
    ESTIMATORS["chain"],
    *VINES.values(),
    *(ESTIMATORS[arm] for arm in references),
  ]
  lines = [
    *spanning("Difference from the chain rule", 4, 3 + len(names) - 1),
    *stacked(["Process", "$n$", *map(upper, names)]),
  ]
  for learner, title in LEARNERS.items():
    rows = []
    for process, name in PROCESSES.items():
      for n in args.n:
        key = {
          "dgp": process,
          "d": 5,
          "n": n,
          "backend": learner,
          "metric": args.metric,
        }
        found = []
        for end in VINES:
          arm = f"{args.vine_arm}-{end}"
          # The summary takes the chain rule less the vine.
          mean, se, units = vines.read("mean", "se", "units", **key, vine=arm)
          found.append(Difference(arm, -mean, se, units))
        for arm in references:
          at = {**key, "arm": arm, "versus": "chain"}
          read = constant.read("mean", "se", "units", **at)
          found.append(Difference(arm, *read))
        chain = level(args, levels, "mean", **key, arm="chain")
        cells = differences(args, levels, key, found)
        rows.append([name, f"${n}$", number(chain), *cells])
    lines += [
      r"\midrule",
      block(title, 2 + len(names)),
      *body(rows, 1, r"\addlinespace[2pt]"),
    ]
  return Tabular(
    f"unconditional_{args.metric}",
    "@{}l" + "r" * (1 + len(names)) + "@{}",
    lines,
    iid_note(args),
  )


def covariates(args: argparse.Namespace) -> Tabular:
  """The chain rule without covariates less the one with them.

  Process by dimension, and ``n`` under each divergence. The design with
  constant dependence has a row once an input holds it, whose cells are empty
  at the ``n`` that it does not have. The inputs hold no levels to check the
  differences against, but name the two arms.
  """
  table = gather(args, "chain_noz.csv")
  # The others are pooled over the processes or n.
  rows = table.rows[(table.rows["dgp"] != "all") & (table.rows["n"] != "all")]
  table = Table(table.name, rows.astype({"d": int, "n": int}))
  names = {**PROCESSES, **CONSTANT_PROCESS}
  if unknown := set(table.rows["dgp"]) - set(names):
    raise SystemExit(f"{table.name} has processes without a name: {unknown}")
  lines: list[str] = []
  for process, name in names.items():
    if process in CONSTANT_PROCESS and not table.has(dgp=process):
      continue
    shown = name
    for d in args.d:
      cells = []
      for metric in METRICS:
        for n in args.n:
          key = {
            "dgp": process,
            "d": d,
            "n": n,
            "backend": FIRST_LEARNER,
            "metric": metric,
            "arm": "chain-noz",
            "versus": "chain",
          }
          designed = process in PROCESSES or (d, n) in CONSTANT_SIZES
          if not designed and not table.has(**key):
            cells.append("")
            continue
          mean, se, units = table.read("mean", "se", "units", **key)
          found = Difference("chain-noz", mean, se, units)
          cells.append(cell(args, found, None, key))
      if any(cells):
        numbers, errors = apart(cells)
        if lines:
          lines.append(r"\addlinespace" if shown else r"\addlinespace[2pt]")
        lines += [row([shown, f"${d}$", *numbers]), row(["", "", *errors])]
        shown = ""
  return Tabular(
    "covariates",
    "@{}lr" + "r" * (len(METRICS) * len(args.n)) + "@{}",
    [
      *grouped(
        ["Process", "$d$"],
        ["Joint divergence", "Copula at the true PITs"],
        [f"$n = {n}$" for n in args.n],
      ),
      r"\midrule",
      *lines,
    ],
    f"Divergence of the {ESTIMATORS['chain-noz']} less that of the "
    f"{ESTIMATORS['chain']}, with {LEARNERS[FIRST_LEARNER]}, paired, with its "
    "standard error.",
  )


def withheld(
  args: argparse.Namespace, table: Table, key: dict[str, object]
) -> bool:
  """Whether ``--left-out`` or ``--pending`` names the vine at ``key``.

  Unlike :func:`omitted`, it reads the table itself, which has a row without a
  mean for a comparison that lacks repetitions. Stops if the row has a mean.
  """
  at = f"{key['backend']}:{key['d']}"
  if not {at, f"{at}:{key['n']}"} & {*args.left_out, *args.pending}:
    return False
  if pd.notna(table.entry(**key)["mean"]):
    raise SystemExit(
      f"the summary holds what --left-out or --pending names: {spell(key)}"
    )
  return True


def pseudo_observations(args: argparse.Namespace) -> Tabular:
  """In-sample pseudo-observations, or fewer folds, less the main design's.

  Learner by dimension and ``n``, for a single order of the chain rule and the
  selected structure of the vine, both divergences under each comparison.
  """
  table = load(args.summary, "table_s4a.csv")
  versions = load(args.summary, "table_s4_vines.csv").rows
  vine = set(versions.loc[versions["paper"], "vine_version"])
  if len(vine) != 1 or not vine <= set(VINES):
    raise SystemExit(f"table_s4_vines.csv names no single vine: {sorted(vine)}")
  lines: list[str] = []
  for learner in args.learner:
    shown = LEARNERS[learner]
    for d in args.d:
      size = f"${d}$"
      for n in args.n:
        cells = []
        for decomposition, comparison, _ in PSEUDO_OBSERVATIONS:
          for metric in METRICS:
            key = {
              "decomposition": decomposition,
              "comparison": comparison,
              "backend": learner,
              "d": d,
              "n": n,
              "metric": metric,
            }
            if decomposition == "vine" and withheld(args, table, key):
              cells.append(DASH)
              continue
            mean, se, count, left, right = table.read(
              "mean", "se", "units", "left_mean", "right_mean", **key
            )
            found = Difference(comparison, mean, se, count)
            cells.append(cell(args, found, left - right, key))
        numbers, errors = apart(cells)
        if lines:
          lines.append(r"\addlinespace" if shown else r"\addlinespace[2pt]")
        lines += [
          row([shown, size, f"${n}$", *numbers]),
          row(["", "", "", *errors]),
        ]
        shown = size = ""
  return Tabular(
    "pseudo_observations",
    "@{}lrr" + "r" * (len(METRICS) * len(PSEUDO_OBSERVATIONS)) + "@{}",
    [
      *grouped(
        ["Learner", "$d$", "$n$"],
        [title for _, _, title in PSEUDO_OBSERVATIONS],
        ["Joint", "True PITs"],
      ),
      r"\midrule",
      *lines,
    ],
    "Divergence with other pseudo-observations less that with those of the main "
    f"design, for one order of the {ESTIMATORS['chain']} and one structure of "
    f"the {VINES[vine.pop()]}, paired, with its standard error.",
  )


def corrected(args: argparse.Namespace) -> Tabular:
  """Estimator by dimension and learner of the margins, on corrected margins.

  The joint divergence comes first, then that of the copula at the true PITs.
  The correction belongs to the margins, so that the independence copula is
  the same there with and without it, and has one row.
  """
  length = args.context_length
  end = "_pooled.csv" if length is None else ".csv"
  levels = gather(args, f"table_s3a{end}")
  paired = gather(args, f"table_s3a_constant{end}")
  arms = {args.vine_arm: args.vine_name}
  others = ["constant-vine", "constant-gaussian", "independence", UNCORRECTED]
  if args.noz:
    others.insert(0, "chain-noz")
  arms.update({arm: ESTIMATORS[arm] for arm in others})
  width = 1 + len(args.d) * len(SERIES_LEARNERS)
  lines = by_learner(args.d)
  for metric, title in METRICS.items():
    columns = []
    for d in args.d:
      for learner in SERIES_LEARNERS:
        key: dict[str, object] = {
          "d": d,
          "native_levels": "native",
          "backend": learner,
          "metric": metric,
        }
        if length is not None:
          key["context_length"] = length
        found = []
        for arm in arms:
          at = {**key, "quantity": f"{arm} - chain"}
          found.append(
            Difference(arm, *paired.read("mean", "se", "units", **at))
          )
        chain = level(args, levels, "mean", **key, arm="chain")
        columns.append([number(chain), *differences(args, levels, key, found)])
        if metric == "copula_kl":
          same_independence(args, levels, key)
    first, *others = zip(*columns, strict=True)
    lines += [
      r"\midrule",
      block(title, width),
      row([upper(ESTIMATORS["chain"]), *first]),
    ]
    for (arm, name), cells in zip(arms.items(), others, strict=True):
      if metric == "kl" or arm != UNCORRECTED:
        lines += [r"\addlinespace[2pt]", *two_lines(upper(name), cells)]
  over = (
    "each series' mean over its context lengths"
    if length is None
    else f"L = {length}"
  )
  suffix = [] if length is None else [f"L{length}"]
  if args.noz:
    suffix.append("noz")
  return Tabular(
    "_".join(["corrected", *suffix]),
    "@{}l" + "r" * (width - 1) + "@{}",
    lines,
    "The chain rule's divergence, then every other estimator's less the chain "
    f"rule's, paired, with its standard error; {over}.",
  )


def same_independence(
  args: argparse.Namespace, levels: Table, key: dict[str, object]
) -> None:
  """Stop if the correction moves the independence copula at the true PITs."""
  after, before = (
    level(args, levels, "mean", **key, arm=arm)
    for arm in ("independence", UNCORRECTED)
  )
  if abs(after - before) > 1e-6:
    raise SystemExit(
      f"the correction moves the independence copula from {before:g} to "
      f"{after:g} at the true PITs, with {spell(key)}"
    )


def versions(args: argparse.Namespace) -> Tabular:
  """The pilot's copula steps by dimension and learner of the margins.

  The pilot's tables hold differences only. Each version's is checked against
  the two that lead from it to the first chain rule by way of the constant
  vine.
  """
  table = gather(args, "table.csv")
  width = 1 + len(args.d) * len(SERIES_LEARNERS)
  lines = by_learner(args.d)
  for i, (title, steps) in enumerate(VERSIONS.items()):
    lines += [r"\addlinespace" if i else r"\midrule", block(title, width)]
    for step, (label, name) in enumerate(steps.items()):
      cells = []
      for d in args.d:
        for learner in SERIES_LEARNERS:
          key: dict[str, object] = {
            "d": d,
            "context_length": "pooled",
            "native_levels": "native",
            "backend": learner,
            "metric": "kl",
          }
          at = {**key, "quantity": f"{label} - chain"}
          if f"{label.removeprefix('pilot-')}:{d}" in args.left_out:
            if table.has(**at):
              raise SystemExit(
                f"the summary holds what --left-out names: {spell(at)}"
              )
            cells.append(DASH)
            continue
          found = Difference(label, *table.read("mean", "se", "units", **at))
          if label != CORRECTED_VINE:
            legs = (f"{label} - {CORRECTED_VINE}", f"{CORRECTED_VINE} - chain")
            (first,), (second,) = (
              table.read("mean", **key, quantity=leg) for leg in legs
            )
            agree(found.mean, first + second, at, "by the constant vine")
          cells.append(cell(args, found, None, at))
      if step:
        lines.append(r"\addlinespace[2pt]")
      lines += two_lines(name, cells)
  dash = " A dash is a version that was added after the run at this d."
  return Tabular(
    "versions",
    "@{}l" + "r" * (width - 1) + "@{}",
    lines,
    "Joint divergence of each version less that of the first version's chain "
    "rule, paired, with its standard error; each series' mean over its context "
    f"lengths.{dash if args.left_out else ''}",
  )


def forecasting(args: argparse.Namespace) -> Tabular:
  """The first version: learner by context length, for one dimension.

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
    + r"\multicolumn{2}{c}{Constant, corrected} \\",
    rf"\cmidrule(l){{{left + 6}-{left + 7}}}",
    row(
      [
        "Learner",
        *(["Margins"] if margins else []),
        "plain",
        "corrected",
        "rule",
        under,
        "vine",
        "vine",
        "Gaussian",
      ]
    ),
  ]
  for length in args.context_length:
    lines += [r"\midrule", block(f"$L = {length}$", left + 7)]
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


def scaled(score: str) -> tuple[int, int]:
  """What the application's tables multiply ``score`` by, and its decimals."""
  return (1, 3) if score == "joint_nll" else (DRAWN_TIMES, 2)


def with_interval(
  score: str, mean: float, low: float, high: float
) -> tuple[str, str]:
  """A difference between two arms and its interval, for the line below."""
  times, k = scaled(score)
  # A bound keeps the sign of a zero, which says on which side it is.
  bounds = f"{times * low:.{k}f}, {times * high:.{k}f}"
  return number(times * mean, k), rf"{{\scriptsize$[{bounds}]$}}"


def application(args: argparse.Namespace) -> Tabular:
  """Estimator by score, for one context length.

  The run on corrected margins and the first version name their arms
  differently, and the table of the first version has its members in any case.
  A log score is the only score of the arms in ``undrawn``. The differences are
  from the chain rule or, with ``--from-vine``, from the vine.
  """
  members = {
    "chain" if args.first_version else "chain-first": "single order",
    args.structure_arm: "single structure",
  }
  without = {"chain-noz": ESTIMATORS["chain-noz"]} if args.noz else {}
  constant = ["constant-vine", "constant-gaussian"]
  if args.first_version:
    table = load(args.summary, FIRST_APPLICATION)
    first = "chain-mixture"
    undrawn = {*members, "recal"}
    others = [*constant, "recal", "independence"]
  else:
    table = load(args.summary, "table_a1a.csv")
    first = "chain"
    undrawn = {*members, "chain-noz"}
    members = (
      {"vine-onedir": VINES["onedir"], **members} if args.members else {}
    )
    others = [*constant, "independence", UNCORRECTED]
  named = {first: ESTIMATORS["chain"], args.vine_arm: args.vine_name}
  if args.from_vine:
    first = args.vine_arm
  arms = {
    **{arm: name for arm, name in named.items() if arm != first},
    **members,
    **without,
    **{arm: ESTIMATORS[arm] for arm in others},
  }
  paired = load(args.summary, "a1_paired.csv") if args.from_vine else None
  key = {"context_length": args.context_length}
  reference = {
    score: table.read("mean", "units", **key, score=score, arm=first)
    for score in SCORES
  }
  log, *drawn = SCORES.values()
  above, _, below = log.rpartition(" ")
  over = rf"Scores of the draws ($\times {DRAWN_TIMES}$)"
  columns = 1 + len(SCORES)
  pairs: dict[str, float] = {}
  lines = [
    rf" & {above} & \multicolumn{{{len(drawn)}}}{{c}}{{{over}}} \\",
    rf"\cmidrule(l){{3-{columns}}}",
    row(["", below, *drawn]),
    r"\midrule",
    row(
      [
        upper(named[first]),
        *(
          number(scaled(score)[0] * mean, scaled(score)[1])
          for score, (mean, _) in reference.items()
        ),
      ]
    ),
    r"\addlinespace",
    block(f"Difference from the {named[first]}", columns),
  ]
  for i, (arm, name) in enumerate(arms.items()):
    start, end = broken(upper(name))
    means, intervals = [start], [end]
    for score, (level, stations) in reference.items():
      at = {**key, "score": score, "arm": arm}
      absent = score != "joint_nll" and arm in undrawn
      if absent or table.entry(**at).get("note") == "not computed":
        means.append(DASH)
        intervals.append("")
        continue
      own, units = table.read("mean", "units", **at)
      if paired is None:
        count, *found = table.read(
          "chain_pairs",
          "diff_chain_mean",
          "diff_chain_low",
          "diff_chain_high",
          **at,
        )
      else:
        count, *found = paired.read(
          "n_cases",
          "primary_minus_reference",
          "low",
          "high",
          **key,
          score=score,
          primary=arm,
          reference=first,
        )
      if units != stations:
        raise SystemExit(f"{units:g} of {stations:g} stations with {spell(at)}")
      # Stations in the first version, days of all stations in the other.
      if count != pairs.setdefault(score, count):
        raise SystemExit(
          f"{count:g} pairs instead of {pairs[score]:g} with {spell(at)}"
        )
      agree(found[0], own - level, at)
      mean, interval = with_interval(score, *found)
      means.append(mean)
      intervals.append(interval)
    if i:
      lines.append(r"\addlinespace[2pt]")
    lines.append(row(means))
    if any(intervals):
      lines.append(row(intervals))
  counts = " or ".join(
    f"{n:g}" for n in sorted({n for _, n in reference.values()})
  )
  suffix = (
    "_noz" * args.noz + "_members" * args.members + "_vine" * args.from_vine
  )
  return Tabular(
    f"application_L{args.context_length}{suffix}",
    "@{}l" + "c" * len(SCORES) + "@{}",
    lines,
    f"Mean score of the {named[first]} over {counts} stations, then every "
    f"other estimator's less the {named[first]}'s, with its 95% interval; "
    f"negatively oriented scores, those of the draws times {DRAWN_TIMES}.",
  )


def same_margins(args: argparse.Namespace) -> Tabular:
  """Estimator by score of the draws, on the same draws of each variable.

  One block per reference: every copula less independence, then the two
  decompositions less each constant copula and less each other.
  """
  table = load(args.summary, "a1_same_margins.csv")
  constant = ["constant-vine", "constant-gaussian"]
  names = {
    "chain": ESTIMATORS["chain"],
    args.vine_arm: args.vine_name,
    **{arm: ESTIMATORS[arm] for arm in (*constant, "independence")},
  }
  wanted = {
    "independence": ["chain", args.vine_arm, *constant],
    "constant-vine": ["chain", args.vine_arm],
    "constant-gaussian": ["chain", args.vine_arm],
    "chain": [args.vine_arm],
  }
  scores = [score for score in SCORES if score != "joint_nll"]
  lines = [row(["", *(SCORES[score] for score in scores)])]
  for reference, arms in wanted.items():
    article = "" if reference == "independence" else "the "
    title = f"Difference from {article}{names[reference]}"
    lines += [r"\midrule", block(title, 1 + len(scores))]
    for arm in arms:
      found = [
        with_interval(
          score,
          *table.read(
            "primary_minus_reference",
            "low",
            "high",
            context_length=args.context_length,
            score=score,
            primary=arm,
            reference=reference,
          ),
        )
        for score in scores
      ]
      lines += [
        row([upper(names[arm]), *(mean for mean, _ in found)]),
        row(["", *(interval for _, interval in found)]),
      ]
  return Tabular(
    f"same_margins_L{args.context_length}",
    "@{}l" + "c" * len(scores) + "@{}",
    lines,
    "Differences between estimators that share the draws of each variable, "
    f"with their 95% intervals; negatively oriented scores, times {DRAWN_TIMES}.",
  )


def tau_change(args: argparse.Namespace) -> Tabular:
  """Pair and decomposition by context length: how much Kendall's tau changes.

  The change is that from the fifth of a station's days with the lowest
  predicted tau to the fifth with the highest: the predicted one and, with its
  interval, the observed one.
  """
  table = load(args.summary, "change.csv")
  names = {"chain": ESTIMATORS["chain"], args.vine_arm: args.vine_name}
  first = 3
  titles = [
    rf"\multicolumn{{2}}{{c}}{{$L = {length}$}}" for length in CONTEXT_LENGTHS
  ]
  lines = [
    row(["", "", *titles]),
    " ".join(
      rf"\cmidrule(l){{{first + 2 * i}-{first + 2 * i + 1}}}"
      for i in range(len(CONTEXT_LENGTHS))
    ),
    row(["Pair", "", *["Predicted", "Observed"] * len(CONTEXT_LENGTHS)]),
    r"\midrule",
  ]
  for at, (pair, label) in enumerate(PAIRS.items()):
    if at:
      lines.append(r"\addlinespace")
    for arm, name in names.items():
      cells = []
      for length in CONTEXT_LENGTHS:
        predicted, observed, low, high = table.read(
          "predicted",
          "observed",
          "low",
          "high",
          context_length=length,
          estimator=arm,
          pair=pair,
        )
        interval = rf"{{\scriptsize$[{low:.2f}, {high:.2f}]$}}"
        cells += [number(predicted, 2), f"{number(observed, 2)} {interval}"]
      lines.append(row([label if arm == "chain" else "", upper(name), *cells]))
  return Tabular(
    "tau_change",
    "@{}ll" + "cc" * len(CONTEXT_LENGTHS) + "@{}",
    lines,
    "Change of Kendall's tau from the fifth of a station's days with the "
    "lowest predicted tau to the fifth with the highest, with the 95% "
    "interval of the observed one.",
  )


def tau_checks(args: argparse.Namespace) -> Tabular:
  """Check and decomposition by context length, for the first of the pairs.

  The predicted and the observed change of :func:`tau_change`. A check with
  simulated observations has the mean over the simulations with its standard
  error, and, like the check with other PITs, the groups of days and thus the
  predicted change of the comparison itself.
  """
  table = load(args.summary, "checks.csv")
  names = {"chain": ESTIMATORS["chain"], args.vine_arm: args.vine_name}
  first = 3
  lines = [
    row(
      [
        "",
        "",
        *(
          rf"\multicolumn{{2}}{{c}}{{$L = {length}$}}"
          for length in CONTEXT_LENGTHS
        ),
      ]
    ),
    " ".join(
      rf"\cmidrule(l){{{first + 2 * i}-{first + 2 * i + 1}}}"
      for i in range(len(CONTEXT_LENGTHS))
    ),
    row(["Check", "", *["Predicted", "Observed"] * len(CONTEXT_LENGTHS)]),
    r"\midrule",
  ]
  for at, (check, (label, simulated)) in enumerate(TAU_CHECKS.items()):
    if at:
      lines.append(r"\addlinespace")
    for arm, name in names.items():
      cells = []
      for length in CONTEXT_LENGTHS:
        key = {
          "context_length": length,
          "estimator": arm,
          "pair": next(iter(PAIRS)),
        }
        same_days = "own margins" if simulated else check
        (predicted,) = table.read("predicted", **key, check=same_days)
        if simulated:
          observed, se = table.read("observed", "se", **key, check=check)
          spread = rf"{{\scriptsize$({se:.3f})$}}"
        else:
          observed, low, high = table.read(
            "observed", "low", "high", **key, check=check
          )
          spread = rf"{{\scriptsize$[{low:.2f}, {high:.2f}]$}}"
        decimals = 3 if simulated else 2
        cells += [
          number(predicted, 2),
          f"{number(observed, decimals)} {spread}",
        ]
      lines.append(row([label if arm == "chain" else "", upper(name), *cells]))
  return Tabular(
    "tau_checks",
    "@{}ll" + "cc" * len(CONTEXT_LENGTHS) + "@{}",
    lines,
    "The change of Kendall's tau between the outer fifths of the days under "
    "each check: with its 95% interval, or its mean over 200 simulations of "
    "the days with the standard error of that mean.",
  )


def reading(bounds: Sequence[tuple[float, float]]) -> str:
  """What the intervals of one comparison say, one per seed."""
  sides = {ABOVE if a > 0 else BELOW if b < 0 else UNCLEAR for a, b in bounds}
  return sides.pop() if len(sides) == 1 else LIMIT


def improvement(
  table: Table,
  estimator: str,
  reference: str,
  ends: Sequence[tuple[str, str]] = (("low", "high"),),
  **key: object,
) -> tuple[float, list[tuple[float, float]]]:
  """How much lower ``estimator``'s score is than ``reference``'s.

  With its intervals, whose columns are ``ends``. The table has the comparison
  in one of the two directions, or in both.
  """
  mean = "primary_minus_reference"
  columns = [column for pair in ends for column in pair]
  forward = {**key, "primary": reference, "reference": estimator}
  turned = not table.has(**forward)
  if turned:
    forward = {**key, "primary": estimator, "reference": reference}
  gap, *found = table.read(mean, *columns, **forward)
  bounds = list(zip(found[::2], found[1::2], strict=True))
  if turned:
    return -gap, [(-high, -low) for low, high in bounds]
  return gap, bounds


def compared(args: argparse.Namespace, name: str) -> str:
  """The label in the application's tables of an estimator of ``CLAIMS``."""
  return args.vine_arm if name == "vine" else name


def titled(args: argparse.Namespace, name: str) -> str:
  """The paper's name of an estimator of ``CLAIMS``."""
  return args.vine_name if name == "vine" else ESTIMATORS[name]


def log_scores(args: argparse.Namespace) -> pd.DataFrame:
  """Every comparison of ``CLAIMS`` in both periods, with what it says.

  The intervals of the three seeds decide. Those of the first have to be the
  ones of the main table, and those with blocks of 28 days are beside them.
  The rows without the days at 100% humidity have one seed and decide nothing.
  """
  found = []
  for folder, period in zip(args.summary, PERIODS, strict=True):
    main = load(folder, "a1_paired.csv")
    seeds = load(folder, "a1_paired_seeds.csv")
    long = load(folder, "a1_paired_blocks28.csv")
    drier = load(folder, "a1_paired_rh_lt100.csv")
    key = {"context_length": args.context_length, "score": "joint_nll"}
    counts = main.rows.loc[main.rows["score"] == "joint_nll", "n_cases"]
    if counts.nunique() != 1:
      raise SystemExit(f"{folder}: the log scores are not over the same days")
    for claim, estimator, reference in CLAIMS:
      pair = (compared(args, estimator), compared(args, reference))
      mean, bounds = improvement(
        seeds,
        *pair,
        [(f"low_seed{seed}", f"high_seed{seed}") for seed in SEEDS],
        **key,
      )
      shown, (interval,) = improvement(main, *pair, **key)
      other, (wide,) = improvement(long, *pair, [("low_28", "high_28")], **key)
      at = {"primary": pair[0], "reference": pair[1], "period": period}
      agree(mean, shown, at, "that of a1_paired.csv")
      agree(mean, other, at, "that of a1_paired_blocks28.csv")
      for ours, theirs in zip(bounds[0], interval, strict=True):
        agree(ours, theirs, at, "an end of the interval in a1_paired.csv")
      named = {
        "period": period,
        "quantity": "log score",
        "estimator": estimator,
        "reference": reference,
      }
      found.append(
        {
          **named,
          "claim": claim,
          "decides": claim is not None,
          "days": EVERY_DAY,
          "cases": counts.iloc[0],
          "value": mean,
          "low": bounds[0][0],
          "high": bounds[0][1],
          "low_28": wide[0],
          "high_28": wide[1],
          "reading": reading(bounds),
          **{
            f"seed_{seed}": reading([ends])
            for seed, ends in zip(SEEDS, bounds, strict=True)
          },
        }
      )
      mean, (ends,) = improvement(drier, *pair, **key)
      found.append(
        {
          **named,
          "decides": False,
          "days": "days below 100% humidity",
          "value": mean,
          "low": ends[0],
          "high": ends[1],
          "reading": reading([ends]),
          f"seed_{SEEDS[0]}": reading([ends]),
        }
      )
  return pd.DataFrame(found)


def tau_table(folder: Path, seed: int, every: int, name: str) -> Table:
  """A table of Kendall's tau from the days at one stride, with one seed.

  The folder of a run whose draws are on every seventh day has no stride in its
  name. The number of days in the table has to be that of the stride.
  """
  path = f"tau/seed{seed}-every{every}"
  if every != 1 and not (folder / path).is_dir():
    path = f"tau/seed{seed}"
  days = load(folder, f"{path}/change.csv").rows["days"].max()
  cases = load(folder, "a1_paired.csv").rows
  share = days / cases.loc[cases["score"] == "joint_nll", "n_cases"].max()
  if (share > 0.5) != (every == 1):
    raise SystemExit(
      f"{folder / path} has {share:.0%} of the days, not one in {every}"
    )
  return load(folder, f"{path}/{name}.csv")


def tau_changes(args: argparse.Namespace) -> pd.DataFrame:
  """The observed changes of Kendall's tau, with what their intervals say.

  In the second period also from every seventh day, as in the first. Only the
  chain rule on the first of the pairs, on the days of ``PERIODS``, decides.
  """
  first = next(iter(PAIRS))
  key: dict[str, object] = {"context_length": args.context_length}
  found = []
  for folder, (period, stride) in zip(
    args.summary, PERIODS.items(), strict=True
  ):
    for every in dict.fromkeys((stride, 7)):
      for (comparison, claim), pair, arm in product(
        TAU_CLAIMS.items(), PAIRS, ("chain", "vine")
      ):
        at = {**key, "estimator": compared(args, arm), "pair": pair}
        name = "change"
        if comparison != "all days":
          name, at = "checks", {**at, "check": comparison}
        rows = [
          tau_table(folder, seed, every, name).read(
            "predicted", "observed", "low", "high", **at
          )
          for seed in SEEDS
        ]
        predicted, observed, low, high = rows[0]
        for other in rows[1:]:
          agree(observed, other[1], at, "that of another seed")
        decides = pair == first and arm == "chain" and every == stride
        found.append(
          {
            "period": period,
            "claim": claim if pair == first and every == stride else None,
            "decides": decides,
            "quantity": f"change of tau, {comparison}",
            "days": EVERY_DAY if every == 1 else "every seventh day",
            "estimator": arm,
            "reference": pair,
            "value": observed,
            "low": low,
            "high": high,
            "predicted": predicted,
            "reading": reading([ends[2:] for ends in rows]),
            **{
              f"seed_{seed}": reading([ends[2:]])
              for seed, ends in zip(SEEDS, rows, strict=True)
            },
          }
        )
  return pd.DataFrame(found)


def verdicts(readings: pd.DataFrame) -> list[str]:
  """Whether each claim holds in each period, and what it lacks if not.

  A claim needs all of its comparisons above zero.
  """
  lines = []
  deciding = readings[readings["decides"]]
  for (period, claim), rows in deciding.groupby(["period", "claim"]):
    missing = rows[rows["reading"] != ABOVE]
    what = "; ".join(
      f"{r.quantity}, {r.estimator}, {r.reference}: {r.reading}"
      for r in missing.itertuples()
    )
    verdict = f"does not hold ({what})" if what else "holds"
    lines.append(f"{period}, claim {claim:g}: {verdict}")
  return lines


def confirmation(args: argparse.Namespace) -> Tabular:
  """The log score's comparisons by period, with both of their intervals.

  With ``--readings``, the readings of the comparisons, those of Kendall's tau
  among them, go into that file, and whether each claim holds is printed.
  """
  readings = log_scores(args)
  if args.readings is not None:
    both = pd.concat([readings, tau_changes(args)], ignore_index=True)
    args.readings.parent.mkdir(parents=True, exist_ok=True)
    both.to_csv(args.readings, index=False)
    print("\n".join(verdicts(both)))
  lines = [
    " & ".join(
      ["", *(rf"\multicolumn{{3}}{{c}}{{{period}}}" for period in PERIODS)]
    )
    + r" \\",
    r"\cmidrule(l){2-4} \cmidrule(l){5-7}",
    row(["", *["Difference", r"$95\%$ interval", "28 days"] * 2]),
  ]
  _, k = scaled("joint_nll")
  shown = readings[readings["days"] == EVERY_DAY]
  counts = shown.groupby("period", sort=False)["cases"].first()
  for estimator, block_rows in shown.groupby("estimator", sort=False):
    title = f"Improvement of the {titled(args, estimator)} over"
    if estimator == "independence":
      title = "Improvement of corrected margins over uncorrected ones, with"
    lines += [r"\midrule", block(title, 7)]
    for reference, rows in block_rows.groupby("reference", sort=False):
      cells = []
      for r in rows.itertuples():
        mark = "" if r.reading in (ABOVE, BELOW) else rf"\rlap{{{NOT_CLEAR}}}"
        cells.append(number(r.value, k) + mark)
        cells += [
          rf"{{\scriptsize$[{low:.{k}f}, {high:.{k}f}]$}}"
          for low, high in ((r.low, r.high), (r.low_28, r.high_28))
        ]
      copula = {UNCORRECTED, "independence"}
      label = (
        "independence copula"
        if reference in copula
        else titled(args, reference)
      )
      lines.append(row([upper(label), *cells]))
  return Tabular(
    "confirmation",
    "@{}lrccrcc@{}",
    lines,
    "Log score of the row's estimator less that of the block's, over "
    + " and ".join(f"{int(n)}" for n in counts)
    + " station days, with the 95% interval that decides and one from blocks "
    "of 28 days, which does not; an asterisk where the interval contains zero, "
    "or does so with one of three seeds.",
  )


def confirmation_tau(args: argparse.Namespace) -> Tabular:
  """The change of Kendall's tau by period: predicted, and observed.

  In the second period, first from every day and then from every seventh one.
  Below it, the checks of :func:`tau_checks`.
  """
  changes = tau_changes(args)
  columns = list(
    dict.fromkeys(zip(changes["period"], changes["days"], strict=True))
  )
  spans = [
    rf"\multicolumn{{2}}{{c}}{{{period.rpartition(' ')[2]}, {days}}}"
    for period, days in columns
  ]
  rules = [
    rf"\cmidrule(l){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(columns))
  ]
  width = 1 + 2 * len(columns)
  lines = [
    row(["", *spans]),
    " ".join(rules),
    row(["", *["Pred.", "Observed"] * len(columns)]),
  ]
  titles = {
    "all days": "Days ordered by their predicted tau",
    "within months": "Days ordered within months",
  }
  for comparison, title in titles.items():
    lines += [r"\midrule", block(title, width)]
    ours = changes[changes["quantity"] == f"change of tau, {comparison}"]
    for (pair, arm), rows in ours.groupby(
      ["reference", "estimator"], sort=False
    ):
      cells = []
      for r in rows.itertuples():
        mark = NO_MARK if r.reading in (ABOVE, BELOW) else NOT_CLEAR
        interval = rf"{{\scriptsize$[{r.low:.2f}, {r.high:.2f}]$}}"
        cells.append(number(r.predicted, 2))
        cells.append(f"{number(r.value, 2)}{mark} {interval}")
      lines.append(row([f"{PAIRS[pair]}: {titled(args, arm)}", *cells]))
  first = next(iter(PAIRS))
  strides = [
    (folder, every)
    for folder, stride in zip(args.summary, PERIODS.values(), strict=True)
    for every in dict.fromkeys((stride, 7))
  ]
  for check, (label, simulated) in TAU_CHECKS.items():
    if check in titles:
      continue
    lines += [r"\midrule", block(label, width)]
    for arm in ("chain", "vine"):
      cells = []
      for folder, every in strides:
        table = tau_table(folder, SEEDS[0], every, "checks")
        at = {
          "context_length": args.context_length,
          "estimator": compared(args, arm),
          "pair": first,
        }
        (predicted,) = table.read("predicted", **at, check="own margins")
        cells.append(number(predicted, 2))
        if simulated:
          observed, se = table.read("observed", "se", **at, check=check)
          cells.append(rf"{number(observed, 3)} {{\scriptsize$({se:.3f})$}}")
        else:
          observed, low, high = table.read(
            "observed", "low", "high", **at, check=check
          )
          interval = rf"{{\scriptsize$[{low:.2f}, {high:.2f}]$}}"
          cells.append(f"{number(observed, 2)} {interval}")
      lines.append(row([f"{PAIRS[first]}: {titled(args, arm)}", *cells]))
  return Tabular(
    "confirmation_tau",
    "@{}l" + "cl" * len(columns) + "@{}",
    lines,
    "Change of Kendall's tau from the fifth of a station's days with the "
    "lowest predicted tau to the fifth with the highest, with its 95% "
    "interval; an asterisk where it contains zero, or does so with one of "
    "three seeds, which the other checks do not have.",
  )


def confirmation_draws(args: argparse.Namespace) -> Tabular:
  """Every score of the draws by period, on every seventh day of both.

  With the estimators' own margins or, with ``--margins same``, on the same
  draws of each variable. These tables have one seed.
  """
  name = {
    "own": "a1_paired_every7.csv",
    "same": "a1_same_margins_every7.csv",
  }[args.margins]
  scores = [score for score in SCORES if score != "joint_nll"]
  lines = [row(["", *(SCORES[score] for score in scores)])]
  # Corrected and uncorrected margins do not share their draws.
  pairs = [
    (estimator, reference)
    for claim, estimator, reference in CLAIMS
    if reference != "chain-noz" and (claim != 3 or args.margins == "own")
  ]
  for folder, period in zip(args.summary, PERIODS, strict=True):
    table = load(folder, name)
    before = None
    lines += [r"\midrule", block(period, 1 + len(scores))]
    for estimator, reference in pairs:
      if estimator != before and before is not None:
        lines.append(r"\addlinespace")
      before = estimator
      found = []
      for score in scores:
        mean, (ends,) = improvement(
          table,
          compared(args, estimator),
          compared(args, reference),
          context_length=args.context_length,
          score=score,
        )
        found.append(with_interval(score, mean, *ends))
      ours = upper(titled(args, estimator))
      other = titled(args, reference)
      if estimator == "independence":
        ours, other = "Corrected margins", "uncorrected"
      lines += [
        row([ours, *(mean for mean, _ in found)]),
        row([f"over {other}", *(interval for _, interval in found)]),
      ]
  return Tabular(
    f"confirmation_draws_{args.margins}",
    "@{}l" + "c" * len(scores) + "@{}",
    lines,
    "How much lower the first estimator's score is than the second's, with its "
    f"95% interval (one seed), on every seventh day, times {DRAWN_TIMES}.",
  )


COMMANDS: dict[str, Callable[[argparse.Namespace], Tabular]] = {
  "iid": iid,
  "iid-all": iid_all,
  "learners": learners,
  "vines": vines,
  "covariates": covariates,
  "pseudo-observations": pseudo_observations,
  "unconditional": unconditional,
  "corrected": corrected,
  "versions": versions,
  "forecasting": forecasting,
  "application": application,
  "same-margins": same_margins,
  "tau-change": tau_change,
  "tau-checks": tau_checks,
  "confirmation": confirmation,
  "confirmation-tau": confirmation_tau,
  "confirmation-draws": confirmation_draws,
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


def spelled(args: argparse.Namespace, folders: list[str]) -> str:
  """The command, with every option, run from the root of the repository."""
  words = ["python", "scripts/paper/tables.py", args.command]
  given = {**vars(args), "summary": folders, "out": "TABLES"}
  if given.get("readings") is not None:
    given["readings"] = "READINGS"
  for name, short in SHORT.items():
    value = given.get(name)
    if value is None or value is False or value == []:
      continue
    values = value if isinstance(value, list) else [value]
    words += [short, *([] if value is True else map(str, values))]
  return shlex.join(words)


def write(args: argparse.Namespace) -> Path:
  """Write the table of ``args`` and return its file."""
  several = isinstance(args.summary, list)
  sources = [source(f) for f in (args.summary if several else [args.summary])]
  table = COMMANDS[args.command](args)
  read = ", ".join(f"{folder} (commit {commit})" for folder, commit in sources)
  lines = [
    f"% Source: npcc {read}.",
    f"% Command: {spelled(args, [folder for folder, _ in sources])}",
    f"% {table.note}",
    *(
      f"% TODO: not all repetitions of the vine are in with {text} "
      "(learner:d), which is a dash."
      for text in getattr(args, "pending", [])
    ),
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


def version(text: str) -> str:
  """A value of ``--left-out`` for ``versions``: ``d-tabpfn-raw:3``."""
  name, _, d = text.partition(":")
  known = {
    label.removeprefix("pilot-")
    for steps in VERSIONS.values()
    for label in steps
  }
  if name not in known or not d.isdigit():
    raise argparse.ArgumentTypeError(f"{text!r} is not VERSION:D")
  return text


def vine_name(args: argparse.Namespace) -> str | None:
  """The paper's name of the vine that ``--vine-arm`` labels, if it has one.

  The first version's application labels as ``vine-mixture`` the vine that its
  summary reads as the paper's: the one that ``paper_vine.csv`` names, or the
  one-direction vine in summaries made before that file.
  """
  arms = args.vine_arm if isinstance(args.vine_arm, list) else [args.vine_arm]
  ends = {arm.rpartition("-")[2] for arm in arms}
  if ends == {"mixture"}:
    path = args.summary / "paper_vine.csv"
    ends = set(pd.read_csv(path)["vine"]) if path.exists() else {"onedir"}
  names = {VINES.get(end) for end in ends}
  return names.pop() if len(names) == 1 else None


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
    "vines": "the versions of the vine, i.i.d. simulations",
    "covariates": "the chain rule without covariates, i.i.d. simulations",
    "pseudo-observations": "in-sample and cross-fitted pseudo-observations",
    "unconditional": "simulations with fixed covariates",
    "corrected": "forecasting simulations, on corrected margins",
    "versions": "the versions of the copula step in forecasting",
    "forecasting": "forecasting simulations, first version, one dimension",
    "application": "weather stations, one context length",
    "same-margins": "weather stations, on the same draws of each variable",
    "tau-change": "weather stations, predicted and observed change of tau",
    "tau-checks": "weather stations, checks of the change of tau",
    "confirmation": "weather stations, log score in 2021 and 2022",
    "confirmation-tau": "weather stations, change of tau in 2021 and 2022",
    "confirmation-draws": "weather stations, scores of draws in 2021 and 2022",
  }
  made = {
    name: commands.add_parser(name, help=text, allow_abbrev=False)
    for name, text in helps.items()
  }
  some, single = made["iid-all"], made["iid"]
  learner, series = made["learners"], made["forecasting"]
  weather, second = made["application"], made["corrected"]
  same = made["same-margins"]
  pilot, without = made["versions"], made["covariates"]
  fixed, kinds = made["unconditional"], made["vines"]
  pseudo = made["pseudo-observations"]
  iid_ones = (single, some, learner)
  later = [made[name] for name in made if name.startswith("confirmation")]

  for command in made.values():
    several = command in (second, pilot, without)
    folders = 2 if command in later else "+" if several else None
    command.add_argument(
      *flags("summary"),
      type=Path,
      nargs=folders,
      required=True,
      help="the committed folder of summary tables"
      + (", or several, one per d or per design" if several else "")
      + ("s of January to September 2021 and 2022" if command in later else ""),
    )
    command.add_argument(
      *flags("out"),
      type=Path,
      required=True,
      help="the folder to write the table into",
    )
    if command not in (pilot, without, fixed, kinds, pseudo):
      command.add_argument(
        *flags("vine_name"),
        help="the paper's name of the vine (default: by its label)",
      )
  single.add_argument(
    *flags("learner"), choices=list(LEARNERS), default=FIRST_LEARNER
  )
  for command in (some, kinds, pseudo):
    command.add_argument(
      *flags("learner"),
      choices=list(LEARNERS),
      nargs="+",
      default=list(LEARNERS),
    )
  single.add_argument(*flags("n"), type=int, default=1000)
  for command in (some, learner, without):
    command.add_argument(
      *flags("n"), type=int, nargs="+", default=[500, 1000, 2000]
    )
  for command in (fixed, pseudo):
    command.add_argument(*flags("n"), type=int, nargs="+", default=[500, 2000])
  for command in (single, some):
    command.add_argument(
      *flags("vine_table"),
      default="table_s1b_paper_vine.csv",
      help="the table of the chain rule less the vine",
    )
  learner.add_argument(
    *flags("references"),
    nargs="+",
    default=[],
    help="the tables of the differences from TabPFN-3 (default: table_s1c.csv, "
    "or table_s1c_n.csv for a single n)",
  )
  for command in (some, learner, pseudo):
    command.add_argument(
      *flags("left_out"),
      type=setting,
      nargs="+",
      default=[],
      help="where no vine was fitted by design: LEARNER:D or LEARNER:D:N",
    )
    command.add_argument(
      *flags("pending"),
      type=setting,
      nargs="+",
      default=[],
      help="where not all repetitions of the vine are in yet: LEARNER:D or "
      "LEARNER:D:N",
    )
  single.set_defaults(left_out=[], pending=[])
  kinds.add_argument(
    *flags("left_out"),
    type=setting,
    nargs="+",
    default=[],
    help="what was not run by design, a row that the table leaves out: "
    "LEARNER:D",
  )
  for command in (*iid_ones, without, kinds, pseudo):
    command.add_argument(*flags("d"), type=int, nargs="+", default=[5, 10])
  for command in iid_ones:
    command.add_argument(
      *flags("vine_arm"),
      nargs="+",
      default=["vine-folds10-orders"],
      help="the vine's label, one per training if it changes with d",
    )
    command.add_argument(
      *flags("allow_missing"),
      action="store_true",
      help="write TODO for a standard error that no table holds",
    )
  fixed.add_argument(
    *flags("vine_arm"),
    default="vine-folds10",
    help="the training of the two vines, that is, their labels without the end",
  )
  series.add_argument(*flags("d"), type=int, default=3)
  series.add_argument(
    *flags("context_length"), type=int, nargs="+", default=[365, 730]
  )
  series.add_argument(*flags("vine_arm"), default="vine-onedir")
  second.add_argument(*flags("vine_arm"), default="vine-orders")
  for command in (second, pilot):
    command.add_argument(*flags("d"), type=int, nargs="+", default=[3, 5])
  second.add_argument(
    *flags("context_length"),
    type=int,
    help="one context length (default: each series' mean over all of them)",
  )
  second.add_argument(
    *flags("noz"),
    action="store_true",
    help="add the chain rule without covariates",
  )
  pilot.add_argument(
    *flags("left_out"),
    type=version,
    nargs="+",
    default=[],
    help="the versions that were not run at a d by design: VERSION:D",
  )
  for command in (*iid_ones, series, fixed):
    command.add_argument(
      *flags("metric"),
      choices=list(METRICS),
      default="kl",
      help="at the fitted PITs (kl) or at the true ones (copula_kl)",
    )
  counted = (*iid_ones, series, second, pilot, without, fixed, kinds, pseudo)
  for command in counted:
    command.add_argument(
      *flags("units"),
      type=units,
      nargs="+",
      default=["10"],
      help="the repetitions of every entry, with D=N for another number at d",
    )
  for command in (weather, same, *later):
    command.add_argument(*flags("context_length"), type=int, default=730)
  made["confirmation"].add_argument(
    *flags("readings"),
    type=Path,
    help="a file for what every comparison says; prints which claims hold",
  )
  made["confirmation-draws"].add_argument(
    *flags("margins"),
    choices=["own", "same"],
    default="own",
    help="each estimator's own margins, or the same draws of each variable",
  )
  weather.add_argument(
    *flags("vine_arm"),
    help="the vine's label (default: vine-orders, or vine-mixture in the first "
    "version)",
  )
  weather.add_argument(
    *flags("structure_arm"),
    help="the label of the vine on a single structure (default: the vine's "
    "with -first, or vine in the first version)",
  )
  weather.add_argument(
    *flags("members"),
    action="store_true",
    help="add the one-direction vine, a single order and a single structure, "
    "on corrected margins",
  )
  weather.add_argument(
    *flags("noz"),
    action="store_true",
    help="add the chain rule without covariates, on corrected margins",
  )
  weather.add_argument(
    *flags("from_vine"),
    action="store_true",
    help="take the differences from the vine, on corrected margins",
  )
  for command in (same, made["tau-change"], made["tau-checks"], *later):
    command.add_argument(*flags("vine_arm"), default="vine-orders")
  args = parser.parse_args(argv)
  if args.command == "application":
    args.first_version = first = (args.summary / FIRST_APPLICATION).exists()
    if first and (args.members or args.noz or args.from_vine):
      parser.error(
        "--members, --noz and --from-vine are for corrected margins: the first "
        "version's table has a single order and structure in any case"
      )
    args.vine_arm = args.vine_arm or (
      "vine-mixture" if first else "vine-orders"
    )
    args.structure_arm = args.structure_arm or (
      "vine" if first else f"{args.vine_arm}-first"
    )
  if "vine_name" in args and args.vine_name is None:
    args.vine_name = vine_name(args)
    if args.vine_name is None:
      parser.error("--vine-arm has no name of its own: give --vine-name")
  for text in [*getattr(args, "left_out", []), *getattr(args, "pending", [])]:
    name, d, *n = text.split(":")
    known = args.command == "versions" or name in getattr(
      args, "learner", list(LEARNERS)
    )
    if (
      not known
      or int(d) not in args.d
      or not {int(size) for size in n} <= set(getattr(args, "n", []))
    ):
      parser.error(
        f"--left-out or --pending names no entry of the table: {text}"
      )
  return args


def main(argv: list[str] | None = None) -> int:
  """Write one table and print its path."""
  print(write(parse(argv)))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
