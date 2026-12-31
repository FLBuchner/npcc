"""``scripts/paper/tables.py``: the paper's tables, from made-up summaries.

The script is no package module, so it is loaded with :mod:`runpy`, its
folder on the path as when Python runs it.
"""

from __future__ import annotations

import re
import runpy
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

if TYPE_CHECKING:
  from collections.abc import Callable, Mapping

  Main = Callable[[list[str]], int]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper/tables.py"
PROCESSES = ("mixture", "vine", "nsvine")
TABPFN = "tabpfn-quantiles"
ONEDIR = "vine-folds10-onedir"
ORDERS = "vine-folds10-orders"
#: Every arm's made-up divergence with TabPFN-3; the other learners add 0.05.
LEVELS = {
  "chain": 0.2,
  ORDERS: 0.3,
  "constant-vine": 0.5,
  "constant-gaussian": 0.6,
  "constant-tll-vine": 0.8,
  "independence": 1.2,
}
SERIES = ("timesfm", "tsicl", "timestral")
#: On corrected margins, every arm's divergence at the fitted PITs and at the
#: true ones.
CORRECTED = {
  "chain": (0.4, 0.2),
  "chain-noz": (0.45, 0.26),
  "vine-orders": (0.43, 0.21),
  "vine-onedir": (0.47, 0.23),
  "constant-vine": (0.6, 0.3),
  "constant-gaussian": (0.7, 0.35),
  "independence": (0.9, 0.5),
  "independence-uncorrected": (1.0, 0.5),
}
#: The application's scores. The first is the only one without draws.
SCORES = (
  "joint_nll",
  "energy",
  "variogram_centered",
  "crps_dew_point_temperature",
  "crps_water_vapor_mixing_ratio",
)


#: The application's pairs of variables.
PAIRS = (
  "obs:air_temperature-obs:relative_humidity",
  "obs:air_temperature-obs:surface_air_pressure",
  "obs:relative_humidity-obs:surface_air_pressure",
)


@pytest.fixture
def main(monkeypatch: pytest.MonkeyPatch) -> Main:
  monkeypatch.syspath_prepend(str(SCRIPT.parent))
  return cast("Main", runpy.run_path(str(SCRIPT))["main"])


def _commit(folder: Path) -> Path:
  """``folder``, committed in a repository of its own at its parent."""
  git = ["git", "-C", str(folder.parent), "-c", "commit.gpgsign=false"]
  git += ["-c", "user.name=test", "-c", "user.email=test@example.org"]
  for command in (["init"], ["add", "."], ["commit", "-m", "summary"]):
    subprocess.run([*git, *command], check=True, capture_output=True)
  return folder


def _iid() -> dict[str, pd.DataFrame]:
  """The S1 tables at d = 10 and n = 1000, by name, before they are written."""
  axes = {"d": 10, "metric": "kl", "units": 10}
  levels = pd.DataFrame(
    [
      {
        "dgp": process,
        "n": 1000,
        "backend": learner,
        "arm": arm,
        "mean": mean + 0.05 * (learner != TABPFN),
        **axes,
      }
      for process in PROCESSES
      for learner in (TABPFN, "tabicl", "nori")
      for arm, mean in LEVELS.items()
    ]
  )
  chain = levels["mean"].where(levels["arm"] == "chain").ffill()
  paired = levels.assign(mean=levels["mean"] - chain, se=0.01)
  vine = paired[paired["arm"] == ORDERS]
  s1c = pd.DataFrame(
    [
      {
        "dgp": "all",
        "backend": learner,
        "arm": arm,
        "mean": LEVELS[arm] - LEVELS[ORDERS] + 0.05 * (learner != TABPFN),
        "se": 0.0 if (learner, arm) == (TABPFN, ORDERS) else 0.004,
        "cells": 30,
        **axes,
      }
      for learner in (TABPFN, "tabicl", "nori")
      for arm in ("chain", ORDERS)
    ]
  )
  return {
    "figure_s1a": levels,
    # The chain rule less the vine, as the summary takes it.
    "table_s1b_paper_vine": vine.assign(mean=-vine["mean"]),
    "table_s1d": paired.assign(versus="chain"),
    # Another n comes first, with the same zeros for the reference itself.
    "table_s1c_n": pd.concat(
      [s1c.assign(n=500, mean=s1c["mean"] * 2), s1c.assign(n=1000)]
    ),
    "table_s1c": s1c.assign(cells=90),
  }


def _write(tmp_path: Path, tables: dict[str, pd.DataFrame]) -> Path:
  folder = tmp_path / "repo" / "summary"
  folder.mkdir(parents=True)
  for name, table in tables.items():
    table.to_csv(folder / f"{name}.csv", index=False)
  return _commit(folder)


def _run(
  main: Main,
  command: str,
  folder: Path | list[Path],
  tmp_path: Path,
  *options: str,
) -> str:
  """The text of the one file that the command writes.

  The paper's checks refuse two hyphens in a row, and its spell checker,
  whose words these are, reads "recal" as a misspelling.
  """
  out = tmp_path / "out"
  folders = folder if isinstance(folder, list) else [folder]
  read = ["-s", *map(str, folders)]
  assert main([command, *read, "-o", str(out), *options]) == 0
  (path,) = out.iterdir()
  text = path.read_text()
  path.unlink()
  assert "--" not in text
  assert "recal" not in re.findall(r"[\w\-'’]+", text)
  return text


def _commit_of(folder: Path) -> str:
  """The abbreviated commit that ``folder`` is in."""
  git = ["git", "-C", str(folder), "log", "-1", "--abbrev=7", "--format=%h"]
  done = subprocess.run(git, check=True, capture_output=True, text=True)
  return done.stdout.strip()


def _row(label: str, values: list[str], below: str = "") -> str:
  """A row of differences with their standard errors, 0.01, on a second line.

  ``below`` is what the second line has of the label.
  """
  numbers = " & ".join(f"${value}$" for value in values)
  errors = " & ".join([r"\se{0.010}"] * len(values))
  return f"  {label} & {numbers} \\\\\n  {below} & {errors} \\\\\n"


def _corrected(
  d: int, arms: Mapping[str, tuple[float, float]] = CORRECTED
) -> dict[str, pd.DataFrame]:
  """The S3 tables of one dimension on corrected margins.

  Every divergence is 1 larger at d = 5, and 0.1 larger at L = 365.
  """
  entry = ["d", "native_levels", "backend", "metric", "arm", "units"]
  levels = pd.DataFrame(
    [
      {
        "d": d,
        "context_length": length,
        "native_levels": "native",
        "backend": learner,
        "arm": arm,
        "metric": metric,
        "units": 10,
        "mean": mean + (d == 5) + 0.1 * (length == 365),
      }
      for length in (365, 730)
      for learner in SERIES
      for arm, means in arms.items()
      for metric, mean in zip(("kl", "copula_kl"), means, strict=True)
    ]
  )
  pooled = levels.groupby(entry, as_index=False, sort=False)["mean"].mean()
  tables: dict[str, pd.DataFrame] = {}
  for end, table in (("", levels), ("_pooled", pooled)):
    keys = [c for c in table.columns if c not in ("arm", "units", "mean")]
    chain = table[table["arm"] == "chain"].set_index(keys)["mean"]
    own = table[table["arm"] != "chain"].set_index(keys)
    own["mean"] -= chain.reindex(own.index)
    tables[f"table_s3a{end}"] = table
    tables[f"table_s3a_constant{end}"] = (
      own.assign(quantity=own["arm"] + " - chain", se=0.01)
      .drop(columns="arm")
      .reset_index()
    )
  return tables


def _corrected_folders(tmp_path: Path) -> list[Path]:
  """One committed folder per dimension, as the run on corrected margins has."""
  return [_write(tmp_path / f"d{d}", _corrected(d)) for d in (3, 5)]


def _noz(
  processes: tuple[str, ...], sizes: list[tuple[int, int]], units: int = 10
) -> dict[str, pd.DataFrame]:
  """The table of the chain rule without covariates less the one with them.

  Its pooled rows have "all" in place of the process and of n.
  """
  pair = {"backend": TABPFN, "arm": "chain-noz", "versus": "chain", "se": 0.01}
  rows = [
    {
      "dgp": process,
      "d": d,
      "n": n,
      "metric": metric,
      "units": units,
      "mean": n / 1000 + d / 100 - less,
      **pair,
    }
    for process in processes
    for d, n in sizes
    for metric, less in (("kl", 0.0), ("copula_kl", 0.1))
  ]
  pooled = [{**row, "dgp": "all", "n": "all", "mean": 9.0} for row in rows[:4]]
  return {"chain_noz": pd.DataFrame(rows + pooled)}


def _pilot(d: int, versions: Mapping[str, float]) -> dict[str, pd.DataFrame]:
  """The pilot's table of one dimension: each version less the first chain rule.

  It also holds each one less the constant vine on corrected margins.
  """
  vine = "constant-recal-vine-tabpfn"
  means = {f"{name} - chain": mean for name, mean in versions.items()}
  means |= {
    f"{name} - {vine}": mean - versions[vine]
    for name, mean in versions.items()
    if name != vine
  }
  return {
    "table": pd.DataFrame(
      [
        {
          "d": d,
          "context_length": length,
          "native_levels": "native",
          "backend": learner,
          "metric": "kl",
          "quantity": quantity,
          "units": 10,
          "mean": mean,
          "se": 0.01,
        }
        for length in ("730", "pooled")
        for learner in SERIES
        for quantity, mean in means.items()
      ]
    )
  }


def _stations(arms: Mapping[str, float], drawn: set[str]) -> pd.DataFrame:
  """The application's table, from one score per arm.

  The arms outside ``drawn`` have a log score only. The first arm is what the
  others are compared with, over the 28 days of each of the 131 stations.
  """
  chain, *others = arms
  rows = [
    {"context_length": 730, "score": score, "arm": arm, "units": 131}
    for score in SCORES
    for arm in arms
    if arm in drawn or score == "joint_nll"
  ]
  table = pd.DataFrame(rows).assign(note="")
  table["mean"] = table["arm"].map(dict(arms))
  gap = (table["mean"] - arms[chain]).where(table["arm"].isin(others))
  return table.assign(
    chain_pairs=gap.notna().map({True: 131 * 28, False: None}),
    diff_chain_mean=gap,
    diff_chain_low=gap - 0.01,
    diff_chain_high=gap + 0.01,
  )


def test_every_difference_is_the_estimator_less_the_chain_rule(
  main: Main, tmp_path: Path
) -> None:
  """The vine's difference must change sign on its way to the paper.

  The summary takes the chain rule less the vine, but each constant copula
  less the chain rule, so a copied column would favor the wrong estimator.
  """
  folder = _write(tmp_path, _iid())
  text = _run(main, "iid", folder, tmp_path, "-d", "10")
  cells = r" & ".join(
    rf"${value}$ \se{{0.010}}" for value in ("0.100", "0.300", "0.400", "1.000")
  )
  assert text.count(rf"$10$ & $0.200$ & {cells} \\") == len(PROCESSES)
  commit = _commit_of(folder)
  assert text.startswith(f"% Source: npcc summary (commit {commit}).\n")


def test_a_difference_of_the_wrong_sign_stops_the_script(
  main: Main, tmp_path: Path
) -> None:
  """A difference that its levels contradict must not reach the paper."""
  tables = _iid()
  vine = tables["table_s1b_paper_vine"]
  tables["table_s1b_paper_vine"] = vine.assign(mean=-vine["mean"])
  folder = _write(tmp_path, tables)
  with pytest.raises(SystemExit, match=r"that of its levels 0\.1"):
    _run(main, "iid", folder, tmp_path, "-d", "10")


def test_an_absent_or_unfinished_entry_stops_the_script(
  main: Main, tmp_path: Path
) -> None:
  """The message must name the table and the row, or the count."""
  tables = _iid()
  constant = tables["table_s1d"]
  tables["table_s1d"] = constant[constant["arm"] != "constant-gaussian"]
  folder = _write(tmp_path / "absent", tables)
  with pytest.raises(
    SystemExit, match=r"table_s1d.csv has no row with .*gauss"
  ):
    _run(main, "iid", folder, tmp_path, "-d", "10")

  tables = {
    name: table.replace({"units": 10, "gain_units": 10}, 7)
    for name, table in _iid().items()
  }
  folder = _write(tmp_path / "unfinished", tables)
  with pytest.raises(SystemExit, match="7 repetitions instead of 10"):
    _run(main, "iid", folder, tmp_path, "-d", "10")

  # A level that no difference of the summary covers.
  tables = _iid()
  levels = tables["figure_s1a"]
  short = levels["units"].mask(levels["arm"] == "chain", 7)
  tables["figure_s1a"] = levels.assign(units=short)
  folder = _write(tmp_path / "level", tables)
  with pytest.raises(SystemExit, match="7 repetitions instead of 10"):
    _run(main, "learners", folder, tmp_path, "-d", "10", "-n", "1000", "-a")


def test_a_dimension_may_have_its_own_number_of_repetitions(
  main: Main, tmp_path: Path
) -> None:
  """An entry over more repetitions than the paper states stops it too.

  Its row would otherwise mix estimators read over other samples.
  """
  tables = {
    name: table.replace({"units": 10, "gain_units": 10}, 5)
    for name, table in _iid().items()
  }
  folder = _write(tmp_path / "five", tables)
  text = _run(main, "iid", folder, tmp_path, "-d", "10", "-u", "10", "10=5")
  assert "% Command: python scripts/paper/tables.py iid" in text
  assert "-u 10 10=5" in text

  levels = tables["figure_s1a"]
  more = levels["units"].mask(levels["arm"] == "chain", 10)
  tables["figure_s1a"] = levels.assign(units=more)
  folder = _write(tmp_path / "mixed", tables)
  with pytest.raises(SystemExit, match="10 repetitions instead of 5"):
    _run(main, "iid", folder, tmp_path, "-d", "10", "-u", "10", "10=5")


def test_a_vine_left_out_by_design_is_a_dash(
  main: Main, tmp_path: Path
) -> None:
  """It must be named and absent, so that a dash hides no result or gap."""
  gone = ("-x", "nori:10")
  tables = _iid()
  folder = _write(tmp_path / "held", tables)
  options = ("-d", "10", "-n", "1000")
  for command in ("iid-all", "learners"):
    with pytest.raises(SystemExit, match="holds what --left-out names"):
      _run(main, command, folder, tmp_path, *options, "-a", *gone)

  lacking = {
    name: table[~((table["backend"] == "nori") & (table["arm"] == ORDERS))]
    for name, table in tables.items()
  }
  folder = _write(tmp_path / "lacking", lacking)
  with pytest.raises(SystemExit, match=r"no row with .*backend = nori"):
    _run(main, "iid-all", folder, tmp_path, *options)
  text = _run(main, "iid-all", folder, tmp_path, *options, *gone)
  constants = r"$0.300$ \se{0.010} & $0.400$ \se{0.010} & $0.600$ \se{0.010}"
  dash = rf"$0.250$ & \textendash{{}} & {constants}"
  assert text.count(dash) == len(PROCESSES)
  text = _run(main, "learners", folder, tmp_path, *options, "-a", *gone)
  known = r"$0.050$ \se{0.004}"
  assert rf"RCBicop vine & $0.300$ & {known} & \textendash{{}} \\" in text

  with pytest.raises(SystemExit):
    _run(main, "learners", folder, tmp_path, *options, "-x", "nori:20")


def test_an_unfinished_vine_is_a_dash_only_until_it_is_complete(
  main: Main, tmp_path: Path
) -> None:
  """The file must say so, and the dash must not outlive the gap."""
  options = ("-d", "10", "-n", "1000", "-p", "nori:10")
  tables = _iid()
  folder = _write(tmp_path / "complete", tables)
  for command in ("iid-all", "learners"):
    with pytest.raises(SystemExit, match="holds all that --pending names"):
      _run(main, command, folder, tmp_path, *options, "-a")

  levels = tables["figure_s1a"]
  own = (levels["backend"] == "nori") & (levels["arm"] == ORDERS)
  tables["figure_s1a"] = levels.assign(units=levels["units"].mask(own, 5))
  folder = _write(tmp_path / "half", tables)
  for command, dashes in (("iid-all", len(PROCESSES)), ("learners", 1)):
    text = _run(main, command, folder, tmp_path, *options, "-a")
    assert text.count(r"\textendash{}") == dashes
    assert "% TODO: not all repetitions of the vine are in with nori:10" in text


def _versions() -> pd.DataFrame:
  """Table S1-vines for one learner at d = 5 and 10.

  At d = 10, the normalization of the averaged vine is withheld.
  """
  means = {"orders": 0.3, "chain": 0.25, "averaged": 0.28, "onedir": 0.31}
  rows = [
    {
      "backend": TABPFN,
      "d": d,
      "metric": metric,
      "vine_version": name,
      "units": 10,
      "mean": mean,
      "cells": 90,
      "diff_units": 10,
      "diff_mean": mean - means["orders"],
      "diff_se": 0.01 * (name != "orders"),
      "diff_cells": 90,
      "note": None,
    }
    for d in (5, 10)
    for metric in ("kl", "copula_kl")
    for name, mean in means.items()
  ]
  # The normalized vine, over the samples where its integral can be estimated:
  # its difference is not that of the two means.
  cv = [
    {
      **row,
      "vine_version": "averaged_cv",
      "mean": 0.29 if row["d"] == 5 else None,
      "cells": 80,
      "diff_mean": -0.015 if row["d"] == 5 else None,
      "diff_cells": 80,
      "note": None if row["d"] == 5 else "withheld: too few masses",
    }
    for row in rows
    if row["vine_version"] == "averaged"
  ]
  return pd.DataFrame([*rows, *cv])


def test_the_versions_of_the_vine_are_set_against_the_papers(
  main: Main, tmp_path: Path
) -> None:
  """A withheld number is a dash, and a missing one stops the script."""
  table = _versions()
  folder = _write(tmp_path / "all", {"table_s1_vines": table})
  options = ("-l", TABPFN, "-d", "5", "10")
  text = _run(main, "vines", folder, tmp_path, *options)
  first = r"$0.300$ & $-0.050$ \se{0.010} & $-0.020$ \se{0.010}"
  last = r"$0.010$ \se{0.010} \\"
  assert text.count(rf"{first} & $-0.015$ \se{{0.010}} & {last}") == 2
  assert text.count(rf"{first} & \textendash{{}} & {last}") == 2

  # A dimension that the learner was not run at is named, and has no row.
  more = ("-l", TABPFN, "-d", "5", "10", "20")
  with pytest.raises(SystemExit, match="no row with .*d = 20"):
    _run(main, "vines", folder, tmp_path, *more)
  assert text.count(r"\\") == _run(
    main, "vines", folder, tmp_path, *more, "-x", f"{TABPFN}:20"
  ).count(r"\\")
  with pytest.raises(SystemExit, match="holds what --left-out names"):
    _run(main, "vines", folder, tmp_path, *options, "-x", f"{TABPFN}:10")

  # Without the paper's vine, the other versions have nothing to be compared with.
  absent = (table["d"] == 10) & (table["vine_version"] == "orders")
  tables = {"table_s1_vines": table.assign(mean=table["mean"].mask(absent))}
  folder = _write(tmp_path / "absent", tables)
  text = _run(main, "vines", folder, tmp_path, *options, "-x", f"{TABPFN}:10")
  assert text.count("$0.300$") == 2

  short = table["diff_units"].mask(table["vine_version"] == "onedir", 5)
  tables = {"table_s1_vines": table.assign(diff_units=short)}
  folder = _write(tmp_path / "short", tables)
  with pytest.raises(SystemExit, match="5 repetitions instead of 10"):
    _run(main, "vines", folder, tmp_path, *options)


def _pseudo() -> dict[str, pd.DataFrame]:
  """Table S4-a at d = 10 and n = 500: TabPFN-3 complete, Nori without a vine."""
  means = {
    ("chain", "insample-folds10"): 0.04,
    ("vine", "insample-folds10"): 1.4,
    ("vine", "folds5-folds10"): 0.4,
  }
  rows = []
  for learner in (TABPFN, "nori"):
    for (decomposition, comparison), mean in means.items():
      for metric in ("kl", "copula_kl"):
        held = decomposition == "chain" or learner == TABPFN
        shown = mean - 0.01 * (metric == "copula_kl")
        rows.append(
          {
            "decomposition": decomposition,
            "comparison": comparison,
            "backend": learner,
            "d": 10,
            "n": 500,
            "metric": metric,
            "units": 10 if held else 5,
            "mean": shown if held else None,
            "se": 0.01 if held else None,
            "left_mean": 1.0 + shown if held else None,
            "right_mean": 1.0 if held else None,
          }
        )
  kinds = {"vine_version": ["averaged", "orders"], "paper": [False, True]}
  return {
    "table_s4a": pd.DataFrame(rows),
    "table_s4_vines": pd.DataFrame(kinds),
  }


def test_the_pseudo_observations_are_set_against_the_main_designs(
  main: Main, tmp_path: Path
) -> None:
  """A vine is a dash only where it is named and the summary lacks it."""
  tables = _pseudo()
  folder = _write(tmp_path / "all", tables)
  sizes = ("-d", "10", "-n", "500")
  name = "pseudo-observations"
  one, both = ("-l", TABPFN, *sizes), ("-l", TABPFN, "nori", *sizes)
  numbers = ["0.040", "0.030", "1.400", "1.390", "0.400", "0.390"]
  whole = _row("TabPFN-3 & $10$ & $500$", numbers, " &  & ")
  assert whole in _run(main, name, folder, tmp_path, *one)
  text = _run(main, name, folder, tmp_path, *both, "-p", "nori:10")
  assert whole in text
  assert (
    "Nori & $10$ & $500$ & $0.040$ & $0.030$" + r" & \textendash{}" * 4 in text
  )
  assert "TODO: not all repetitions of the vine are in with nori:10" in text

  with pytest.raises(SystemExit, match="has no mean with .*nori"):
    _run(main, name, folder, tmp_path, *both)
  with pytest.raises(SystemExit, match="holds what --left-out or --pending"):
    _run(main, name, folder, tmp_path, *one, "-x", f"{TABPFN}:10")

  table = tables["table_s4a"]
  wrong = {**tables, "table_s4a": table.assign(mean=-table["mean"])}
  folder = _write(tmp_path / "wrong", wrong)
  with pytest.raises(SystemExit, match="that of its levels"):
    _run(main, name, folder, tmp_path, *one)
  other = tables["table_s4_vines"].assign(paper=True)
  folder = _write(tmp_path / "two", {**tables, "table_s4_vines": other})
  with pytest.raises(SystemExit, match="names no single vine"):
    _run(main, name, folder, tmp_path, *one)


def test_a_folder_that_differs_from_its_commit_is_refused(
  main: Main, tmp_path: Path
) -> None:
  """The commit that a file names must hold the numbers it shows."""
  folder = _write(tmp_path, _iid())
  (folder / "table_s1d.csv").write_text("changed\n")
  with pytest.raises(SystemExit, match="differs from its last commit"):
    _run(main, "iid", folder, tmp_path, "-d", "10")


def test_each_learner_is_compared_within_its_decomposition(
  main: Main, tmp_path: Path
) -> None:
  """The chain rule needs a reference of its own, or an explicit TODO.

  Read against the vine's reference, its difference would mix the learner
  with the decomposition.
  """
  options = ("-d", "10", "-n", "1000")
  tables = _iid()
  folder = _write(tmp_path / "one", tables)
  with pytest.raises(SystemExit, match="no difference from the chain rule"):
    _run(main, "learners", folder, tmp_path, *options)
  text = _run(main, "learners", folder, tmp_path, *options, "-a")
  todo = r"$0.050$ \se{TODO}"
  known = r"$0.050$ \se{0.004}"
  assert rf"Chain rule & $0.200$ & {todo} & {todo} \\" in text
  assert rf"RCBicop vine & $0.300$ & {known} & {known} \\" in text

  vine = tables["table_s1c_n"].assign(reference="orders")
  own = (vine["backend"] == TABPFN) & (vine["arm"] == "chain")
  chain = vine.assign(
    mean=vine["mean"] + LEVELS[ORDERS] - LEVELS["chain"],
    se=vine["se"].mask(own, 0.0).where(vine["se"] > 0, 0.004),
    reference="chain",
  )
  tables["table_s1c_n"] = pd.concat([vine, chain])
  folder = _write(tmp_path / "two", tables)
  text = _run(main, "learners", folder, tmp_path, *options)
  assert rf"Chain rule & $0.200$ & {known} & {known} \\" in text
  assert rf"RCBicop vine & $0.300$ & {known} & {known} \\" in text


def test_differences_over_other_sample_sizes_are_refused(
  main: Main, tmp_path: Path
) -> None:
  """Table S1-c is pooled over every n, a table at one n needs its own."""
  folder = _write(tmp_path, _iid())
  options = ("-d", "10", "-n", "1000", "-r", "table_s1c.csv", "-a")
  with pytest.raises(SystemExit, match="pools 90 cells instead of 30"):
    _run(main, "learners", folder, tmp_path, *options)


def test_the_forecasting_table_reads_both_directions(
  main: Main, tmp_path: Path
) -> None:
  """The vine changes sign here too, and the margins stay out of its side."""
  arms = {
    "chain": 0.4,
    "vine-onedir": 0.45,
    "constant-vine": 0.6,
    "constant-recal-vine": 0.38,
    "constant-recal-gaussian": 0.41,
    "independence": 0.9,
    "recal": 0.8,
  }
  axes = {"d": 3, "context_length": 730, "native_levels": "native"}
  levels = pd.DataFrame(
    [
      {**axes, "backend": b, "arm": a, "metric": "kl", "units": 10, "mean": m}
      for b in SERIES
      for a, m in arms.items()
    ]
  )
  quantities = {
    ("chain - vine-onedir" if a == "vine-onedir" else f"{a} - chain"): (
      0.4 - m if a == "vine-onedir" else m - 0.4
    )
    for a, m in arms.items()
    if a not in ("chain", "independence", "recal")
  }
  paired = pd.DataFrame(
    [
      {
        **axes,
        "backend": b,
        "metric": "kl",
        "quantity": quantity,
        "units": 10,
        "mean": mean,
        "se": 0.01,
      }
      for b in SERIES
      for quantity, mean in quantities.items()
    ]
  )
  split = levels.assign(margin_kl=0.3).drop(columns=["metric", "mean"])
  tables = {
    "table_s3a": levels,
    "table_s3a_constant": paired,
    "table_s3_split": split,
  }
  folder = _write(tmp_path / "whole", tables)
  text = _run(main, "forecasting", folder, tmp_path, "-c", "730")
  cells = " & ".join(
    rf"${value}$ \se{{0.010}}"
    for value in ("0.050", "0.200", "-0.020", "0.010")
  )
  assert (
    rf"TS-ICL v2 & $0.300$ & $0.900$ & $0.800$ & $0.400$ & {cells} \\" in text
  )

  short = levels["units"].mask(levels["arm"] == "recal", 7)
  tables["table_s3a"] = levels.assign(units=short)
  folder = _write(tmp_path / "unfinished", tables)
  with pytest.raises(SystemExit, match=r"7 repetitions .*arm = recal"):
    _run(main, "forecasting", folder, tmp_path, "-c", "730")


def test_the_application_gives_intervals_and_dashes(
  main: Main, tmp_path: Path
) -> None:
  """A score that is not computed is a dash, and one that is lacking stops."""
  drawn = ("chain-mixture", "vine-mixture", "constant-vine")
  drawn += ("constant-gaussian", "independence")
  table = pd.DataFrame(
    [
      {
        "context_length": 730,
        "score": score,
        "arm": arm,
        "units": 131,
        "chain_pairs": 131,
        "mean": 1.0 if arm == "chain-mixture" else 1.1,
        "diff_chain_mean": 0.0 if arm == "chain-mixture" else 0.1,
        "diff_chain_low": -0.0004,
        "diff_chain_high": 0.2,
        "note": "",
      }
      for score in SCORES
      for arm in (*drawn, "chain", "vine", "recal")
      if arm in drawn or score == "joint_nll"
    ]
  )
  folder = _write(tmp_path / "whole", {"table_a1a_supplement": table})
  text = _run(main, "application", folder, tmp_path)
  dashes = " & ".join([r"\textendash{}"] * 4)
  assert rf"Single order & $0.100$ & {dashes} \\" in text
  assert text.count(r"{\scriptsize$[-0.000, 0.200]$}") == 4 + 3
  assert text.count(r"{\scriptsize$[-0.04, 20.00]$}") == 4 * 4
  assert "over 131 stations" in text

  lacking = table[table["arm"] != "recal"]
  folder = _write(tmp_path / "lacking", {"table_a1a_supplement": lacking})
  with pytest.raises(SystemExit, match=r"no row with .*arm = recal"):
    _run(main, "application", folder, tmp_path)


def test_the_worth_of_the_covariates_is_shown_by_process(
  main: Main, tmp_path: Path
) -> None:
  """The design with constant dependence has one n, and a row once it is given.

  Any other gap is a run that is not finished, and stops the script.
  """
  sizes = [(d, n) for d in (5, 10) for n in (500, 1000, 2000)]
  whole = _write(tmp_path / "whole", _noz(PROCESSES, sizes))
  text = _run(main, "covariates", whole, tmp_path)
  values = ["0.550", "1.050", "2.050", "0.450", "0.950", "1.950"]
  first, second = r"Mixture & $5$", r"Simplified vine & $5$"
  assert _row(first, values, below=" & ") in text
  assert _row(second, values, below=" & ") in text
  assert text.index(first) < text.index(second) < text.index("Non-simplified")
  assert "9.000" not in text
  assert "Constant" not in text

  constant = _write(
    tmp_path / "constant", _noz(("cvine",), [(5, 1000), (10, 1000)])
  )
  text = _run(main, "covariates", [whole, constant], tmp_path)
  assert (
    r"  Constant dependence & $5$ &  & $1.050$ &  &  & $0.950$ &  \\" in text
  )
  assert r"   & $10$ &  & $1.100$ &  &  & $1.000$ &  \\" in text

  half = _write(tmp_path / "half", _noz(("cvine",), [(5, 1000)]))
  with pytest.raises(SystemExit, match="no row with dgp = cvine, d = 10"):
    _run(main, "covariates", [whole, half], tmp_path)
  part = _write(tmp_path / "part", _noz(PROCESSES, sizes[1:]))
  with pytest.raises(SystemExit, match="no row with .*d = 5, n = 500"):
    _run(main, "covariates", part, tmp_path)
  other = _write(tmp_path / "other", _noz(("strange",), sizes))
  with pytest.raises(SystemExit, match="without a name: {'strange'}"):
    _run(main, "covariates", [whole, other], tmp_path)


def _fixed() -> dict[str, pd.DataFrame]:
  """The tables of the simulations with fixed covariates, before writing."""
  arms = {
    "chain": 0.1,
    ORDERS: 0.08,
    ONEDIR: 0.13,
    "constant-vine": 0.2,
    "constant-gaussian": 0.3,
    "constant-tll-vine": 0.4,
  }
  levels = pd.DataFrame(
    [
      {
        "dgp": process,
        "d": 5,
        "n": n,
        "backend": learner,
        "metric": metric,
        "arm": arm,
        "units": 10,
        "mean": mean + (metric == "copula_kl"),
      }
      for process in PROCESSES
      for n in (500, 2000)
      for learner in (TABPFN, "tabicl", "nori")
      for metric in ("kl", "copula_kl")
      for arm, mean in arms.items()
    ]
  )
  chain = levels["mean"].where(levels["arm"] == "chain").ffill()
  paired = levels.assign(mean=levels["mean"] - chain, se=0.01)
  vine = paired["arm"].str.startswith("vine")
  return {
    "table_s2": levels,
    # The chain rule less the vine, as the summary takes it.
    "chain_vine_densities": paired[vine]
    .assign(mean=-paired["mean"])
    .rename(columns={"arm": "vine"}),
    "table_s2_constant": paired[~vine].assign(versus="chain"),
  }


def test_the_unconditional_table_reads_both_vines_the_other_way_around(
  main: Main, tmp_path: Path
) -> None:
  """The summary takes the chain rule less the vines, the table the reverse."""
  tables = _fixed()
  text = _run(
    main, "unconditional", _write(tmp_path / "whole", tables), tmp_path
  )
  values = ["-0.020", "0.030", "0.100", "0.200", "0.300"]
  cells = " & ".join(rf"${value}$ \se{{0.010}}" for value in values)
  assert text.count(rf"  Mixture & $500$ & $0.100$ & {cells} \\") == 3
  assert text.count(rf"   & $2000$ & $0.100$ & {cells} \\") == 9

  turned = tables["chain_vine_densities"]
  turned = turned.assign(mean=-turned["mean"])
  folder = _write(
    tmp_path / "turned", {**tables, "chain_vine_densities": turned}
  )
  with pytest.raises(SystemExit, match=r"difference is 0\.02 with"):
    _run(main, "unconditional", folder, tmp_path)


def test_the_worth_of_the_covariates_names_the_d_with_fewer_repetitions(
  main: Main, tmp_path: Path
) -> None:
  """At d = 20 there may be five of them, but only if the command says so."""
  sizes = [(d, n) for d in (5, 20) for n in (500, 1000, 2000)]
  tables = _noz(PROCESSES, sizes)
  table = tables["chain_noz"]
  table["units"] = table["units"].mask(table["d"] == 20, 5)
  folder = _write(tmp_path, tables)
  dims = ("-d", "5", "20")
  with pytest.raises(SystemExit, match="5 repetitions instead of 10 .*d = 20"):
    _run(main, "covariates", folder, tmp_path, *dims)
  text = _run(main, "covariates", folder, tmp_path, *dims, "-u", "10", "20=5")
  assert r"   & $20$ & $0.700$ & $1.200$ & $2.200$ & $0.600$" in text


def test_the_corrected_table_compares_every_estimator_with_the_chain_rule(
  main: Main, tmp_path: Path
) -> None:
  """Both divergences are read, over all context lengths unless one is asked.

  The correction is a part of the margins, so independence without it has a
  row in the joint block only.
  """
  folders = _corrected_folders(tmp_path)
  text = _run(main, "corrected", folders, tmp_path)
  read = ", ".join(f"summary (commit {_commit_of(f)})" for f in folders)
  assert text.startswith(f"% Source: npcc {read}.\n")
  title = "Divergence of the copula at the true PITs"
  joint, copula = text.split(title)
  for part, chain, vine, alone in (
    (joint, ("0.450", "1.450"), "0.030", "0.500"),
    (copula, ("0.250", "1.250"), "0.010", "0.300"),
  ):
    levels = " & ".join(f"${level}$" for level in chain for _ in SERIES)
    assert rf"  Chain rule & {levels} \\" in part
    assert _row("RCBicop vine", [vine] * 6) in part
    assert _row("Independence", [alone] * 6) in part
  uncorrected = _row("Independence,", ["0.600"] * 6, "uncorrected margins")
  assert uncorrected in joint
  assert "uncorrected" not in copula
  assert "without covariates" not in text

  options = ("-c", "730", "-z", "-d", "3", "-v", "vine-onedir")
  text = _run(main, "corrected", folders, tmp_path, *options)
  assert r"  Chain rule & $0.400$ & $0.400$ & $0.400$ \\" in text
  assert _row("One-direction vine", ["0.070"] * 3) in text
  assert _row("Chain rule", ["0.050"] * 3, "without covariates") in text


def test_an_independence_row_that_hides_another_is_refused(
  main: Main, tmp_path: Path
) -> None:
  """At the true PITs, one row stands for independence with and without it.

  It may do so only as long as the two are equal.
  """
  arms = {**CORRECTED, "independence-uncorrected": (1.0, 0.6)}
  folder = _write(tmp_path, _corrected(3, arms))
  with pytest.raises(SystemExit, match=r"from 0\.65 to 0\.55 at the true PITs"):
    _run(main, "corrected", folder, tmp_path, "-d", "3")


def test_the_name_of_the_vine_follows_its_label(
  main: Main, tmp_path: Path
) -> None:
  """A vine must not appear under the name of another one.

  The first version's application labels the paper's vine the same whichever
  it is, and says in a file of its own which one it read.
  """
  arms = {**CORRECTED, "vine-averaged": (0.46, 0.22)}
  folder = _write(tmp_path / "series", _corrected(3, arms))
  options = ("-d", "3", "-v", "vine-averaged")
  with pytest.raises(SystemExit):
    _run(main, "corrected", folder, tmp_path, *options)
  text = _run(main, "corrected", folder, tmp_path, *options, "-w", "mean vine")
  assert _row("Mean vine", ["0.060"] * 3) in text

  drawn = {"chain-mixture": 1.0, "vine-mixture": 1.1, "constant-vine": 1.2}
  drawn |= {"constant-gaussian": 1.3, "independence": 1.4}
  members = {"chain": 1.1, "vine": 1.2, "recal": 1.3}
  table = _stations({**drawn, **members}, set(drawn))
  first = {"table_a1a_supplement": table}
  folder = _write(tmp_path / "before", first)
  assert "  One-direction vine & " in _run(
    main, "application", folder, tmp_path
  )
  read = pd.DataFrame([{"table": "table_a1a_supplement", "vine": "orders"}])
  folder = _write(tmp_path / "since", {**first, "paper_vine": read})
  assert "  RCBicop vine & " in _run(main, "application", folder, tmp_path)


def test_a_version_of_the_pilot_is_a_dash_only_where_it_was_not_run(
  main: Main, tmp_path: Path
) -> None:
  """Its difference also has to agree with the way by the constant vine."""
  versions = {
    "constant-recal-vine-tabpfn": -0.1,
    **{f"pilot-{name}": 0.1 for name in "abc"},
    **{f"pilot-{name}-stored": 0.05 for name in "de"},
    **{f"pilot-{name}-tabpfn": -0.2 for name in "de"},
  }
  raw = {f"pilot-{name}-tabpfn-raw": -0.3 for name in "de"}
  three = _write(tmp_path / "3", _pilot(3, versions))
  five = _write(tmp_path / "5", _pilot(5, versions | raw))
  with pytest.raises(
    SystemExit, match="no row with d = 3, .*pilot-d-tabpfn-raw"
  ):
    _run(main, "versions", [three, five], tmp_path)
  gone = ("-x", "d-tabpfn-raw:3", "e-tabpfn-raw:3")
  text = _run(main, "versions", [three, five], tmp_path, *gone)
  dashes = " & ".join([r"\textendash{}"] * 3)
  assert text.count(rf" & {dashes} & $-0.300$ & $-0.300$ & $-0.300$ \\") == 2
  assert _row("(b) Covariates,", ["0.100"] * 6, "last seven days") in text
  assert _row("Constant vine", ["-0.100"] * 6) in text

  every = _write(tmp_path / "every", _pilot(3, versions | raw))
  with pytest.raises(SystemExit, match="holds what --left-out names"):
    _run(main, "versions", [every, five], tmp_path, *gone)

  tables = _pilot(3, versions | raw)
  table = tables["table"]
  own = table["quantity"] == "pilot-a - chain"
  table["mean"] = table["mean"].mask(own, -table["mean"])
  wrong = _write(tmp_path / "wrong", tables)
  with pytest.raises(SystemExit, match=r"by the constant vine 0\.1"):
    _run(main, "versions", [wrong, five], tmp_path)


def _scores(value: float) -> str:
  """A log score, then the four scores of the draws, a hundred times larger."""
  return " & ".join([f"${value:.3f}$", *[f"${100 * value:.2f}$"] * 4])


def test_the_application_on_corrected_margins_shows_members_on_request(
  main: Main, tmp_path: Path
) -> None:
  """They have a log score only, and every arm needs the pairs of the others."""
  drawn = {"chain": 1.0, "vine-orders": 1.03, "vine-onedir": 1.04}
  drawn |= {"constant-vine": 1.1, "constant-gaussian": 1.2}
  drawn |= {"independence": 1.3, "independence-uncorrected": 1.4}
  members = {"chain-first": 1.05, "vine-orders-first": 1.06, "chain-noz": 1.07}
  table = _stations({**drawn, **members}, set(drawn))
  folder = _write(tmp_path / "whole", {"table_a1a": table})
  text = _run(main, "application", folder, tmp_path)
  for name, mean in (
    ("Chain rule", 1.0),
    ("RCBicop vine", 0.03),
    ("Constant vine", 0.1),
    ("Constant Gaussian", 0.2),
    ("Independence", 0.3),
    ("Independence,", 0.4),
  ):
    assert rf"  {name} & {_scores(mean)} \\" in text
  below = r"{\scriptsize$[0.390, 0.410]$} & {\scriptsize$[39.00, 41.00]$}"
  assert rf"  uncorrected margins & {below} & " in text
  assert "Single" not in text
  assert "One-direction" not in text
  assert "without covariates" not in text

  dashes = " & ".join([r"\textendash{}"] * 4)
  without = r"  without covariates & {\scriptsize$[0.060, 0.080]$} &  & "
  text = _run(main, "application", folder, tmp_path, "-z")
  assert rf"  Chain rule & $0.070$ & {dashes} \\" in text
  assert without in text
  assert "Single" not in text

  text = _run(main, "application", folder, tmp_path, "-z", "-k")
  assert rf"  One-direction vine & {_scores(0.04)} \\" in text
  assert rf"  Single order & $0.050$ & {dashes} \\" in text
  assert rf"  Single structure & $0.060$ & {dashes} \\" in text
  assert without in text

  short = table["chain_pairs"].mask(table["arm"] == "independence", 131 * 27)
  tables = {"table_a1a": table.assign(chain_pairs=short)}
  folder = _write(tmp_path / "short", tables)
  with pytest.raises(SystemExit, match="3537 pairs instead of 3668"):
    _run(main, "application", folder, tmp_path)


def test_the_application_is_also_compared_with_the_vine(
  main: Main, tmp_path: Path
) -> None:
  """From the paired differences, which have to agree with the levels."""
  arms = {"chain": 1.0, "vine-orders": 1.03, "constant-vine": 1.1}
  arms |= {"constant-gaussian": 1.2, "independence": 1.3}
  arms |= {"independence-uncorrected": 1.4}
  paired = pd.DataFrame(
    [
      {
        "context_length": 730,
        "score": score,
        "primary": arm,
        "reference": "vine-orders",
        "n_cases": 131 * 28,
        "primary_minus_reference": mean - 1.03,
        "low": mean - 1.04,
        "high": mean - 1.02,
      }
      for score in SCORES
      for arm, mean in arms.items()
      if arm != "vine-orders"
    ]
  )
  tables = {"table_a1a": _stations(arms, set(arms)), "a1_paired": paired}
  folder = _write(tmp_path / "whole", tables)
  text = _run(main, "application", folder, tmp_path, "-f")
  assert rf"  RCBicop vine & {_scores(1.03)} \\" in text
  assert r"\emph{Difference from the RCBicop vine}" in text
  assert rf"  Chain rule & {_scores(-0.03)} \\" in text
  assert rf"  Independence & {_scores(0.27)} \\" in text

  wrong = paired["primary_minus_reference"].mask(paired["primary"] == "chain")
  tables["a1_paired"] = paired.assign(
    primary_minus_reference=wrong.fillna(0.03)
  )
  folder = _write(tmp_path / "wrong", tables)
  with pytest.raises(SystemExit, match="arm = chain"):
    _run(main, "application", folder, tmp_path, "-f")


def test_the_same_margins_need_every_comparison(
  main: Main, tmp_path: Path
) -> None:
  """One block per reference, and no row is left out in silence."""
  arms = {"chain": 0.01, "vine-orders": 0.02, "constant-vine": 0.03}
  arms |= {"constant-gaussian": 0.04, "independence": 0.05}
  decompositions = ("chain", "vine-orders")
  pairs = [(arm, "independence") for arm in arms if arm != "independence"]
  pairs += [
    (arm, constant)
    for constant in ("constant-vine", "constant-gaussian")
    for arm in decompositions
  ]
  pairs.append(("vine-orders", "chain"))
  table = pd.DataFrame(
    [
      {
        "context_length": length,
        "score": score,
        "primary": arm,
        "reference": reference,
        "primary_minus_reference": gap,
        "low": gap - 0.001,
        "high": gap + 0.001,
      }
      for length, times in ((730, 1), (365, 2))
      for score in SCORES[1:]
      for arm, reference in pairs
      for gap in [times * (arms[arm] - arms[reference])]
    ]
  )
  folder = _write(tmp_path / "whole", {"a1_same_margins": table})
  text = _run(main, "same-margins", folder, tmp_path)
  assert text.count(r"\emph{Difference from ") == 4
  for name, gap in (
    ("Chain rule", -4),
    ("RCBicop vine", -3),
    ("Chain rule", -2),
    ("RCBicop vine", 1),
  ):
    assert f"  {name} & {' & '.join([f'${gap:.2f}$'] * 4)} \\\\" in text
  assert text.count(r"{\scriptsize$[-4.10, -3.90]$}") == 4
  text = _run(main, "same-margins", folder, tmp_path, "-c", "365")
  assert text.count(r"{\scriptsize$[-8.10, -7.90]$}") == 4

  gone = (table["reference"] == "constant-vine") & (table["primary"] == "chain")
  folder = _write(tmp_path / "gone", {"a1_same_margins": table[~gone]})
  with pytest.raises(SystemExit, match="reference = constant-vine"):
    _run(main, "same-margins", folder, tmp_path)


def test_the_change_of_tau_needs_every_pair(main: Main, tmp_path: Path) -> None:
  """Two rows per pair, with the interval of the observed change alone."""
  variables = ("air_temperature", "relative_humidity", "surface_air_pressure")
  pairs = [
    f"obs:{first}-obs:{second}"
    for i, first in enumerate(variables)
    for second in variables[i + 1 :]
  ]
  table = pd.DataFrame(
    [
      {
        "context_length": length,
        "estimator": arm,
        "pair": pair,
        "predicted": predicted,
        "observed": predicted + 0.02,
        "low": predicted - 0.1,
        "high": predicted + 0.1,
      }
      for length, longer in ((730, 0.0), (365, 0.3))
      for at, pair in enumerate(pairs)
      for arm, more in (("chain", 0.0), ("vine-orders", 0.01))
      for predicted in [0.1 * (at + 1) + longer + more]
    ]
  )
  folder = _write(tmp_path / "whole", {"change": table})
  text = _run(main, "tau-change", folder, tmp_path)
  assert (
    r"  $T$, $\mathit{RH}$ & Chain rule & "
    r"$0.10$ & $0.12$ {\scriptsize$[0.00, 0.20]$} & "
    r"$0.40$ & $0.42$ {\scriptsize$[0.30, 0.50]$} \\"
  ) in text
  assert (
    r"   & RCBicop vine & "
    r"$0.31$ & $0.33$ {\scriptsize$[0.21, 0.41]$} & "
    r"$0.61$ & $0.63$ {\scriptsize$[0.51, 0.71]$} \\"
  ) in text
  assert text.count("Chain rule") == len(pairs)

  gone = (table["pair"] == pairs[1]) & (table["estimator"] == "chain")
  folder = _write(tmp_path / "gone", {"change": table[~gone]})
  with pytest.raises(SystemExit, match="estimator = chain"):
    _run(main, "tau-change", folder, tmp_path)


def test_the_checks_of_tau(main: Main, tmp_path: Path) -> None:
  """An interval for the observations, a standard error for simulated ones."""
  nothing = dict.fromkeys(("predicted", "low", "high", "se"), float("nan"))
  seen = {"observed": 0.2, "low": 0.1, "high": 0.3}
  drawn = {"observed": 0.0041, "se": 0.0013}
  checks = {
    "within months": {**nothing, "predicted": 0.12, **seen},
    "own margins": {**nothing, "predicted": 0.15, **seen},
    "constant copula": {**nothing, **drawn},
    "own copula": {**nothing, **drawn},
  }
  table = pd.DataFrame(
    [
      {
        "context_length": length,
        "estimator": arm,
        "pair": "obs:air_temperature-obs:relative_humidity",
        "check": check,
        **values,
      }
      for length in (730, 365)
      for arm in ("chain", "vine-orders")
      for check, values in checks.items()
    ]
  )
  folder = _write(tmp_path / "whole", {"checks": table})
  text = _run(main, "tau-checks", folder, tmp_path)
  interval = r"$0.20$ {\scriptsize$[0.10, 0.30]$}"
  assert (
    rf"  Days ordered within months & Chain rule & $0.12$ & {interval} & "
    rf"$0.12$ & {interval} \\"
  ) in text
  # Simulated days are grouped as the observed ones.
  mean = r"$0.15$ & $0.004$ {\scriptsize$(0.001)$}"
  assert (
    f"  Days from a constant copula & Chain rule & {mean} & {mean} \\" in text
  )
  gone = table["check"] == "own copula"
  folder = _write(tmp_path / "gone", {"checks": table[~gone]})
  with pytest.raises(SystemExit, match="check = own copula"):
    _run(main, "tau-checks", folder, tmp_path)


def _periods(
  tmp_path: Path,
  gaps: Mapping[tuple[str, str], tuple[float, ...]],
  tau: tuple[float, ...],
) -> list[Path]:
  """The folders of the confirmation's two periods.

  ``gaps`` has the lower ends, one per seed, of the later period's
  improvements that are not 0.01 with every seed, and ``tau`` those of its
  observed change of Kendall's tau on every day. An improvement is 0.04 above
  its first lower end and 0.04 below the upper one.
  """
  arms = ("chain", "vine-orders", "chain-noz", "constant-vine")
  arms += ("constant-gaussian", "independence", "independence-uncorrected")
  folders = []
  for later in (False, True):
    folder = tmp_path / "repo" / ("later" if later else "earlier")
    seeds, log, long, drawn = [], [], [], []
    # The tables hold each comparison in one direction, not always ours.
    for i, better in enumerate(arms):
      for worse in arms[i + 1 :]:
        ends = gaps.get((better, worse), (0.01,) * 3) if later else (0.02,) * 3
        gap, high = ends[0] + 0.04, ends[0] + 0.08
        turned = worse == "independence-uncorrected"
        at: dict[str, object] = {
          "context_length": 730,
          "n_cases": 700,
          "score": "joint_nll",
          "primary": better if turned else worse,
          "reference": worse if turned else better,
          "primary_minus_reference": -gap if turned else gap,
        }

        def span(low: float, high: float, turned: bool = turned) -> list[float]:
          return [-high, -low] if turned else [low, high]

        main_ends = span(ends[0], high)
        log.append({**at, "low": main_ends[0], "high": main_ends[1]})
        wide = span(ends[0] - 0.001, high + 0.001)
        long.append({**at, "low_28": wide[0], "high_28": wide[1]})
        row = dict(at)
        for seed, low in zip((2026, 1, 2), ends, strict=True):
          both = span(low, high)
          row |= {f"low_seed{seed}": both[0], f"high_seed{seed}": both[1]}
        seeds.append(row)
        drawn += [
          {**at, "score": score, "low": main_ends[0], "high": main_ends[1]}
          for score in SCORES[1:]
          if "chain-noz" not in (better, worse)
        ]
    tables = {
      "a1_paired": log,
      "a1_paired_seeds": seeds,
      "a1_paired_blocks28": long,
      "a1_paired_rh_lt100": log,
      "a1_paired_every7": drawn,
      "a1_same_margins_every7": [
        r
        for r in drawn
        if "uncorrected" not in f"{r['primary']}{r['reference']}"
      ],
    }
    folder.mkdir(parents=True)
    for name, rows in tables.items():
      pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    runs = {"": (100, (0.03,) * 3)}
    if later:
      runs = {"-every1": (700, tau), "-every7": (100, (-0.03,) * 3)}
    for stride, (days, lows) in runs.items():
      for seed, low in zip((2026, 1, 2), lows, strict=True):
        rows = [
          {
            "context_length": 730,
            "estimator": arm,
            "pair": pair,
            "check": check,
            "predicted": 0.15,
            "observed": lows[0] + 0.1,
            "low": low,
            "high": lows[0] + 0.2,
            "se": 0.002,
            "days": days,
          }
          for arm in ("chain", "vine-orders")
          for pair in PAIRS
          for check in ("", "within months", "own margins")
          + ("constant copula", "own copula")
        ]
        table = pd.DataFrame(rows)
        place = folder / "tau" / f"seed{seed}{stride}"
        place.mkdir(parents=True)
        table[table["check"] == ""].drop(columns="check").to_csv(
          place / "change.csv", index=False
        )
        table[table["check"] != ""].drop(columns="days").to_csv(
          place / "checks.csv", index=False
        )
    folders.append(folder)
  _commit(folders[0])
  return folders


def test_the_confirmation_reads_every_seed(
  main: Main, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A claim needs every comparison above zero with each of the seeds."""
  folders = _periods(
    tmp_path,
    {
      ("chain", "constant-vine"): (0.001, 0.001, -0.001),
      ("vine-orders", "constant-gaussian"): (-0.2, -0.2, -0.2),
      ("chain", "vine-orders"): (-0.03, -0.03, -0.03),
    },
    tau=(0.02, 0.01, 0.03),
  )
  path = tmp_path / "readings.csv"
  text = _run(main, "confirmation", folders, tmp_path, "-e", str(path))
  said = capsys.readouterr().out
  for claim in range(1, 6):
    assert f"January to September 2021, claim {claim}: holds" in said
  assert (
    "2022, claim 1: does not hold (log score, chain, constant-vine: at the limit)"
  ) in said
  assert (
    "2022, claim 2: does not hold "
    "(log score, vine, constant-gaussian: below zero)"
  ) in said
  for claim in (3, 4, 5):
    assert f"2022, claim {claim}: holds" in said

  # Only the seeds that disagree or an interval around zero have a mark, and
  # the improvement of the vine over the chain rule is turned around.
  earlier = r"$0.060$ & {\scriptsize$[0.020, 0.100]$} & "
  earlier += r"{\scriptsize$[0.019, 0.101]$}"
  mark = r"\rlap{$^{\ast}$}"
  for name, first, wide, value in (
    ("Constant vine", "0.001, 0.081", "0.000, 0.082", f"$0.041${mark}"),
    ("Constant Gaussian", "-0.200, -0.120", "-0.201, -0.119", "$-0.160$"),
  ):
    assert (
      rf"  {name} & {earlier} & {value} & {{\scriptsize$[{first}]$}} & "
      rf"{{\scriptsize$[{wide}]$}} \\"
    ) in text
  assert (
    r"$-0.060$ & {\scriptsize$[-0.100, -0.020]$} & "
    r"{\scriptsize$[-0.101, -0.019]$} & "
    rf"$-0.010${mark} & {{\scriptsize$[-0.050, 0.030]$}}"
  ) in text
  assert text.count(mark) == 2
  assert "over 700 and 700 station days" in text
  assert str(path) not in text

  readings = pd.read_csv(path).set_index(["period", "estimator", "reference"])
  later = readings.loc[("January to September 2022", "chain", "constant-vine")]
  every = later[later["days"] == "every day"].iloc[0]
  assert every["reading"] == "at the limit"
  assert [every[f"seed_{seed}"] for seed in (2026, 1, 2)] == [
    "above zero",
    "above zero",
    "not clear",
  ]


def test_the_confirmation_checks_its_folders(
  main: Main, tmp_path: Path
) -> None:
  """The later period needs tau from every day, and every table must agree."""
  folders = _periods(tmp_path / "whole", {}, tau=(0.02,) * 3)
  with pytest.raises(SystemExit, match="seed2026-every1"):
    _run(main, "confirmation-tau", folders[::-1], tmp_path)
  other = tmp_path / "wrong"
  folders = _periods(other, {}, tau=(0.02,) * 3)
  place = folders[1] / "tau"
  for name in ("change.csv", "checks.csv"):
    (place / "seed2026-every1" / name).write_bytes(
      (place / "seed2026-every7" / name).read_bytes()
    )
  table = pd.read_csv(folders[1] / "a1_paired_blocks28.csv")
  table["primary_minus_reference"] += 0.01
  table.to_csv(folders[1] / "a1_paired_blocks28.csv", index=False)
  _commit(folders[1])
  with pytest.raises(SystemExit, match="14% of the days, not one in 1"):
    _run(main, "confirmation-tau", folders, tmp_path)
  with pytest.raises(SystemExit, match="a1_paired_blocks28"):
    _run(main, "confirmation", folders, tmp_path)


def test_the_confirmation_shows_tau_and_the_draws(
  main: Main, tmp_path: Path
) -> None:
  """2022 twice for tau, on every day and every seventh, and both margins."""
  folders = _periods(tmp_path, {}, tau=(0.02, -0.01, 0.03))
  text = _run(main, "confirmation-tau", folders, tmp_path)
  mark = r"$^{\ast}$"
  cells = [
    r"$0.15$ & $0.13$$\phantom{^{\ast}}$ {\scriptsize$[0.03, 0.23]$}",
    rf"$0.15$ & $0.12${mark} {{\scriptsize$[0.02, 0.22]$}}",
    rf"$0.15$ & $0.07${mark} {{\scriptsize$[-0.03, 0.17]$}}",
  ]
  assert text.count(rf": chain rule & {' & '.join(cells)} \\") == 6
  assert text.count(r"$0.120$ {\scriptsize$(0.002)$}") == 4

  own = _run(main, "confirmation-draws", folders, tmp_path)
  assert r"  Corrected margins & $6.00$ & $6.00$ & $6.00$ & $6.00$ \\" in own
  assert r"  RCBicop vine & $-5.00$ & $-5.00$ & $-5.00$ & $-5.00$ \\" in own
  same = _run(main, "confirmation-draws", folders, tmp_path, "-g", "same")
  assert "Corrected margins" not in same
  assert own.count(r"over ") - same.count(r"over ") == 2
