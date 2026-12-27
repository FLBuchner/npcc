"""``scripts/paper/tables.py``: the paper's tables, from made-up summaries.

The script is no package module, so it is loaded with :mod:`runpy`, its
folder on the path as when Python runs it.
"""

from __future__ import annotations

import runpy
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

if TYPE_CHECKING:
  from collections.abc import Callable

  Main = Callable[[list[str]], int]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper/tables.py"
PROCESSES = ("mixture", "vine", "nsvine")
TABPFN = "tabpfn-quantiles"
ONEDIR = "vine-folds10-onedir"
#: Every arm's made-up divergence with TabPFN-3; the other learners add 0.05.
LEVELS = {
  "chain": 0.2,
  ONEDIR: 0.3,
  "constant-vine": 0.5,
  "constant-gaussian": 0.6,
  "independence": 1.2,
}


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
  vine = paired[paired["arm"] == ONEDIR]
  s1c = pd.DataFrame(
    [
      {
        "dgp": "all",
        "backend": learner,
        "arm": arm,
        "mean": LEVELS[arm] - LEVELS[ONEDIR] + 0.05 * (learner != TABPFN),
        "se": 0.0 if (learner, arm) == (TABPFN, ONEDIR) else 0.004,
        "cells": 30,
        **axes,
      }
      for learner in (TABPFN, "tabicl", "nori")
      for arm in ("chain", ONEDIR)
    ]
  )
  return {
    "figure_s1a": levels,
    # The chain rule less the vine, as the summary takes it.
    "table_s1b_onedir": vine.assign(mean=-vine["mean"]),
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
  main: Main, command: str, folder: Path, tmp_path: Path, *options: str
) -> str:
  """The text of the one file that the command writes."""
  out = tmp_path / "out"
  assert main([command, "-s", str(folder), "-o", str(out), *options]) == 0
  (path,) = out.iterdir()
  text = path.read_text()
  path.unlink()
  return text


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
  commit = subprocess.run(
    ["git", "-C", str(folder), "log", "-1", "--abbrev=7", "--format=%h"],
    check=True,
    capture_output=True,
    text=True,
  ).stdout.strip()
  assert text.startswith(f"% Source: npcc summary (commit {commit}).\n")
  assert "--" not in text


def test_a_difference_of_the_wrong_sign_stops_the_script(
  main: Main, tmp_path: Path
) -> None:
  """A difference that its levels contradict must not reach the paper."""
  tables = _iid()
  vine = tables["table_s1b_onedir"]
  tables["table_s1b_onedir"] = vine.assign(mean=-vine["mean"])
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
    name: table[~((table["backend"] == "nori") & (table["arm"] == ONEDIR))]
    for name, table in tables.items()
  }
  folder = _write(tmp_path / "lacking", lacking)
  with pytest.raises(SystemExit, match=r"no row with .*backend = nori"):
    _run(main, "iid-all", folder, tmp_path, *options)
  text = _run(main, "iid-all", folder, tmp_path, *options, *gone)
  dash = r"$0.250$ & \textendash{} & $0.300$ \se{0.010}"
  assert text.count(dash) == len(PROCESSES)
  text = _run(main, "learners", folder, tmp_path, *options, "-a", *gone)
  known = r"$0.050$ \se{0.004}"
  assert rf"One-direction vine & $0.300$ & {known} & \textendash{{}} \\" in text

  with pytest.raises(SystemExit):
    _run(main, "learners", folder, tmp_path, *options, "-x", "nori:20")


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
  assert rf"One-direction vine & $0.300$ & {known} & {known} \\" in text

  vine = tables["table_s1c_n"].assign(reference="onedir")
  own = (vine["backend"] == TABPFN) & (vine["arm"] == "chain")
  chain = vine.assign(
    mean=vine["mean"] + LEVELS[ONEDIR] - LEVELS["chain"],
    se=vine["se"].mask(own, 0.0).where(vine["se"] > 0, 0.004),
    reference="chain",
  )
  tables["table_s1c_n"] = pd.concat([vine, chain])
  folder = _write(tmp_path / "two", tables)
  text = _run(main, "learners", folder, tmp_path, *options)
  assert rf"Chain rule & $0.200$ & {known} & {known} \\" in text
  assert rf"One-direction vine & $0.300$ & {known} & {known} \\" in text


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
  names = ("timesfm", "tsicl", "timestral")
  levels = pd.DataFrame(
    [
      {**axes, "backend": b, "arm": a, "metric": "kl", "units": 10, "mean": m}
      for b in names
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
      for b in names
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
  scores = (
    "joint_nll",
    "energy",
    "variogram_centered",
    "crps_dew_point_temperature",
    "crps_water_vapor_mixing_ratio",
  )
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
      for score in scores
      for arm in (*drawn, "chain", "vine", "recal")
      if arm in drawn or score == "joint_nll"
    ]
  )
  folder = _write(tmp_path / "whole", {"table_a1a_supplement": table})
  text = _run(main, "application", folder, tmp_path)
  dashes = " & ".join([r"\textendash{}"] * 4)
  assert rf"Single order & $0.100$ & {dashes} \\" in text
  assert text.count(r"{\scriptsize$[-0.000, 0.200]$}") == 4 * 5 + 3
  assert "over 131 stations" in text

  lacking = table[table["arm"] != "recal"]
  folder = _write(tmp_path / "lacking", {"table_a1a_supplement": lacking})
  with pytest.raises(SystemExit, match=r"no row with .*arm = recal"):
    _run(main, "application", folder, tmp_path)
