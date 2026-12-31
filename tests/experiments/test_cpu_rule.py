"""The reading of S1's vines fitted with another number of CPUs."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary import cli, simulation
from npcc.experiments.summary.collect import Adopted, Collected, collect
from npcc.experiments.summary.simulation import CpuRule
from tests.experiments._paper_vine_runs import (
  ONEDIR,
  ORDERS,
  REFIT,
  TABPFN,
  TRAINING,
)
from tests.experiments._study_cells import Ratios, write_cell

LIMIT = 0.02
REPS = (5, 6, 7, 8, 9)
#: The 97.5% Student t quantile at four degrees of freedom.
T4 = 2.7764451051977987
#: The chain less the paper's vine, by replicate: 7 and 8 lie a limit apart
#: on each side of the others, so moving them further apart widens the error
#: past the mean, and moving them together does not.
APART = np.array([-0.032, -0.032, -0.012, -0.052, -0.032])
M = 16


def _const(value: float) -> np.ndarray:
  return np.full((1, M), -value)


def _spiked() -> np.ndarray:
  """Copula log ratios whose mass rests on one point in sixteen."""
  ratios = np.full((1, M), -5.0)
  ratios[0, 3] = 5.0
  return ratios


def _points(clipped: int = 2) -> dict[str, np.ndarray]:
  """Three transforms per test point, the first ``clipped`` at the edge."""
  u = np.full(M, 0.5)
  u[:clipped] = 1e-9
  return {"u_0": u, "u_1": np.full(M, 0.4), "u_2": np.full(M, 0.6)}


def _arms(
  diff: float, *, massless: bool = False
) -> dict[tuple[str, str], Ratios]:
  """One cell's arms, the chain's divergence less the paper's ``diff``.

  With ``massless`` the averaged vine's mass is not estimable.
  """
  chain = 0.30
  averaged = _spiked() if massless else _const(0.06)
  return {
    ("chain", TABPFN): (_const(chain), _const(0.10)),
    (TRAINING, TABPFN): (_const(chain - diff - 0.01), averaged),
    (ONEDIR, TABPFN): (_const(chain - 2 * diff), _const(0.10 - diff)),
    (ORDERS, TABPFN): (_const(chain - diff), _const(0.10 - 0.5 * diff)),
    ("constant", "vine"): (_const(0.40 + diff), _const(0.20 + diff)),
    ("independence", "none"): (_const(0.60 + diff), _const(0.40 - diff)),
  }


def _cells(
  root: Path,
  *,
  diffs: Sequence[float] = tuple(APART),
  massless: int | None = None,
  d: int = 3,
  n: int = 500,
) -> list[str]:
  """One cell per replicate of ``REPS``, their keys in order."""
  return [
    write_cell(
      root,
      _arms(diff, massless=rep == massless),
      points=_points(),
      dgp="mixture",
      d=d,
      n=n,
      rep=rep,
    )
    for rep, diff in zip(REPS, diffs, strict=True)
  ]


def _read(root: Path) -> Collected:
  return collect(
    [root], arms=[ONEDIR, ORDERS, "constant"], adopt=[Adopted(TRAINING)]
  )


def _tables(root: Path, rule: CpuRule | None) -> dict[str, pd.DataFrame]:
  return simulation.s1_tables(
    _read(root), paper_vine="orders", reps={3: REPS}, cpu_rule=rule
  )


def _picked(
  table: pd.DataFrame, comparison: str, metric: str = "kl", points: str = "all"
) -> pd.DataFrame:
  """One comparison's rows by combination of signs."""
  rows = table[
    (table["comparison"] == comparison)
    & (table["metric"] == metric)
    & (table["points"] == points)
  ]
  return cast("pd.DataFrame", rows).set_index("signs")


def test_two_cells_moved_apart_can_undo_what_moving_them_together_keeps(
  tmp_path: Path,
) -> None:
  """An entry with two affected cells must be read at all four combinations
  of signs. Here ``clear`` survives both cells moving up and both moving
  down, which shifts the mean, and falls when they move apart, which
  leaves the mean and widens the error: read at the two common shifts
  alone, the entry would be cited without its refit."""
  keys = _cells(tmp_path)
  affected = (keys[2], keys[3])
  table = _tables(tmp_path, CpuRule(affected, LIMIT))["table_s1_cpu_rule"]
  rows = _picked(table, "chain less orders")
  assert list(rows.index) == ["++", "+-", "-+", "--"]
  assert set(rows["affected"]) == {2}
  assert set(rows["cells"]) == {";".join(affected)}
  assert set(rows["limit"]) == {LIMIT}
  assert set(rows["vine"]) == {ORDERS}
  assert set(rows["units"]) == {5}
  assert rows["mean"].to_numpy() == pytest.approx(APART.mean())
  assert rows["se"].to_numpy() == pytest.approx(APART.std(ddof=1) / 5**0.5)
  assert rows["clear"].all()
  for signs, row in rows.iterrows():
    # The vine is subtracted, so its divergence moved up lowers the rest.
    moved = APART.copy()
    for at, sign in zip((2, 3), str(signs), strict=True):
      moved[at] -= LIMIT if sign == "+" else -LIMIT
    se = moved.std(ddof=1) / 5**0.5
    assert row["moved_mean"] == pytest.approx(moved.mean())
    assert row["moved_se"] == pytest.approx(se)
    assert row["moved_clear"] == (abs(moved.mean()) > T4 * se)
  assert rows["moved_clear"].to_dict() == {
    "++": True,
    "+-": True,
    "-+": False,
    "--": True,
  }
  assert rows["clear_changes"].all()
  # The verdict on whether it changes is each comparison's own.
  steady = _picked(table, "independence less orders")
  assert not steady["clear_changes"].any()


def test_every_vine_of_a_fit_moves_as_one(tmp_path: Path) -> None:
  """One fit gives the averaged, the one-direction and the all-orders vine,
  so another CPU count moves them together. Moved one at a time, the
  difference between two of them would change by a limit no refit could
  produce; and no row may set two of them against each other."""
  keys = _cells(tmp_path)
  rule = CpuRule((keys[2], keys[3]), LIMIT)
  table = _tables(tmp_path, rule)["table_s1_cpu_rule"]
  for points, metrics in (("all", ("kl", "copula_kl")), ("unclipped", ("kl",))):
    for metric in metrics:
      orders = _picked(table, "chain less orders", metric, points)
      onedir = _picked(table, "chain less onedir", metric, points)
      stored = onedir["mean"] - orders["mean"]
      assert stored.abs().min() > 0.001
      moved = onedir["moved_mean"] - orders["moved_mean"]
      assert moved.to_numpy() == pytest.approx(stored.to_numpy())
      assert (orders["moved_mean"] - orders["mean"]).abs().max() > 0.007
  assert set(table["comparison"]) == {
    "chain less onedir",
    "chain less orders",
    "constant-vine less orders",
    "constant-vine less averaged_cv",
    "independence less orders",
  }


def test_the_rule_reads_every_comparison_that_clear_judges(
  tmp_path: Path,
) -> None:
  """The rule covers what the tables call clear or not clear. A table given
  ``clear`` that the rule did not read would let the text cite a verdict
  nobody checked, and a stored side that differed from the table's own
  would check another verdict than the one cited."""
  keys = _cells(tmp_path)
  _cells(tmp_path, n=1000)
  rule = CpuRule((keys[2],), LIMIT)
  tables = _tables(tmp_path, rule)
  judged = {name for name, t in tables.items() if "clear" in t.columns}
  assert judged == {
    "chain_vine",
    "chain_vine_densities",
    "table_s1d",
    "table_s1_unclipped",
    "table_s1_cpu_rule",
  }
  table = tables["table_s1_cpu_rule"]
  on = ["dgp", "d", "n", "backend", "metric", "vine"]
  read = 0
  for points in ("all", "unclipped"):
    for name in ("chain_vine_densities", "table_s1d"):
      frame = tables[name]
      if points == "unclipped":
        repeats = tables["table_s1_unclipped"]
        frame = repeats[repeats["table"] == name]
      if name == "table_s1d":
        frame = frame[frame["versus"] != "chain"]
        frame = frame.assign(
          vine=frame["versus_arm"],
          comparison=frame["arm"] + " less " + frame["versus"],
        )
      else:
        kind = frame["vine"].str.rsplit("-", n=1).str[-1]
        frame = frame.assign(comparison="chain less " + kind)
      frame = frame[frame["n"] == 500]
      mine = table[(table["points"] == points) & (table["table"] == name)]
      both = frame.merge(
        mine, on=[*on, "comparison"], suffixes=("", "_rule"), how="outer"
      )
      assert len(both) == 2 * len(frame) == len(mine) > 0
      for column in ("units", "mean", "se"):
        assert both[f"{column}_rule"].to_numpy(dtype=float) == pytest.approx(
          both[column].to_numpy(dtype=float)
        )
      assert (both["clear_rule"] == both["clear"]).all()
      read += len(mine)
  assert read == len(table)
  # The entry without a listed cell has no row.
  assert set(table["n"]) == {500}
  assert set(table["affected"]) == {1}
  assert set(table["signs"]) == {"+", "-"}


def test_a_cell_counts_only_where_the_comparison_reads_it(
  tmp_path: Path,
) -> None:
  """The renormalized averaged vine leaves out a replicate whose mass is not
  estimable. Counted there all the same, a listed cell would double the
  rows of an entry it does not enter and be named for a refit that could
  not change it."""
  keys = _cells(tmp_path, massless=7)
  rule = CpuRule((keys[2], keys[3]), LIMIT)
  table = _tables(tmp_path, rule)["table_s1_cpu_rule"]
  corrected = _picked(table, "constant-vine less averaged_cv")
  assert set(corrected["units"]) == {4}
  assert list(corrected.index) == ["+", "-"]
  assert set(corrected["cells"]) == {keys[3]}
  assert set(corrected["affected"]) == {1}
  raw = _picked(table, "constant-vine less orders")
  assert set(raw["affected"]) == {2}


def test_a_listed_cell_the_rule_cannot_move_is_refused(tmp_path: Path) -> None:
  """A key misspelled, or of a cell no input holds, would leave its entry
  unread without a word; a cell refitted since reads its densities from
  the refit, so moving them would test a fit the tables no longer hold."""
  keys = _cells(tmp_path / "runs")
  with pytest.raises(ValueError, match="cells the tables read; got.*r99"):
    _tables(tmp_path / "runs", CpuRule((keys[0], "iid__r99"), LIMIT))
  refit = {(REFIT, TABPFN): _arms(0.0)[(TRAINING, TABPFN)]}
  refit |= {(k, TABPFN): _arms(0.0)[(k, TABPFN)] for k in (ONEDIR, ORDERS)}
  write_cell(tmp_path / "added", refit, dgp="mixture", d=3, n=500, rep=7)
  for asked in ([], [REFIT]):
    read = collect(
      [tmp_path / "runs"],
      arms=[ONEDIR, ORDERS, *asked],
      adopt=[Adopted(TRAINING)],
      added=[tmp_path / "added"],
    )
    with pytest.raises(ValueError, match="whose vine was refitted.*r7"):
      simulation.s1_tables(read, cpu_rule=CpuRule((keys[2],), LIMIT))
    simulation.s1_tables(read, cpu_rule=CpuRule((keys[3],), LIMIT))


@pytest.mark.parametrize(
  ("cells", "limit", "message"),
  [
    ((), 0.02, "at least one cell, each once"),
    (("a", "a"), 0.02, "at least one cell, each once"),
    (("a",), 0.0, "positive and finite; got 0.0"),
    (("a",), -0.02, "positive and finite; got -0.02"),
    (("a",), float("nan"), "positive and finite; got nan"),
  ],
)
def test_a_rule_that_moves_nothing_is_refused(
  cells: tuple[str, ...], limit: float, message: str
) -> None:
  """With an empty list or a zero limit every verdict would hold, and the
  table would read as a check that had passed."""
  with pytest.raises(ValueError, match=message):
    CpuRule(cells, limit)


def _command(root: Path, out: Path, *extra: str) -> list[str]:
  return [
    *("s1", "--in", str(root), "--adopt", TRAINING, "--arm", "constant"),
    *("--arm", ONEDIR, "--arm", ORDERS, "--paper-vine", "orders"),
    *("--reps", "5-9", *extra, "--out", str(out)),
  ]


def test_the_command_reads_the_cells_and_the_limit_it_is_given(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """The cells and the limit are fixed outside the code, so the command must
  read both, record both, and refuse one without the other, a file without
  keys and another study, rather than write the summary without the table
  it was asked for."""
  keys = _cells(tmp_path / "runs")
  listed = tmp_path / "cells.csv"
  pd.DataFrame({"cell": [keys[2]], "cpus": [3]}).to_csv(listed, index=False)
  other = tmp_path / "other.csv"
  pd.DataFrame({"key": [keys[2]]}).to_csv(other, index=False)
  both = ("--cpu-rule-cells", str(listed), "--cpu-rule-limit", "0.05")
  whole = "--include-incomplete-d"
  out = tmp_path / "out"
  assert cli.main(_command(tmp_path / "runs", out, *both, whole)) == 0
  table = pd.read_csv(out / "table_s1_cpu_rule.csv")
  assert set(table["limit"]) == {0.05}
  assert set(table["cells"]) == {keys[2]}
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["cpu_rule"] == {
    "file": str(listed),
    "cells": [keys[2]],
    "limit": 0.05,
  }
  sidecar = pd.read_csv(out / "paper_vine.csv")
  assert "table_s1_cpu_rule" in set(sidecar["table"])
  plain = tmp_path / "plain"
  assert cli.main(_command(tmp_path / "runs", plain, whole)) == 0
  assert not (plain / "table_s1_cpu_rule.csv").exists()
  assert "cpu_rule" not in json.loads((plain / "manifest.json").read_text())
  for extra, message in (
    (both[:2], "must be given together"),
    (both[2:], "must be given together"),
    (("--cpu-rule-cells", str(other), *both[2:]), "a CSV with a cell column"),
  ):
    with pytest.raises(SystemExit):
      cli.main(_command(tmp_path / "runs", tmp_path / "no", *extra, whole))
    assert message in capsys.readouterr().err
  with pytest.raises(SystemExit):
    argv = _command(tmp_path / "runs", tmp_path / "no", *both)
    cli.main(["s2", *argv[1:]])
  assert "--cpu-rule-cells is for s1 alone" in capsys.readouterr().err


def test_a_held_d_leaves_its_listed_cells_out(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """A d whose cells are not all in is held out of every result table. The
  rule's table must hold it back too, since its rows show the d's means,
  and still read the listed cells of the other d."""
  runs = tmp_path / "runs"
  keys = _cells(runs)
  waiting = _cells(runs, d=5)
  shutil.rmtree(runs / "cells" / waiting[0])
  config = tmp_path / "s1.toml"
  config.write_text(
    '[study]\nname = "s1"\nsettings = ["iid"]\nd = [3, 5]\nn = [500]\n'
    f'reps = 10\nbackends = ["{TABPFN}"]\n'
    '[[study.dgps]]\nlabel = "mixture"\nkind = "mixture"\n'
  )
  listed = tmp_path / "cells.csv"
  for cells, held in (([keys[2], waiting[2]], {3}), ([waiting[2]], set())):
    pd.DataFrame({"cell": cells}).to_csv(listed, index=False)
    out = tmp_path / f"out{len(cells)}"
    rule = ("--cpu-rule-cells", str(listed), "--cpu-rule-limit", str(LIMIT))
    with caplog.at_level("WARNING"):
      argv = _command(runs, out, *rule, "--config", str(config))
      assert cli.main(argv) == 0
    assert f"1 of the {len(cells)} cells of --cpu-rule-cells" in caplog.text
    path = out / "table_s1_cpu_rule.csv"
    assert (set(pd.read_csv(path)["d"]) if path.exists() else set()) == held
