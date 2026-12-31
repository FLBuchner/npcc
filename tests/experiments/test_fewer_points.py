"""S1's verdicts on the first test points of each cell's design."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary import cli, simulation
from npcc.experiments.summary.collect import Adopted, collect
from tests.experiments._paper_vine_runs import (
  ONEDIR,
  ORDERS,
  TABPFN,
  TRAINING,
)
from tests.experiments._study_cells import Ratios, write_cell

M = 16
REPS = (5, 6, 7, 8, 9)
#: The 97.5% Student t quantile at four degrees of freedom.
T4 = 2.7764451051977987
#: Each replicate's deviation from its entry's mean, of mean zero.
NOISE = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
#: The chain's divergence, joint and copula.
CHAIN = (0.30, 0.10)
#: Each arm's divergence less the chain's by ``d``: on the first half of the
#: test points, then on all of them.
LESS_CHAIN: dict[int, dict[str, tuple[float, float]]] = {
  3: {ORDERS: (0.005, 0.05), "vine": (0.05, 0.005), "gaussian": (0.08, 0.02)},
  5: {ORDERS: (0.05, 0.06), "vine": (0.10, 0.10), "gaussian": (0.20, 0.21)},
}


def _halves(first: float, full: float) -> np.ndarray:
  """Log ratios of divergence ``first`` on 8 points and ``full`` on 16."""
  ratios = np.full((1, M), -(2.0 * full - first))
  ratios[0, : M // 2] = -first
  return ratios


def _arms(d: int, noise: float) -> dict[tuple[str, str], Ratios]:
  """One cell's arms, each moved from the chain by its own ``noise``."""

  def pair(first: float, full: float) -> Ratios:
    joint, copula = (_halves(c + first, c + full) for c in CHAIN)
    return joint, copula

  less = LESS_CHAIN[d]
  orders = [x + noise for x in less[ORDERS]]
  return {
    ("chain", TABPFN): pair(0.0, 0.0),
    (TRAINING, TABPFN): pair(0.01, 0.01),
    (ONEDIR, TABPFN): pair(0.02 + noise, 0.03 + noise),
    (ORDERS, TABPFN): pair(orders[0], orders[1]),
    ("independence", "none"): pair(0.40, 0.40),
    **{
      ("constant", name): pair(less[name][0] - noise, less[name][1] - noise)
      for name in ("vine", "gaussian")
    },
  }


def _cells(root: Path) -> list[str]:
  """Five replicates at d = 3 and 5, their keys in order."""
  return [
    write_cell(root, _arms(d, noise), dgp="mixture", d=d, rep=rep)
    for d in LESS_CHAIN
    for rep, noise in zip(REPS, NOISE, strict=True)
  ]


def _tables(root: Path) -> dict[str, pd.DataFrame]:
  read = collect(
    [root], arms=[ONEDIR, ORDERS, "constant"], adopt=[Adopted(TRAINING)]
  )
  return simulation.s1_tables(read, paper_vine="orders", reps={None: REPS})


def _edit_scores(root: Path, key: str, keep: str) -> None:
  """Keep the rows of a cell's ``scores`` that the query ``keep`` picks."""
  path = root / "cells" / key / "scores.parquet"
  pd.read_parquet(path).query(keep).to_parquet(path, index=False)


def _means(d: int, arm: str, versus: str) -> tuple[float, float, float]:
  """One comparison's mean on 8 and on 16 points, and its replicates' scale."""
  less = {**LESS_CHAIN[d], "chain": (0.0, 0.0)}
  a, b = less[arm], less[versus]
  # The vine moves by plus the noise, a constant copula by minus it.
  scale = {"chain": 0.0, ORDERS: 1.0}
  spread = abs(scale.get(arm, -1.0) - scale[versus])
  return a[0] - b[0], a[1] - b[1], spread


def _verdict(mean: float, se: float) -> str:
  if abs(mean) <= T4 * se:
    return simulation.NOT_CLEAR
  return "positive" if mean > 0 else "negative"


def test_each_entry_is_read_on_the_first_points_against_the_full_design(
  tmp_path: Path,
) -> None:
  """The table says whether a verdict depends on the number of test points.
  Read on other points than the design's first ones, with another error than
  the full design's behind ``shift_se``, or for another comparison than the
  text cites, it would answer another question; the renormalized averaged
  vine, whose mass is stored for the full design alone, must stay out."""
  _cells(tmp_path)
  tables = _tables(tmp_path)
  entries = tables["table_s1_test_points_entries"]
  assert set(entries["n_test"]) == {8}
  assert set(entries["full_n_test"]) == {M}
  names = {"chain": "chain", "orders": ORDERS}
  arms = {"chain": "chain", "constant-vine": "vine"}
  arms["constant-gaussian"] = "gaussian"
  assert set(zip(entries["arm"], entries["versus"], strict=True)) == {
    ("chain", "orders"),
    *((arm, v) for arm in arms if arm != "chain" for v in names),
  }
  # Two d, two metrics, five comparisons.
  assert len(entries) == 20
  sd = NOISE.std(ddof=1) / 5**0.5
  for _, row in entries.iterrows():
    first, full, spread = _means(
      int(row["d"]), arms[row["arm"]], names[row["versus"]]
    )
    se = spread * sd
    assert row["mean"] == pytest.approx(first)
    assert row["full_mean"] == pytest.approx(full)
    assert row["se"] == pytest.approx(se)
    assert row["full_se"] == pytest.approx(se)
    assert row["shift_se"] == pytest.approx((first - full) / se)
    assert row["verdict"] == _verdict(first, se)
    assert row["full_verdict"] == _verdict(full, se)
    assert row["changes"] == (row["verdict"] != row["full_verdict"])
  assert entries["counted"].all()
  assert set(entries["units"]) == set(entries["full_units"]) == {5}


def test_the_counts_say_which_way_each_verdict_changes(tmp_path: Path) -> None:
  """A verdict lost, one gained and one of the opposite sign are three
  different findings, and an entry's d must not hide in the overall row: the
  counts are what the text cites, by d and over every d."""
  _cells(tmp_path)
  table = _tables(tmp_path)["table_s1_test_points"]
  assert set(table["n_test"]) == {8}
  counts = table[table["metric"] == "kl"].set_index(["arm", "versus", "d"])
  columns = ["entries", "full_clear", "changes", "lost", "gained", "flipped"]
  expected = {
    # d = 3: -0.05 becomes -0.005; d = 5 stays.
    ("chain", "orders", 3): (1, 1, 1, 1, 0, 0),
    ("chain", "orders", 5): (1, 1, 0, 0, 0, 0),
    ("chain", "orders", "all"): (2, 2, 1, 1, 0, 0),
    # d = 3: 0.005 becomes 0.05.
    ("constant-vine", "chain", 3): (1, 0, 1, 0, 1, 0),
    ("constant-vine", "chain", "all"): (2, 1, 1, 0, 1, 0),
    # d = 3: -0.045 becomes 0.045.
    ("constant-vine", "orders", 3): (1, 1, 1, 0, 0, 1),
    ("constant-gaussian", "chain", "all"): (2, 2, 0, 0, 0, 0),
    # The two constant copulas together.
    ("constant", "chain", "all"): (4, 3, 1, 0, 1, 0),
    ("constant", "orders", 5): (2, 2, 0, 0, 0, 0),
  }
  for key, wanted in expected.items():
    assert tuple(counts.loc[key, columns]) == wanted, key
  assert set(counts["left_out"]) == {0}
  largest = counts.loc[("constant", "chain", "all")]
  first, full, spread = _means(3, "gaussian", "chain")
  se = spread * NOISE.std(ddof=1) / 5**0.5
  assert largest["largest_shift_se"] == pytest.approx((first - full) / se)
  named = [f"largest_{c}" for c in ("arm", "dgp", "d", "n", "backend")]
  assert list(largest[named]) == [
    "constant-gaussian",
    "mixture",
    3,
    500,
    TABPFN,
  ]


def test_an_entry_without_every_replicate_is_not_counted(
  tmp_path: Path,
) -> None:
  """An entry some cell of which is not scored on the fewer points would set
  other replicates against the full design's, and one still waiting for a
  replicate is not cited: both must be listed and counted apart, not mixed
  with the verdicts that hold."""
  keys = _cells(tmp_path)
  _edit_scores(
    tmp_path, keys[0], "n_test == 16 or copula_backend != 'gaussian'"
  )
  _edit_scores(tmp_path, keys[7], f"decomposition != '{ORDERS}'")
  tables = _tables(tmp_path)
  entries = tables["table_s1_test_points_entries"]
  entries = entries[entries["metric"] == "kl"].set_index(["arm", "versus", "d"])
  unscored = entries.loc[("constant-gaussian", "chain", 3)]
  assert (unscored["units"], unscored["full_units"]) == (4, 5)
  waiting = entries.loc[("chain", "orders", 5)]
  assert (waiting["units"], waiting["full_units"]) == (4, 4)
  assert np.isnan(cast("float", waiting["full_mean"]))
  assert waiting["verdict"] == waiting["full_verdict"] == ""
  out = {("constant-gaussian", v, 3) for v in ("chain", "orders")}
  out |= {(a, "orders", 5) for a in ("chain", "constant-vine")}
  out |= {("constant-gaussian", "orders", 5)}
  assert set(entries.index[~entries["counted"]]) == out
  assert not entries.loc[~entries["counted"], "changes"].any()
  table = tables["table_s1_test_points"]
  counts = table[table["metric"] == "kl"].set_index(["arm", "versus", "d"])
  chain = counts.loc[("chain", "orders", "all")]
  assert (chain["entries"], chain["left_out"]) == (1, 1)
  assert counts.loc[("chain", "orders", 5), "entries"] == 0
  assert pd.isna(counts.loc[("chain", "orders", 5), "largest_shift_se"])
  assert counts.loc[("constant", "chain", "all"), "left_out"] == 1


def test_the_full_design_side_is_the_tables_own(tmp_path: Path) -> None:
  """The changes are changes of the verdicts the tables show. A full-design
  side that differed from ``chain_vine`` or ``table_s1d`` in any digit would
  count the changes of other verdicts, so it must be refused; and cells of
  two designs share no full design to read."""
  keys = _cells(tmp_path)
  read = collect(
    [tmp_path], arms=[ONEDIR, ORDERS, "constant"], adopt=[Adopted(TRAINING)]
  )
  tables = simulation.s1_tables(read, paper_vine="orders", reps={None: REPS})
  scores = simulation.s1_scores_by_points(read)
  again = simulation.fewer_points_tables(scores, tables, "orders", {None: REPS})
  for name, frame in again.items():
    pd.testing.assert_frame_equal(frame, tables[name], obj=name)
  for name in ("table_s1d", "chain_vine_densities"):
    other = tables[name].assign(mean=tables[name]["mean"] + 1e-15)
    with pytest.raises(ValueError, match="what chain_vine and table_s1d hold"):
      simulation.fewer_points_tables(
        scores, {**tables, name: other}, "orders", {None: REPS}
      )
  only = {M: scores[M]}
  assert not simulation.fewer_points_tables(
    only, tables, "orders", {None: REPS}
  )
  _edit_scores(tmp_path, keys[0], "n_test == 8")
  with pytest.raises(ValueError, match=r"share one test design; got.*8: 1"):
    _tables(tmp_path)


def test_the_command_writes_both_tables(tmp_path: Path) -> None:
  """The final summary is one command, so it must write the table and its
  entries by itself and list them among the paper's vine's."""
  _cells(tmp_path / "runs")
  out = tmp_path / "out"
  argv = ["s1", "--in", str(tmp_path / "runs"), "--adopt", TRAINING]
  for arm in ("constant", ONEDIR, ORDERS):
    argv += ["--arm", arm]
  argv += ["--paper-vine", "orders", "--reps", "5-9", "--include-incomplete-d"]
  assert cli.main([*argv, "--out", str(out)]) == 0
  names = {"table_s1_test_points", "table_s1_test_points_entries"}
  assert names <= set(pd.read_csv(out / "paper_vine.csv")["table"])
  table = pd.read_csv(out / "table_s1_test_points.csv")
  assert set(table["d"]) == {"all", "3", "5"}
  assert set(table["vine_training"].dropna()) == {"folds10"}
  assert len(pd.read_csv(out / "table_s1_test_points_entries.csv")) == 20
