"""The paper's vine (``--paper-vine``) and the options that came with it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary import cli, simulation
from npcc.experiments.summary.collect import Adopted, collect
from tests.experiments._paper_vine_runs import (
  NORI,
  ONEDIR,
  ORDERS,
  REFIT,
  TABPFN,
  TRAINING,
  iid_arms,
  write_rebuild_checks,
  write_runs,
  write_s1,
  write_s2,
  write_s3,
)
from tests.experiments._study_cells import write_cell

GOLDEN = Path(__file__).parent / "data" / "paper_vine_default"

#: Files the change adds beside the tables written before it.
ADDED_FILES: frozenset[str] = frozenset(
  {
    "table_s1c_n",
    "table_s1_test_points",
    "table_s1_test_points_entries",
    "table_s1_vines",
    "table_s4a_unclipped",
    "table_s4b_s1",
    "table_s2_vines",
    "table_s3_vines",
    "table_s4_vines",
    "table_s4d_vines",
    "chain_vine",
    "chain_vine_densities",
    "paper_vine",
    "dropped_arms",
  }
)
#: The tables whose names now say that they read the stored averaged vine or
#: the paper's vine, by study and earlier name.
RENAMED: dict[tuple[str, str], str] = {
  **{
    (study, f"{old}{version}"): f"{new}{version}"
    for study, old, new in (
      ("s1", "table_s1b", "table_s1b_stored_vine"),
      ("s2", "chain_vine", "chain_stored_vine"),
      ("s3", "chain_vine", "chain_stored_vine"),
    )
    for version in ("", "_mass_corrected", "_mass_cv_corrected")
  },
  ("s1", "table_s1b_onedir"): "table_s1b_paper_vine",
  ("s1", "table_s1b_onedir_vine"): "table_s1b_paper_vine_averaged",
  ("s1", "table_s1_onedir_cv"): "table_s1_paper_vine_averaged_cv",
  ("s1", "table_s1_onedir_cv_pooled"): (
    "table_s1_paper_vine_averaged_cv_pooled"
  ),
  ("s3", "table_s3a_chain_vine"): "table_s3a_chain_stored_vine",
  ("s3", "table_s3a_vine_mass"): "table_s3a_stored_vine_mass",
  ("s3", "table_s3a_vine_mass_pooled"): "table_s3a_stored_vine_mass_pooled",
}
#: Columns the t interval adds beside ``beyond_2se`` in the tables written
#: before it.
ADDED_COLUMNS: tuple[str, ...] = ("clear",)
#: Columns single tables gain: the vine S3's recal rows read, and the rules
#: and the status of S4-a's entries.
TABLE_COLUMNS: dict[tuple[str, str], str] = {
  ("s3", "table_s3a_recal"): "vine",
  ("s4", "table_s4a"): "beyond_2se",
  ("s4", "table_s4a_trainings"): "status",
}
#: Quantities and arms of the rows the independence references add.
REFERENCE_QUANTITIES: frozenset[str] = frozenset(
  f"{reference} - {arm}"
  for reference in ("independence", "recal")
  for arm in ("chain", "vine-onedir", "vine-orders")
)
#: Tables whose rows follow the cells' read order, compared sorted.
UNORDERED: frozenset[str] = frozenset(cli.UNORDERED_TABLES)
#: Tables the change alters by design, each with its reason.
CHANGED: dict[tuple[str, str], str] = {
  ("s4", "figure_s4b"): "every k now comes from the K = 10 slice",
}


def _folds5_less_folds10(old: pd.DataFrame) -> pd.DataFrame:
  """The earlier Table S4-a with its 10 less 5 folds the other way round."""
  turned = old["comparison"] == "folds10-folds5"
  new = old.assign(
    mean=old["mean"].where(~turned, -old["mean"]),
    comparison=old["comparison"].where(~turned, "folds5-folds10"),
  )
  for left, right in (("left", "right"), ("left_mean", "right_mean")):
    new[left] = old[left].where(~turned, old[right])
    new[right] = old[right].where(~turned, old[left])
  return new


def _by_key(frame: pd.DataFrame) -> pd.DataFrame:
  keys = [c for c in frame.columns if not pd.api.types.is_float_dtype(frame[c])]
  return frame.sort_values(
    keys, key=lambda c: c.astype(str), kind="mergesort"
  ).reset_index(drop=True)


def _reference_rows(frame: pd.DataFrame) -> pd.Series:
  """The rows the change adds to a table it already wrote."""
  added = pd.Series(False, index=frame.index)
  if "arm" in frame.columns and "versus" in frame.columns:
    # A per-arm table stacked beside it has independence rows of its own.
    held = frame["versus"].notna()
    added |= frame["arm"].isin(simulation.REFERENCE_ARMS) & held
  if "quantity" in frame.columns:
    added |= frame["quantity"].isin(REFERENCE_QUANTITIES)
  if "table" in frame.columns:
    # The check without the clipped points repeats every table, new ones too.
    added |= frame["table"].isin(ADDED_FILES)
  return added


def _read(path: Path, runs: Path | None = None) -> pd.DataFrame:
  if runs is None:
    return pd.read_csv(path)
  text = path.read_text().replace(str(runs), "<runs>")
  copy = path.with_suffix(".normalized")
  copy.write_text(text)
  return pd.read_csv(copy)


@pytest.mark.parametrize("study", ["s1", "s2", "s3", "s4", "s4d"])
def test_the_default_writes_every_table_as_before(
  tmp_path: Path, study: str
) -> None:
  """The paper's vine is the one-direction vine by default, so a summary
  written without the option must equal the one the code wrote before it:
  every table the same rows, the only differences the files added beside
  them, the independence references' rows, the t interval's column, the
  column naming the vine of S3's recal rows, the two tables sorted by key,
  Figure S4-b read from the slice alone, S4-a's status and its 5 folds less
  10 folds, and the names of the tables that read the stored averaged vine
  or the paper's.
  The expected files were written by the code before the change, from these
  runs."""
  commands = write_runs(tmp_path / "runs")
  out = tmp_path / "out"
  assert cli.main([*commands[study], "--out", str(out)]) == 0
  runs = tmp_path / "runs"
  names = {p: p.name.removesuffix(".csv.gz") for p in GOLDEN.glob(f"{study}/*")}
  golden = {RENAMED.get((study, name), name): p for p, name in names.items()}
  written = {p.stem: p for p in out.glob("*.csv")}
  assert set(golden) <= set(written)
  assert set(written) - set(golden) <= ADDED_FILES
  for name, path in sorted(golden.items()):
    if (study, name) in CHANGED:
      continue
    old = pd.read_csv(path)
    new = _read(written[name], runs)
    assert not set(ADDED_COLUMNS) & set(old.columns), name
    new = new.drop(columns=list(ADDED_COLUMNS), errors="ignore")
    if (study, name) in TABLE_COLUMNS:
      new = new.drop(columns=TABLE_COLUMNS[study, name])
    if name == "table_s4a":
      old = _folds5_less_folds10(old)
    if name in UNORDERED:
      old, new = _by_key(old), _by_key(new)
    added = _reference_rows(new)
    if added.any():
      assert not _reference_rows(old).any(), name
      new = new[~added].reset_index(drop=True)
    pd.testing.assert_frame_equal(
      new, old, check_dtype=False, rtol=1e-9, atol=1e-12, obj=name
    )


def _s1(tmp_path: Path, *extra: str) -> Path:
  runs = tmp_path / "runs"
  if not runs.exists():
    write_s1(runs)
  out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
  argv = ["s1", "--in", str(runs), "--adopt", TRAINING, "--arm", "constant"]
  argv.append("--include-incomplete-d")
  assert cli.main([*argv, *extra, "--out", str(out)]) == 0
  return out


def test_orders_is_read_wherever_the_one_direction_vine_was(
  tmp_path: Path,
) -> None:
  """Named the paper's vine, the order mixture must take the one-direction
  vine's place in every table that reads the paper's vine, under the same
  file names, and the sidecar must say so; read as an arm of its own, the
  one-direction vine stays in the tables of every arm."""
  asked = ["--arm", ONEDIR, "--arm", ORDERS, "--arm", REFIT]
  onedir = _s1(tmp_path, *asked)
  orders = _s1(tmp_path, *asked, "--paper-vine", "orders")
  table = pd.read_csv(orders / "table_s1b_paper_vine.csv")
  assert set(table["arm"]) == {ORDERS}
  assert set(pd.read_csv(onedir / "table_s1b_paper_vine.csv")["arm"]) == {
    ONEDIR
  }
  s1c = pd.read_csv(orders / "table_s1c.csv")
  assert set(s1c["reference"]) == {"orders", "chain"}
  s1d = pd.read_csv(orders / "table_s1d.csv")
  assert "orders" in set(s1d["versus"])
  assert "onedir" not in set(s1d["versus"])
  assert set(s1d.loc[s1d["versus"] == "orders", "versus_arm"]) == {ORDERS}
  sidecar = pd.read_csv(orders / "paper_vine.csv")
  assert set(sidecar["paper_vine"]) == {"orders"}
  assert {"table_s1b_paper_vine", "table_s1c", "table_s1d"} <= set(
    sidecar["table"]
  )
  manifest = json.loads((orders / "manifest.json").read_text())
  assert manifest["paper_vine"] == {"named": "orders", "read": "orders"}
  levels = pd.read_csv(orders / "figure_s1a.csv")
  assert {ONEDIR, ORDERS} <= set(levels["arm"])


def test_the_vines_table_sets_every_version_side_by_side(
  tmp_path: Path,
) -> None:
  """The supplement compares the averaged vine, both densities and the
  chain in one table, pooled over processes and n by learner and d, each
  less the paper's vine; a version no cell holds must have a row saying so
  rather than no row, so the table never reads as complete without it."""
  out = _s1(tmp_path, "--arm", ONEDIR, "--arm", REFIT)
  table = pd.read_csv(out / "table_s1_vines.csv")
  kl = table[(table["metric"] == "kl") & (table["d"] == 3)]
  tabpfn = kl[kl["backend"] == TABPFN].set_index("vine_version")
  assert set(tabpfn.index) == set(simulation.VINE_VERSIONS)
  assert tabpfn.loc["orders", "units"] == 0
  assert tabpfn.loc["orders", "note"] == simulation.NOT_HELD
  assert tabpfn.loc["onedir", "diff_mean"] == pytest.approx(0.0)
  assert bool(tabpfn.loc["onedir", "paper"])
  # Three replicates, each the mean of its four cells (two DGPs, two n).
  assert tabpfn.loc["chain", "units"] == 3
  assert tabpfn.loc["chain", "cells"] == 12
  both = _s1(tmp_path, "--arm", ONEDIR, "--arm", ORDERS)
  table = pd.read_csv(both / "table_s1_vines.csv")
  held = table[(table["metric"] == "kl") & (table["vine_version"] == "orders")]
  assert set(held["units"]) == {3}


def _gain_cells(root: Path) -> list[np.ndarray]:
  """Two replicates whose chain and one-direction vine hold five members."""
  rng = np.random.default_rng(7)
  members = []
  for rep in range(2):
    arms = iid_arms(rng, TABPFN, 0.0, constants=False)
    onedir = -(0.3 + 0.2 * rng.standard_normal((5, 16)))
    arms[(ONEDIR, TABPFN)] = (onedir, onedir / 2)
    members.append(onedir)
    write_cell(root, arms, d=3, n=500, rep=rep)
  return members


def test_the_averaging_gain_reads_the_stored_members_in_order(
  tmp_path: Path,
) -> None:
  """table_s4b_s1 reads Figure S4-b's curve in S1's own cells: at k = 5 it
  must be the stored mixture the per-arm tables read, at k = 1 the first
  member alone, and k = 1 less k = 5 must be paired within a replicate,
  its error the paired one; any other reading would mix an order of the
  members or a replicate's spread into the gain."""
  members = _gain_cells(tmp_path / "runs")
  collected = collect(
    [tmp_path / "runs"], arms=(ONEDIR,), adopt=[Adopted(TRAINING)]
  )
  tables = simulation.s1_tables(collected)
  gain = tables["table_s4b_s1"].set_index("arm")
  levels = tables["figure_s1a"]
  stored = levels[(levels["arm"] == ONEDIR) & (levels["metric"] == "kl")]
  assert gain.loc[ONEDIR, "kl_k5"] == pytest.approx(stored["mean"].item())

  def kl(ratios: np.ndarray) -> float:
    top = ratios.max(axis=0)
    mixed = top + np.log(np.exp(ratios - top).mean(axis=0))
    return float(-mixed.mean())

  first = [kl(m[:1]) for m in members]
  every = [kl(m) for m in members]
  assert gain.loc[ONEDIR, "kl_k1"] == pytest.approx(np.mean(first))
  diff = np.subtract(first, every)
  assert gain.loc[ONEDIR, "kl_k1_k5"] == pytest.approx(diff.mean())
  assert gain.loc[ONEDIR, "kl_k1_k5_se"] == pytest.approx(
    diff.std(ddof=1) / np.sqrt(2)
  )
  assert gain.loc[ONEDIR, "kl_k1_k5_units"] == 2
  assert set(gain.index) == {"chain", ONEDIR}
  assert set(gain["paper_vine"]) == {"onedir"}


def _failing(root: Path, *, failing: tuple[str, int, int]) -> str:
  """S1's runs with one rebuild failing its check; its key."""
  write_s1(root, d=(3,))
  dgp, n, rep = failing
  key = f"iid__{dgp}__d3__n{n}__{TABPFN}__pf5__r{rep}"
  write_rebuild_checks(root, key, "fail")
  return key


def test_a_failed_rebuild_loses_its_arms_in_every_s1_table(
  tmp_path: Path,
) -> None:
  """A rebuild that fails its check leaves all three of its arms in
  doubt, so they must leave every table -- the mass rows and the per-arm
  tables too, not only the one-direction ones -- while the chain, the
  stored vine and the references stay; each drop must be listed with its
  reason, and the entry must show the replicates it lost."""
  runs = tmp_path / "runs"
  key = _failing(runs, failing=("vine", 500, 1))
  out = tmp_path / "out"
  argv = ["s1", "--in", str(runs), "--adopt", TRAINING, "--arm", ONEDIR]
  argv.append("--include-incomplete-d")
  assert cli.main([*argv, "--arm", REFIT, "--out", str(out)]) == 0
  dropped = pd.read_csv(out / "dropped_arms.csv")
  assert set(dropped["cell"]) == {key}
  # The order mixture is held but not asked for, so it is never read.
  assert set(dropped["arm"]) == {ONEDIR, REFIT}
  assert dropped["reason"].str.startswith("rebuild check failed on").all()
  levels = pd.read_csv(out / "figure_s1a.csv")
  entry = (
    (levels["dgp"] == "vine")
    & (levels["n"] == 500)
    & (levels["backend"] == TABPFN)
    & (levels["metric"] == "kl")
  )
  units = levels[entry].set_index("arm")["units"]
  assert units[ONEDIR] == 2
  assert units["chain"] == units["vine"] == 3
  mass = pd.read_csv(out / "mass_units.csv")
  assert key not in set(mass.loc[mass["arm"] == ONEDIR, "cell"])
  assert key in set(mass.loc[mass["arm"] == "vine", "cell"])
  onedir = pd.read_csv(out / "table_s1b_paper_vine.csv")
  row = onedir[
    (onedir["dgp"] == "vine")
    & (onedir["n"] == 500)
    & (onedir["backend"] == TABPFN)
    & (onedir["metric"] == "kl")
  ].iloc[0]
  assert row["units"] == 2
  assert row["refit_failed"] == 1
  clean = tmp_path / "clean"
  shutil.copytree(runs, clean)
  write_rebuild_checks(clean, key, "pass")
  again = tmp_path / "again"
  argv[2] = str(clean)
  assert cli.main([*argv, "--arm", REFIT, "--out", str(again)]) == 0
  pd.testing.assert_frame_equal(
    pd.read_csv(out / "table_s1b_stored_vine.csv"),
    pd.read_csv(again / "table_s1b_stored_vine.csv"),
  )
  gain = [pd.read_csv(f / "table_s1c_gain.csv") for f in (out, again)]
  chain = [g[g["arm"] == "chain"].reset_index(drop=True) for g in gain]
  pd.testing.assert_frame_equal(*chain)


def test_a_failed_rebuild_in_s3_leaves_its_densities_out(
  tmp_path: Path,
) -> None:
  """S3's overlay leaves the refit behind, so its check is read off the
  density's own arms row; a failed one must leave S3's tables like S1's,
  listed, the series' chain and vine kept."""
  runs = tmp_path / "runs"
  write_s3(runs)
  key = "forecasting__seasonal__d3__n1460__timesfm__L365__native__r1"
  write_rebuild_checks(runs, key, "fail")
  out = tmp_path / "out"
  argv = ["s3", "--in", str(runs), "--arm", "vine-onedir", "--out", str(out)]
  assert cli.main(argv) == 0
  dropped = pd.read_csv(out / "dropped_arms.csv")
  assert set(dropped["cell"]) == {key}
  # Only the arms read are listed: the refit and orders are not asked for.
  assert set(dropped["arm"]) == {"vine-onedir"}
  table = pd.read_csv(out / "table_s3a.csv")
  entry = (
    (table["backend"] == "timesfm")
    & (table["context_length"] == 365)
    & (table["metric"] == "kl")
  )
  units = table[entry].set_index("arm")["units"]
  assert units["vine-onedir"] == 3
  assert units["chain"] == units["vine"] == 4


def test_the_independence_references_enter_every_d(tmp_path: Path) -> None:
  """Table S1-d sets the constant copulas beside the chain and the paper's
  vine; the independence copula less each must be there too at every d,
  including one without constant copulas, so the paper reads both
  references from one table."""
  runs = tmp_path / "runs"
  write_s1(runs, d=(3,))
  rng = np.random.default_rng(3)
  for rep in range(3):
    arms = iid_arms(rng, TABPFN, 0.0, constants=False)
    key = write_cell(runs, arms, d=20, n=1000, rep=rep)
    write_rebuild_checks(runs, key)
  out = _s1(tmp_path, "--arm", ONEDIR)
  s1d = pd.read_csv(out / "table_s1d.csv")
  rows = s1d[(s1d["arm"] == "independence") & (s1d["metric"] == "kl")]
  assert set(rows["d"]) == {3, 20}
  assert set(rows["versus"]) == {"chain", "onedir"}
  at20 = rows[(rows["d"] == 20) & (rows["versus"] == "chain")].iloc[0]
  assert at20["units"] == 3
  assert at20["mean"] == pytest.approx(0.30, abs=0.05)


def test_reps_by_d_restricts_every_arm_at_that_d_alone(
  tmp_path: Path,
) -> None:
  """At d = 20 S1 may read replicates 5-9 for every estimator; each arm,
  the constant copulas, the mass rows and the paper's vine tables must
  then read the same replicates, and every other d all of its own."""
  runs = tmp_path / "runs"
  rng = np.random.default_rng(11)
  for d in (3, 5):
    for rep in range(10):
      key = write_cell(runs, iid_arms(rng, TABPFN, 0.0), d=d, rep=rep)
      write_rebuild_checks(runs, key)
  out = _s1(tmp_path, "--arm", ONEDIR, "--reps", "5=5-9")
  levels = pd.read_csv(out / "figure_s1a.csv")
  units = levels.groupby("d")["units"].agg(set)
  assert units[5] == {5}
  assert units[3] == {10}
  s1d = pd.read_csv(out / "table_s1d.csv")
  assert set(s1d.loc[s1d["d"] == 5, "units"]) == {5}
  mass = pd.read_csv(out / "mass_units.csv")
  assert set(mass.loc[mass["d"] == 5, "rep"]) == set(range(5, 10))
  gain = pd.read_csv(out / "table_s4b_s1.csv")
  assert set(gain.loc[gain["d"] == 5, "units"]) == {5}
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["reps"] == [{"d": 5, "reps": [5, 6, 7, 8, 9]}]


@pytest.mark.parametrize(
  ("text", "parsed"),
  [
    ("3-12", {None: tuple(range(3, 13))}),
    ("20=5-9", {20: (5, 6, 7, 8, 9)}),
    ("20=5-9,10=0-1,3", {20: (5, 6, 7, 8, 9), 10: (0, 1, 3)}),
  ],
)
def test_reps_reads_every_d_or_one(
  text: str, parsed: dict[int | None, tuple[int, ...]]
) -> None:
  """``--reps 3-12`` must keep its meaning for every d, and a ``D=`` token
  must start that d's replicates, a bare one after it extending them."""
  assert cli._dim_reps(text) == parsed


def test_a_d_named_twice_in_reps_is_refused(tmp_path: Path) -> None:
  """Two restrictions of one d would silently intersect; refuse them."""
  runs = tmp_path / "runs"
  write_cell(runs, iid_arms(np.random.default_rng(0), TABPFN, 0.0), rep=0)
  argv = [
    "s1",
    "--in",
    str(runs),
    "--out",
    str(tmp_path / "out"),
    "--include-incomplete-d",
  ]
  with pytest.raises(SystemExit):
    cli.main([*argv, "--reps", "3=0", "--reps", "3=1"])


def test_added_rows_replace_the_cells_own(tmp_path: Path) -> None:
  """A root arms were added into holds only those arms' rows: they must
  be read beside the cell, in place of its rows of the same labels, every
  other arm read from the cell, and each copy listed."""
  runs, added = tmp_path / "runs", tmp_path / "added"
  rng = np.random.default_rng(5)
  arms = iid_arms(rng, TABPFN, 0.0, constants=False)
  key = write_cell(runs, arms, rep=0)
  later = {(ONEDIR, TABPFN): arms[(ONEDIR, TABPFN)]}
  later[(ONEDIR, TABPFN)] = (np.full((1, 16), -0.9), np.full((1, 16), -0.4))
  write_cell(added, later, rep=0)
  out = tmp_path / "out"
  argv = ["s1", "--in", str(runs), "--added", str(added), "--arm", ONEDIR]
  argv.append("--include-incomplete-d")
  assert cli.main([*argv, "--adopt", TRAINING, "--out", str(out)]) == 0
  levels = pd.read_csv(out / "figure_s1a.csv")
  kl = levels[levels["metric"] == "kl"].set_index("arm")["mean"]
  assert kl[ONEDIR] == pytest.approx(0.9)
  assert kl["chain"] == pytest.approx(0.30, abs=0.05)
  listed = pd.read_csv(out / "added_arms.csv")
  assert listed["cell"].tolist() == [key]
  assert listed["status"].tolist() == ["read"]


def test_s1c_by_n_reads_the_cells_holding_the_paper_vine(
  tmp_path: Path,
) -> None:
  """Where the paper's vine was run at one n alone, Table S1-c by n must
  read it there, list the cells that lack it, and never take the other
  density in its place."""
  runs = tmp_path / "runs"
  write_s1(runs, d=(3,))
  for path in (runs / "cells").iterdir():
    if "__n500__" not in path.name:
      continue
    for name in ("scores", "pointwise"):
      table = pd.read_parquet(path / f"{name}.parquet")
      table = table[table["decomposition"] != ORDERS]
      table.to_parquet(path / f"{name}.parquet", index=False)
  out = _s1(
    tmp_path, "--arm", ONEDIR, "--arm", ORDERS, "--paper-vine", "orders"
  )
  by_n = pd.read_csv(out / "table_s1c_n.csv")
  rows = by_n[
    (by_n["dgp"] == "all")
    & (by_n["arm"] == "chain")
    & (by_n["backend"] == NORI)
    & (by_n["metric"] == "kl")
    & (by_n["reference"] == "orders")
  ].set_index("n")
  assert list(rows.index) == [1000]
  missing = pd.read_csv(out / "paper_vine_missing.csv")
  assert set(missing["n"]) == {500}
  assert len(missing) == 12
  assert set(missing["paper_vine"]) == {"orders"}


def test_figure_s4b_reads_every_k_from_the_slice(tmp_path: Path) -> None:
  """S1's members and the slice's agree only where both ran on one card
  type, so a curve joining them at k = 5 would mix a card change into the
  step to k = 6; every k must come from the K = 10 slice."""
  commands = write_runs(tmp_path / "runs")
  out = tmp_path / "out"
  assert cli.main([*commands["s4"], "--out", str(out)]) == 0
  curve = pd.read_csv(out / "figure_s4b.csv")
  vine = curve[
    (curve["arm"] == "vine")
    & (curve["metric"] == "kl")
    & (curve["backend"] == TABPFN)
  ].set_index("k")
  assert list(vine.index) == list(range(1, 11))
  k = collect([tmp_path / "runs" / "s4-k"], adopt=[Adopted(TRAINING)]).tables[
    "scores"
  ]
  top = k[
    (k["decomposition"] == "vine")
    & (k["metric"] == "kl")
    & (k["backend"] == TABPFN)
    & (k["n_test"] == k["n_test"].max())
  ]
  means = top.groupby("k")["value"].mean()
  assert vine["mean"].to_numpy() == pytest.approx(means.to_numpy())


def _fallback_runs(root: Path) -> list[str]:
  """S1 and S4-a's two runs where Nori's S1 cells lack the order mixture.

  Returns the s4 command's arguments but ``--out``.
  """
  rng = np.random.default_rng(13)
  for backend in (TABPFN, NORI):
    for rep in range(2):
      arms = iid_arms(rng, backend, 0.01 * rep, constants=False)
      if backend == NORI:
        del arms[(ORDERS, backend)]
      write_cell(root / "s1", arms, d=5, n=500, backend=backend, rep=rep)
      for part, folds in (("pit", 1), ("pit5", 5)):
        own = iid_arms(rng, backend, 0.02, vine="vine", constants=False)
        write_cell(
          root / part,
          own,
          pit_folds=folds,
          d=5,
          n=500,
          backend=backend,
          rep=rep,
        )
  return [
    "s4",
    *(a for p in ("s1", "pit", "pit5") for a in ("--in", f"{p}={root / p}")),
    "--adopt",
    f"s1:{TRAINING}",
    *(a for arm in (ONEDIR, ORDERS) for a in ("--arm", arm)),
    *(a for arm in ("vine-onedir", "vine-orders") for a in ("--arm", arm)),
  ]


def test_a_declared_fallback_reads_one_vine_per_unit_in_s4a(
  tmp_path: Path,
) -> None:
  """Where S1's cells hold the order mixture for some learners alone, S4-a
  may read the one-direction vine for the others, but only as a declared
  choice, per unit and in all three trainings alike -- a comparison of the
  order mixture with the one-direction vine would measure the vines, not
  the trainings -- each table saying which vine its rows read and the
  units that fell back listed."""
  argv = _fallback_runs(tmp_path / "runs")
  out = tmp_path / "fallback"
  extra = ["--paper-vine", "orders", "--paper-vine-fallback", "s4a=onedir"]
  assert cli.main([*argv, *extra, "--out", str(out)]) == 0
  table = pd.read_csv(out / "table_s4a.csv")
  vine = table[table["decomposition"] == "vine"]
  kinds = vine.groupby("backend")["vine_kind"].agg(set)
  assert kinds[TABPFN] == {"orders"}
  assert kinds[NORI] == {"onedir"}
  assert table.loc[table["decomposition"] == "chain", "vine_kind"].isna().all()
  fell = pd.read_csv(out / "paper_vine_fallback.csv")
  assert set(fell["backend"]) == {NORI}
  assert len(fell) == 2
  assert set(fell["trainings"]) == {"folds10,folds5,insample"}
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["paper_vine_fallback"] == {"s4a": "onedir"}
  key = ["decomposition", "backend", "comparison", "metric"]
  for vine_name, backend in (("onedir", NORI), ("orders", TABPFN)):
    plain = tmp_path / vine_name
    assert (
      cli.main([*argv, "--paper-vine", vine_name, "--out", str(plain)]) == 0
    )
    alone = pd.read_csv(plain / "table_s4a.csv")
    mine = vine[vine["backend"] == backend].set_index(key)["mean"]
    theirs = alone[
      (alone["decomposition"] == "vine") & (alone["backend"] == backend)
    ].set_index(key)["mean"]
    assert mine.to_numpy() == pytest.approx(theirs.loc[mine.index].to_numpy())


def test_s4a_shows_no_entry_where_a_cell_lacks_the_paper_vine(
  tmp_path: Path,
) -> None:
  """Where S1's cells or S4's own lack the paper's vine for a learner, S4-a
  has no result for its vine. Read from the arms alone, a learner whose
  S4 cells lack the vine too would leave the table without a word, and one
  whose cells hold it in part would show a mean over fewer replicates.
  Its entries must stay, blank and marked, its units be listed, and the
  chain's keep their results."""
  argv = _fallback_runs(tmp_path / "runs")
  for path in (tmp_path / "runs" / "pit" / "cells").iterdir():
    if NORI not in path.name:
      continue
    for name in ("scores", "pointwise"):
      frame = pd.read_parquet(path / f"{name}.parquet")
      frame = frame[frame["decomposition"] != "vine-orders"]
      frame.to_parquet(path / f"{name}.parquet", index=False)
  out = tmp_path / "out"
  assert cli.main([*argv, "--paper-vine", "orders", "--out", str(out)]) == 0
  table = pd.read_csv(out / "table_s4a.csv", keep_default_na=False)
  key = ["decomposition", "backend"]
  nori = table.set_index(key).loc[("vine", NORI)]
  assert set(nori["comparison"]) == {
    "insample-folds5",
    "insample-folds10",
    "folds5-folds10",
  }
  assert set(nori["units"]) == {0}
  assert set(nori["missing"]) == {2}
  assert set(nori["status"]) == {"incomplete"}
  assert set(nori["mean"]) == {""}
  for held in (("vine", TABPFN), ("chain", NORI)):
    rows = table.set_index(key).loc[held]
    assert set(rows["units"]) == {2}
    assert set(rows["status"]) == {""}
  units = pd.read_csv(out / "table_s4a_units.csv")
  units = units.set_index(key).loc[("vine", NORI)]
  assert set(units["insample"]) == {"missing"}
  assert set(units["folds5"]) == {"held"}
  assert set(units["folds10"]) == {"missing"}


def test_a_fallback_is_refused_where_it_cannot_be_a_choice(
  tmp_path: Path,
) -> None:
  """A fallback to the paper's own vine, or outside S4, would be no
  declared choice at all; both are refused."""
  argv = _fallback_runs(tmp_path / "runs")
  with pytest.raises(SystemExit):
    cli.main(
      [
        *argv,
        "--paper-vine-fallback",
        "s4a=onedir",
        "--out",
        str(tmp_path / "a"),
      ]
    )
  runs = tmp_path / "runs" / "s1"
  with pytest.raises(SystemExit):
    cli.main(
      [
        "s1",
        "--in",
        str(runs),
        "--paper-vine",
        "orders",
        "--paper-vine-fallback",
        "s4a=onedir",
        "--include-incomplete-d",
        "--out",
        str(tmp_path / "b"),
      ]
    )


@pytest.mark.parametrize("study", ["s1", "s2", "s3"])
def test_chain_vine_is_the_chain_less_the_paper_vine(
  tmp_path: Path, study: str
) -> None:
  """``chain_vine.csv`` held the chain less the stored averaged vine
  whatever ``--paper-vine`` said, so a table built from it reported a vine
  the paper does not read. It must change with the option, hold that
  vine's differences and name it in every row, while the tables of the
  stored vine, under names that say so, do not move."""
  command = write_runs(tmp_path / "runs")[study]
  vine = "vine" if study == "s3" else TRAINING
  labels = {name: f"{vine}-{name}" for name in ("onedir", "orders")}
  collected = collect(
    [tmp_path / "runs" / study],
    arms=tuple(labels.values()),
    adopt=[Adopted(TRAINING)] if study != "s3" else [],
  )
  unit = ["dgp", "d", "n", "backend", "metric", "rep"]
  if study == "s1":
    command = [*command, "--reps", "0-2"]
  if study == "s3":
    # Its command leaves replicate 0 out.
    collected = collected.restrict((1, 2, 3))
    unit = ["d", "context_length", "native_levels", "backend", "metric", "rep"]
  scores = collected.tables["scores"]
  # An arm is read at its full mixture, on every test point.
  full = scores.sort_values(["n_test", "k"])
  full = full.groupby([*unit, "decomposition"]).last()
  wide = full["value"].unstack("decomposition")
  stored = "table_s1b_stored_vine" if study == "s1" else "chain_stored_vine"
  written = {}
  for name, label in labels.items():
    out = tmp_path / name
    argv = [*command, "--arm", labels["orders"], "--paper-vine", name]
    assert cli.main([*argv, "--out", str(out)]) == 0
    table = pd.read_csv(out / "chain_vine.csv")
    assert set(table["vine"]) == {label}
    expected = (wide["chain"] - wide[label]).groupby(level=unit[:-1]).mean()
    means = table.set_index(unit[:-1])["mean"]
    assert len(means) == len(expected)
    assert means.to_numpy() == pytest.approx(expected[means.index].to_numpy())
    sidecar = pd.read_csv(out / "paper_vine.csv").set_index("table")
    assert sidecar.loc["chain_vine", "vine"] == name
    written[name] = {p.stem: p.read_text() for p in out.glob("*.csv")}
  onedir, orders = written["onedir"], written["orders"]
  assert onedir["chain_vine"] != orders["chain_vine"]
  for version in ("", "_mass_corrected", "_mass_cv_corrected"):
    name = f"{stored}{version}"
    assert onedir[name] == orders[name]
    assert f"chain_vine{version}" not in orders or not version


@pytest.mark.parametrize("study", ["s1", "s2", "s3", "s4", "s4d"])
def test_no_file_named_chain_vine_holds_another_vine(
  tmp_path: Path, study: str
) -> None:
  """A reader takes any ``chain_vine*`` file of these studies for the
  paper's vine; one that held another, or named none, would be read as it.
  ``chain_vine_densities`` sets both vine densities side by side, so each
  of its rows must name its own, and never the averaged vine. No file or
  row of the check may carry the one-direction vine's name either while
  its numbers are the order mixture's."""
  command = write_runs(tmp_path / "runs")[study]
  labels = (ORDERS, "svine-folds10-orders", "vine-orders")
  asked = [a for label in labels for a in ("--arm", label)]
  out = tmp_path / "out"
  argv = [*command, *asked, "--paper-vine", "orders", "--out", str(out)]
  assert cli.main(argv) == 0
  files = {p.stem: pd.read_csv(p) for p in out.glob("chain_vine*.csv")}
  assert bool(files) == (study in ("s1", "s2", "s3"))
  densities = files.pop("chain_vine_densities", None)
  vine = "vine" if study == "s3" else TRAINING
  for name, table in files.items():
    assert set(table["vine"]) == {f"{vine}-orders"}, name
  if densities is not None:
    assert set(densities["vine"]) == {f"{vine}-onedir", f"{vine}-orders"}
  named = {p.stem for p in out.glob("*.csv")}
  for path in out.glob("table_*_unclipped.csv"):
    named |= set(pd.read_csv(path)["table"])
  assert not [name for name in named if "onedir" in name]


def test_s3s_chain_vine_is_the_difference_its_constant_table_gives(
  tmp_path: Path,
) -> None:
  """The forecasting tables read the chain less the paper's vine from
  ``table_s3a_constant.csv``; ``chain_vine.csv`` must give the same
  numbers, or one comparison would have two values."""
  command = write_runs(tmp_path / "runs")["s3"]
  out = tmp_path / "out"
  argv = [*command, "--arm", "vine-orders", "--paper-vine", "orders"]
  assert cli.main([*argv, "--out", str(out)]) == 0
  constant = pd.read_csv(out / "table_s3a_constant.csv")
  entry = ["d", "context_length", "native_levels", "backend", "metric"]
  values = ["units", "mean", "se", "beyond_2se"]
  expected = constant[constant["quantity"] == "chain - vine-orders"]
  pd.testing.assert_frame_equal(
    pd.read_csv(out / "chain_vine.csv")[[*entry, *values]],
    expected.sort_values(entry, ignore_index=True)[[*entry, *values]],
  )


@pytest.mark.parametrize("study", ["s1", "s2"])
def test_chain_vine_densities_keeps_the_columns_its_reader_takes(
  tmp_path: Path, study: str
) -> None:
  """The paper's table of the unconditional setting reads
  ``chain_vine_densities.csv`` by these columns, and picks a row by its
  ``vine``; ``chain_vine.csv`` must be its rows of the paper's vine, or
  the two files would give two values for one entry. What S1 adds, which
  replicates an entry holds, must come after the shared columns."""
  command = write_runs(tmp_path / "runs")[study]
  out = tmp_path / "out"
  argv = [*command, "--arm", ORDERS, "--paper-vine", "orders"]
  if study == "s1":
    argv += ["--reps", "0-2"]
  assert cli.main([*argv, "--out", str(out)]) == 0
  densities = pd.read_csv(out / "chain_vine_densities.csv")
  entry = ["dgp", "d", "n", "backend", "metric", "vine"]
  rules = ["units", "mean", "se", "beyond_2se", "clear"]
  held = ["reps", "complete"] if study == "s1" else []
  assert list(densities.columns) == [*entry, *rules, *held]
  pd.testing.assert_frame_equal(
    densities, densities.sort_values(entry, ignore_index=True)
  )
  # Two DGPs, two n, two backends, two metrics and two vines; S1 at two d.
  assert len(densities) == (64 if study == "s1" else 32)
  assert set(densities["units"]) == {3}
  paper = pd.read_csv(out / "chain_vine.csv").drop(columns="vine_training")
  pd.testing.assert_frame_equal(
    paper, densities[densities["vine"] == ORDERS].reset_index(drop=True)
  )


def test_reps_say_which_replicates_make_an_entry_complete(
  tmp_path: Path,
) -> None:
  """S1 runs its order mixture at d = 20 on replicates 5-9 alone. Held to
  0-9 at every d, those entries showed no mean though every cell asked for
  was in; held to nothing, a partial entry would read as a finished one.
  Each of the three files must follow ``--reps``, d by d, and 0-9 where a d
  has none named."""
  asked = ("--arm", ONEDIR, "--arm", ORDERS, "--paper-vine", "orders")
  partly = _s1(tmp_path, *asked, "--reps", "3=1-2")
  every = _s1(tmp_path, *asked, "--reps", "3=1-2,5=0-2")
  for name in ("table_s1b_paper_vine", "chain_vine", "chain_vine_densities"):
    for out, whole in ((partly, {3}), (every, {3, 5})):
      table = pd.read_csv(out / f"{name}.csv", keep_default_na=False)
      complete = table["complete"].astype(bool)
      assert set(table.loc[complete, "d"]) == whole
      assert set(table.loc[~complete, "d"]) == {3, 5} - whole
      held = table.groupby("d")[["reps", "units"]].agg(set)
      assert held["reps"].to_dict() == {3: {"1-2"}, 5: {"0-2"}}
      assert held["units"].to_dict() == {3: {2}, 5: {3}}
      for column in ("mean", "se"):
        assert (table.loc[complete, column] != "").all()
        assert (table.loc[~complete, column] == "").all()
      if "clear" in table.columns:
        rules = table.loc[~complete, ["beyond_2se", "clear"]]
        assert not rules.astype(bool).any(axis=None)


def test_chain_vine_is_left_out_where_no_cell_holds_the_paper_vine(
  tmp_path: Path,
) -> None:
  """With the paper's vine not asked for, a ``chain_vine.csv`` could only
  read another vine; it must not be written, and the stored vine's tables
  still must."""
  command = write_runs(tmp_path / "runs")["s2"]
  out = tmp_path / "out"
  argv = [*command, "--paper-vine", "orders", "--out", str(out)]
  assert cli.main(argv) == 0
  assert not (out / "chain_vine.csv").exists()
  assert not pd.read_csv(out / "chain_stored_vine.csv").empty
  densities = pd.read_csv(out / "chain_vine_densities.csv")
  assert set(densities["vine"]) == {ONEDIR}


def _s2_summary(tmp_path: Path, name: str, *extra: str) -> Path:
  """S2's summary of the synthetic runs, under ``name``."""
  runs = tmp_path / "s2-runs"
  if not runs.exists():
    write_s2(runs)
  out = tmp_path / name
  argv = ["s2", "--in", str(runs), "--adopt", TRAINING, "--arm", "constant"]
  assert cli.main([*argv, *extra, "--out", str(out)]) == 0
  return out


def test_s1_sets_its_chain_less_vine_beside_s2s(tmp_path: Path) -> None:
  """What the covariates add to the chain's difference from the vine is
  S1's less S2's at d = 5, for the vine the paper reads. The studies are
  not paired, so the errors must combine as independent; read at another
  d, or with another vine on one side, the difference would mix the
  dimension or the estimator into it."""
  asked = ("--arm", ONEDIR, "--arm", ORDERS, "--paper-vine", "orders")
  s2 = _s2_summary(tmp_path, "s2-orders", *asked)
  out = _s1(tmp_path, *asked, "--reps", "0-2", "--s2-summary", str(s2))
  table = pd.read_csv(out / "table_s1b_s2.csv")
  assert set(table["vine"]) == {ORDERS}
  assert set(table["d"]) == {5}
  assert len(table) == 16
  entry = ["dgp", "d", "n", "backend", "metric"]
  rows = table.set_index(entry)
  sides = {}
  for study, folder in (("s1", out), ("s2", s2)):
    side = pd.read_csv(folder / "chain_vine.csv").set_index(entry)
    sides[study] = side.loc[rows.index]
    for column in ("units", "mean", "se"):
      assert rows[f"{study}_{column}"].to_numpy() == pytest.approx(
        sides[study][column].to_numpy()
      )
  mean = sides["s1"]["mean"] - sides["s2"]["mean"]
  se = np.sqrt(sides["s1"]["se"] ** 2 + sides["s2"]["se"] ** 2)
  assert rows["mean"].to_numpy() == pytest.approx(mean.to_numpy())
  assert rows["se"].to_numpy() == pytest.approx(se.to_numpy())
  assert (rows["beyond_2se"] == (mean.abs() > 2 * se)).all()
  sidecar = pd.read_csv(out / "paper_vine.csv")
  assert {"chain_vine", "table_s1b_s2"} <= set(sidecar["table"])
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["s2_summary"]["paper_vine"] == "orders"


def test_s1_refuses_an_s2_summary_on_another_vine(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A summary of S2 written for the other vine, or holding none, would
  leave the control's rows of the paper's vine out without a word; it must
  be refused before the cells are read, naming what the folder holds."""
  both = ("--arm", ONEDIR, "--arm", ORDERS)
  other = _s2_summary(tmp_path, "s2-onedir", *both)
  none = _s2_summary(tmp_path, "s2-averaged", "--paper-vine", "orders")
  for folder, got in (
    (other, "whose manifest names onedir"),
    (none, "chain_vine_densities.csv holds none"),
  ):
    with pytest.raises(SystemExit):
      _s1(
        tmp_path, *both, "--paper-vine", "orders", "--s2-summary", str(folder)
      )
    error = capsys.readouterr().err
    assert "--s2-summary must name a summary of S2 on the vine S1" in error
    assert got in error


def test_the_vine_control_refuses_another_training() -> None:
  """Two trainings of one vine are two estimators: joined on the entry
  alone, S1's 10-fold vine would be read less S2's 5-fold one."""
  row = {"dgp": "vine", "d": 5, "n": 500, "backend": TABPFN, "metric": "kl"}
  stats = {"units": 10, "mean": 0.1, "se": 0.01}
  s1 = pd.DataFrame([{**row, "vine": ORDERS, **stats}])
  s2 = pd.DataFrame([{**row, "vine": "vine-folds5-orders", **stats}])
  with pytest.raises(ValueError, match="vine-folds10-orders.*vine-folds5"):
    simulation.s2_vine_control(s1, s2)
  far = s1.assign(d=20, vine="vine-folds20-orders")
  both = pd.concat([s1, far], ignore_index=True)
  control = simulation.s2_vine_control(both, s2.assign(vine=ORDERS))
  assert control["d"].tolist() == [5]
  assert control["mean"].tolist() == [0.0]
