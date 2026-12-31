"""S1's result tables hold back a ``d`` whose cells are not all in."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary import cli
from tests.experiments._paper_vine_runs import (
  ONEDIR,
  REFIT,
  TABPFN,
  TRAINING,
  iid_arms,
  write_rebuild_checks,
)
from tests.experiments._study_cells import write_cell

#: The tables that list every ``d`` read, held or not.
PROCESS_TABLES: frozenset[str] = frozenset(
  {
    "adoption_refused",
    "added_arms",
    "cell_commits",
    "cells",
    "check_costs",
    "check_flags",
    "constant_overlays",
    "dropped_arms",
    "held_d",
    "hidden_arms",
    "mass_reporting",
    "paper_vine",
    "pending_arms",
    "progress",
  }
)
DIMS: tuple[int, ...] = (3, 5)
REPS = 3


def _runs(
  root: Path,
  *,
  skip: tuple[int, int] | None = None,
  pending: tuple[int, int] | None = None,
) -> Path:
  """S1's cells at ``d`` = 3 and 5, replicates 0-2; ``skip`` one (d, rep).

  ``pending`` names a (d, rep) whose cell holds one more constant copula
  still pending.
  """
  rng = np.random.default_rng(7)
  for d in DIMS:
    for rep in range(REPS):
      arms = iid_arms(rng, TABPFN, 0.01 * rep + 0.005 * d)
      if (d, rep) == skip:
        continue
      key = write_cell(root, arms, d=d, rep=rep)
      write_rebuild_checks(root, key)
      if (d, rep) == pending:
        path = root / "cells" / key / "arms.parquet"
        rows = pd.read_parquet(path)
        extra = rows.iloc[[0]].assign(
          decomposition="constant",
          copula_backend="clayton",
          status="pending",
          rebuild_check=None,
        )
        pd.concat([rows, extra], ignore_index=True).to_parquet(
          path, index=False
        )
  return root


def _config(path: Path) -> Path:
  path.write_text(
    "[study]\n"
    f'name = "s1"\nsettings = ["iid"]\nd = {list(DIMS)}\nn = [500]\n'
    f'reps = {REPS}\nbackends = ["{TABPFN}"]\n'
    '[[study.dgps]]\nlabel = "vine"\nkind = "vine"\n'
  )
  return path


def _summary(runs: Path, out: Path, *extra: str, config: bool = True) -> Path:
  argv = ["s1", "--in", str(runs), "--adopt", TRAINING, "--arm", "constant"]
  argv += ["--arm", ONEDIR, "--arm", REFIT]
  if config:
    argv += ["--config", str(_config(out.parent / f"{out.name}.toml"))]
  assert cli.main([*argv, *extra, "--out", str(out)]) == 0
  return out


def _results(out: Path, runs: Path) -> dict[str, str]:
  """Each result table's text, the runs' folder named alike in all."""
  return {
    p.stem: p.read_text().replace(str(runs), "<runs>")
    for p in sorted(out.glob("*.csv"))
    if p.stem not in PROCESS_TABLES
  }


def _dims(out: Path, name: str) -> set[int]:
  return set(pd.read_csv(out / f"{name}.csv")["d"].astype(int))


def _manifest(out: Path) -> dict[str, object]:
  manifest = json.loads((out / "manifest.json").read_text())
  return cast("dict[str, object]", manifest["held_d"])


def test_an_incomplete_d_is_left_out_of_every_result_table(
  tmp_path: Path,
) -> None:
  """A d some of whose design's cells are missing must not reach a result
  table, the pooled ones included, or a partial d would be cited as if
  finished; the progress and process tables must still list it, so the
  summary says how far it is from done. Every result table must equal the
  summary of the complete d's cells alone, to the bit."""
  runs = _runs(tmp_path / "runs", skip=(5, 2))
  out = _summary(runs, tmp_path / "held")
  results = _results(out, runs)
  assert {"figure_s1a", "table_s1b_stored_vine", "check_table"} <= set(results)
  for name in results:
    frame = pd.read_csv(out / f"{name}.csv")
    if "d" in frame.columns:
      assert 5 not in set(frame["d"]), name
  assert _dims(out, "figure_s1a") == {3}
  assert _dims(out, "progress") == {3, 5}
  assert _dims(out, "cells") == {3, 5}
  held = pd.read_csv(out / "held_d.csv").set_index("d")
  assert held.loc[5, ["expected", "done"]].tolist() == [3, 2]
  assert held.loc[5, "held"]
  assert not held.loc[3, "held"]
  assert _manifest(out)["held"] == [5]

  alone = tmp_path / "alone"
  shutil.copytree(runs, alone)
  for cell in (alone / "cells").glob("*__d5__*"):
    shutil.rmtree(cell)
  assert results == _results(_summary(alone, tmp_path / "only3"), alone)


def test_a_complete_design_changes_no_result_table(tmp_path: Path) -> None:
  """With every cell of the design in, the hold must change nothing: every
  result table the same as the summary written without ``--config`` and
  with every d asked for, which counts no cell and holds no d."""
  runs = _runs(tmp_path / "runs")
  out = _summary(runs, tmp_path / "out")
  plain = _summary(
    runs, tmp_path / "plain", "--include-incomplete-d", config=False
  )
  assert _results(out, runs) == _results(plain, runs)
  assert _dims(out, "figure_s1a") == set(DIMS)
  assert not pd.read_csv(out / "held_d.csv")["held"].any()
  assert _manifest(out)["held"] == []
  assert _manifest(plain)["checked"] is False
  assert not (plain / "held_d.csv").exists()


def test_a_pending_arm_holds_its_d(tmp_path: Path) -> None:
  """A cell finished with an arm still pending is not yet the cell the
  design asks for: its d must be held, or the arm's tables would read the
  d without it."""
  runs = _runs(tmp_path / "runs", pending=(5, 0))
  out = _summary(runs, tmp_path / "out")
  held = pd.read_csv(out / "held_d.csv").set_index("d")
  assert held.loc[5, ["expected", "done", "partial"]].tolist() == [3, 3, 1]
  assert held.loc[5, "held"]
  assert _dims(out, "figure_s1a") == {3}


def test_include_incomplete_d_writes_it_and_says_so(tmp_path: Path) -> None:
  """The opt-out must write the incomplete d into the result tables, and
  the sidecar and the manifest must record that it did, so a reader of the
  folder knows its rows are partial."""
  runs = _runs(tmp_path / "runs", skip=(5, 2))
  out = _summary(runs, tmp_path / "out", "--include-incomplete-d")
  assert _dims(out, "figure_s1a") == set(DIMS)
  held = pd.read_csv(out / "held_d.csv").set_index("d")
  assert not held.loc[5, "complete"]
  assert not held["held"].any()
  manifest = _manifest(out)
  assert manifest["include_incomplete_d"] is True
  assert manifest["held"] == []


@pytest.mark.parametrize(
  ("reps", "held"), [("5=1-2", False), ("5=0-1", True), ("1-2", False)]
)
def test_reps_defines_the_design_a_d_is_complete_against(
  tmp_path: Path, reps: str, held: bool
) -> None:
  """``--reps`` drops whole cells from the design, as S1's d = 20 does
  with its replicates 5-9 under the order mixture: a d must be complete
  when every replicate kept is in, though a replicate left out is
  missing, and must stay held when a kept one is missing."""
  runs = _runs(tmp_path / "runs", skip=(5, 0))
  out = _summary(runs, tmp_path / "out", "--reps", reps)
  table = pd.read_csv(out / "held_d.csv").set_index("d")
  assert table.loc[5, "expected"] == 2
  assert bool(table.loc[5, "held"]) is held
  assert (5 in _dims(out, "figure_s1a")) is not held
  assert _dims(out, "progress") == set(DIMS)


def test_include_incomplete_d_is_refused_for_another_study(
  tmp_path: Path,
) -> None:
  """Only S1 holds a d back; the flag on another study would claim an
  opt-out from a hold that never applied there."""
  runs = _runs(tmp_path / "runs")
  argv = ["s2", "--in", str(runs), "--out", str(tmp_path / "out")]
  with pytest.raises(SystemExit):
    cli.main([*argv, "--include-incomplete-d"])


def test_s1_without_its_design_is_refused(tmp_path: Path) -> None:
  """Without ``--config`` no cell can be counted, so a production run that
  forgot it would write a partial d as if finished; it must refuse unless
  the opt-out says every d is to be written unchecked."""
  runs = _runs(tmp_path / "runs", skip=(5, 2))
  with pytest.raises(SystemExit):
    _summary(runs, tmp_path / "refused", config=False)
  assert not (tmp_path / "refused").exists()
  out = _summary(runs, tmp_path / "out", "--include-incomplete-d", config=False)
  assert _dims(out, "figure_s1a") == set(DIMS)
  assert _manifest(out)["checked"] is False


def test_mass_reporting_lists_a_held_d(tmp_path: Path) -> None:
  """``mass_reporting`` counts replicates and holds no score: it must list
  a held d as the summary that writes every d does, row for row, or the
  bookkeeping would hide how far the held d's masses are."""
  runs = _runs(tmp_path / "runs", skip=(5, 2))
  held = _summary(runs, tmp_path / "held")
  every = _summary(runs, tmp_path / "every", "--include-incomplete-d")
  assert _dims(held, "mass_reporting") == set(DIMS)
  assert 5 not in _dims(held, "mass")
  text = (held / "mass_reporting.csv").read_text()
  assert text == (every / "mass_reporting.csv").read_text()
