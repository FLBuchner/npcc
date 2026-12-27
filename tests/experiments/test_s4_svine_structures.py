"""``scripts/paper/s4_svine_structures.py``: S4's svine against S1's vine.

The script is not a package module, so it is loaded with :mod:`runpy`.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.summary.collect import (
  STUDY_TABLES,
  Adopted,
  Collected,
  collect,
)
from npcc.experiments.summary.simulation import s4_tables
from tests.experiments._study_cells import write_cell

if TYPE_CHECKING:
  from collections.abc import Callable

SCRIPT = (
  Path(__file__).resolve().parents[2] / "scripts/paper/s4_svine_structures.py"
)
TABPFN = "tabpfn-quantiles"
K, M = 5, 8
#: Members of each vine, by the first entry of their stored matrix.
SAME = [1, 2, 3, 4, 5]


def _script() -> dict[str, object]:
  return cast("dict[str, object]", runpy.run_path(str(SCRIPT)))


def _main() -> Callable[[list[str]], int]:
  return cast("Callable[[list[str]], int]", _script()["main"])


def _const(value: float) -> np.ndarray:
  return np.full((K, M), value)


def _members(out: Path, key: str, arm: str, firsts: list[int]) -> None:
  """Store one structure per member of ``arm``, and the chain's orders."""
  rows = [
    {
      "cell": key,
      "decomposition": arm,
      "copula_backend": TABPFN,
      "member": j,
      "order": None,
      "structure": json.dumps([[first, 2, 1], [2, 1, 0], [3, 0, 0]]),
    }
    for j, first in enumerate(firsts)
  ]
  rows.append(
    {
      "cell": key,
      "decomposition": "chain",
      "copula_backend": TABPFN,
      "member": 0,
      "order": "[0, 1, 2]",
      "structure": None,
    }
  )
  pd.DataFrame(rows).to_parquet(out / "cells" / key / "members.parquet")


def _s1(out: Path, firsts: list[int], dgp: str = "vine", rep: int = 0) -> str:
  """An S1 cell: chain, independence and the 10-fold vine, 0.2 less svine."""
  key = write_cell(
    out,
    {
      ("chain", TABPFN): (_const(0.3), _const(0.1)),
      ("vine-folds10", TABPFN): (_const(0.2), _const(0.05)),
      ("independence", "none"): (_const(0.6)[:1], _const(0.4)[:1]),
    },
    dgp=dgp,
    rep=rep,
  )
  _members(out, key, "vine-folds10", firsts)
  return key


def _s4(out: Path, firsts: list[int], dgp: str = "vine", rep: int = 0) -> str:
  """A simplified-vine cell of S4, at the 10-fold training."""
  key = write_cell(
    out,
    {("svine-folds10", TABPFN): (_const(0.25), _const(0.08))},
    dgp=dgp,
    rep=rep,
  )
  _members(out, key, "svine-folds10", firsts)
  return key


def _run(tmp_path: Path, *extra: str) -> tuple[int, Path]:
  out = tmp_path / "out"
  argv = ["--s4", str(tmp_path / "s4"), "--s1", str(tmp_path / "s1")]
  status = _main()([*argv, *extra, "--out", str(out)])
  return status, out


def _design(tmp_path: Path) -> str:
  """Both processes at reps 0 and 1; one drawn member differs at vine, 1."""
  differing = ""
  for dgp in ("vine", "nsvine"):
    for rep in (0, 1):
      _s1(tmp_path / "s1", SAME, dgp=dgp, rep=rep)
      other = [1, 2, 3, 9, 5] if (dgp, rep) == ("vine", 1) else SAME
      key = _s4(tmp_path / "s4", other, dgp=dgp, rep=rep)
      if other != SAME:
        differing = key
  return differing


def test_a_member_drawn_otherwise_is_counted_as_disagreeing(
  tmp_path: Path,
) -> None:
  """A structure S1 and S4 drew differently must be reported, not assumed.

  Both runs draw their random members on margins fitted in their own
  process, so a member can differ although the seeds agree. The paper says
  the simplified vine stands on S1's structures; a comparison that matched
  cells but not members, or skipped the drawn members, would let a
  different structure pass.
  """
  _s1(tmp_path / "s1", SAME, rep=7)
  _s4(tmp_path / "s4", [1, 2, 9, 4, 5], rep=7)
  _, out = _run(tmp_path)
  table = pd.read_csv(out / "structures.csv")
  assert table["agree"].tolist() == [True, True, False, True, True]
  assert set(table["agreeing"]) == {4}
  assert set(table["members"]) == {5}
  assert set(table["dgp"]) == {"vine"}
  assert set(table["rep"]) == {7}


def test_a_member_stored_by_one_run_alone_does_not_agree(
  tmp_path: Path,
) -> None:
  """A member only one run stored must not drop out of the count.

  Comparing only the members both tables hold would report every compared
  member as agreeing when S4 stored fewer structures than S1, and the
  count would hide the missing one.
  """
  _s1(tmp_path / "s1", SAME)
  _s4(tmp_path / "s4", SAME[:4])
  _, out = _run(tmp_path)
  table = pd.read_csv(out / "structures.csv")
  assert table["agree"].tolist() == [True, True, True, True, False]


def test_s1_is_read_from_the_superseding_copy(tmp_path: Path) -> None:
  """S1's copy compared must be the one the summary reads.

  A key finished in a folder and in its rerun is read from the rerun
  (``--supersede OLD=NEW``), as ``npcc-summary`` reads it; comparing the
  superseded copy would check structures Table S4-c never pairs with.
  """
  _s1(tmp_path / "s1", [9, 9, 9, 9, 9])
  _s1(tmp_path / "rerun", SAME)
  _s4(tmp_path / "s4", SAME)
  rerun = ["--s1", str(tmp_path / "rerun")]
  supersede = ["--supersede", f"{tmp_path / 's1'}={tmp_path / 'rerun'}"]
  _, out = _run(tmp_path, *rerun, *supersede)
  table = pd.read_csv(out / "structures.csv")
  assert table["agree"].all()
  assert set(table["s1_source"]) == {str(tmp_path / "rerun")}


def test_a_cell_s1_does_not_hold_is_refused(tmp_path: Path) -> None:
  """An S4 cell without S1's copy must stop the script.

  Leaving it out would print a full agreement over fewer pairs than Table
  S4-c holds.
  """
  _s1(tmp_path / "s1", SAME, rep=6)
  _s4(tmp_path / "s4", SAME, rep=7)
  with pytest.raises(SystemExit, match="must hold vine-folds10"):
    _run(tmp_path)
  assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
  "name", ["structures.csv", "table_s4c_same_structures.csv"]
)
def test_an_existing_table_is_not_replaced(tmp_path: Path, name: str) -> None:
  """A committed table must not be overwritten by a rerun."""
  out = tmp_path / "out"
  out.mkdir()
  (out / name).write_text("kept\n")
  with pytest.raises(SystemExit, match=f"must not hold a {name}"):
    _main()(["--s4", "x", "--s1", "y", "--out", str(out)])
  assert (out / name).read_text() == "kept\n"


def test_the_filter_drops_exactly_the_cells_whose_structures_differ(
  tmp_path: Path,
) -> None:
  """Table S4-c on the same structures must leave out those cells alone.

  Dropping a replicate rather than a cell would also drop the other
  process's cell of that replicate, whose structures agree; keeping a
  differing cell would put a pair on two structures back into the table;
  and dropping S1's copies instead of the simplified run's would leave the
  summary's own pairing to decide what is compared.
  """
  differing = _design(tmp_path)
  ns = _script()
  compare = cast("Callable[..., pd.DataFrame]", ns["compare"])
  agreeing_cells = cast(
    "Callable[[pd.DataFrame], set[str]]", ns["agreeing_cells"]
  )
  keep_cells = cast("Callable[..., Collected]", ns["keep_cells"])
  table = compare(tmp_path / "s4", [tmp_path / "s1"], [])
  keys = agreeing_cells(table)
  every = set(table["cell"])
  assert len(every) == 4
  assert keys == every - {differing}
  collected = collect(
    [tmp_path / "s1", tmp_path / "s4"], labels=["s1", "svine"]
  )
  kept = keep_cells(collected, "svine", keys)
  sources = kept.sources
  assert set(sources.loc[sources["part"] == "svine", "cell"]) == keys
  assert set(sources.loc[sources["part"] == "s1", "cell"]) == every
  scores = kept.tables["scores"]
  assert differing not in set(scores.loc[scores["part"] == "svine", "cell"])
  _, out = _run(tmp_path)
  s4c = pd.read_csv(out / "table_s4c_same_structures.csv")
  units = s4c[s4c["metric"] == "kl"].set_index("dgp")["units"]
  assert units.to_dict() == {"nsvine": 2, "vine": 1}


def test_the_table_has_table_s4c_s_columns(tmp_path: Path) -> None:
  """The filtered table must read as Table S4-c does.

  Experiments reads it beside ``table_s4c.csv``; a table built by other
  code, or by the summary under other adoptions, would differ in its
  columns or leave the 10-fold vines unread.
  """
  _design(tmp_path)
  _, out = _run(tmp_path)
  written = pd.read_csv(out / "table_s4c_same_structures.csv")
  collected = collect(
    [tmp_path / "s1", tmp_path / "s4"],
    STUDY_TABLES,
    labels=["s1", "svine"],
    adopt=[
      Adopted("vine-folds10", part="s1"),
      Adopted("svine-folds10", part="svine"),
    ],
  )
  full = s4_tables(collected)["table_s4c"]
  assert not written.empty
  assert list(written.columns) == list(full.columns)
