"""``scripts/paper/a1_additions/station_nll.py``: A1's station log scores.

The script is not a package module, so it is loaded with :mod:`runpy`.
"""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

if TYPE_CHECKING:
  from collections.abc import Callable

SCRIPT = (
  Path(__file__).resolve().parents[2]
  / "scripts/paper/a1_additions/station_nll.py"
)
NAME = "a1_added_after_l365_station_nll.csv"
CELL_ARMS = ("recal", "independence", "chain-mixture", "vine-mixture-averaged")
CONSTANT_ARMS = ("constant-vine", "constant-gaussian", "constant-tll-vine")


def _main() -> Callable[[list[str]], int]:
  main = runpy.run_path(str(SCRIPT))["main"]
  return cast("Callable[[list[str]], int]", main)


def _logs(
  arms: tuple[str, ...], seed: int, *, onedir: bool = False
) -> pd.DataFrame:
  """Per-issue log scores: two stations, both L, three issues per station.

  With ``onedir``, the one-direction vine (``vine-mixture``) is added at
  L = 730 alone, as the final job's pass covers that L only.
  """
  rng = np.random.default_rng(seed)
  extra = ("vine-mixture",) if onedir else ()
  rows = [
    (station, length, f"2024-01-0{i + 1}", arm, rng.normal(5.0, 1.0))
    for station in (1, 2)
    for length in (365, 730)
    for arm in (*arms, *(extra if length == 730 else ()))
    for i in range(3)
  ]
  return pd.DataFrame(
    rows, columns=["station", "context_length", "issue", "arm", "joint_nll"]
  )


def _final(tmp_path: Path) -> Path:
  """A final job's folder whose A1 tables agree with its per-issue scores."""
  final = tmp_path / "final"
  for folder in ("collect", "constant", "a1"):
    (final / folder).mkdir(parents=True)
  logs = _logs(CELL_ARMS, 0, onedir=True)
  constant = _logs(CONSTANT_ARMS, 1)
  logs.to_csv(final / "collect/log_scores.csv", index=False)
  constant.to_csv(final / "constant/constant_log_scores.csv", index=False)
  wide = logs.pivot_table(
    index=["station", "context_length", "issue"],
    columns="arm",
    values="joint_nll",
  )
  parts = []
  for minuend, subtrahend in (
    ("chain-mixture", "recal"),
    ("vine-mixture-averaged", "recal"),
    ("vine-mixture", "recal"),
    ("recal", "independence"),
  ):
    diff = (wide[minuend] - wide[subtrahend]).dropna()
    means = diff.groupby(level=["station", "context_length"]).mean()
    parts.append(
      means.rename("diff")
      .reset_index()
      .assign(minuend=minuend, subtrahend=subtrahend, source="stage")
    )
  pd.concat(parts)[
    ["station", "context_length", "minuend", "subtrahend", "diff", "source"]
  ].to_csv(final / "a1/a1_station_recal.csv", index=False)
  station = (
    constant.groupby(["station", "context_length", "arm"])["joint_nll"]
    .mean()
    .rename("value")
    .reset_index()
    .assign(added_after_l365=True, score="joint_nll", source="stage")
  )
  station[
    [
      "added_after_l365",
      "station",
      "context_length",
      "arm",
      "score",
      "value",
      "source",
    ]
  ].to_csv(
    final / "a1/a1_added_after_l365_constant_station_scores.csv", index=False
  )
  return final


def test_every_arm_gets_its_station_mean_in_the_constant_layout(
  tmp_path: Path,
) -> None:
  """Each arm's station mean must reach the table, in the constant layout.

  The station figure reads this table beside the constant copulas' station
  scores; a different layout, a dropped arm, or a mean over the wrong
  grouping would put the figure's points on other numbers than the ones
  the summary's tables are paired from.
  """
  final = _final(tmp_path)
  out = tmp_path / "out"
  assert _main()(["--final", str(final), "--out", str(out)]) == 0
  table = pd.read_csv(out / NAME)
  constant = pd.read_csv(
    final / "a1/a1_added_after_l365_constant_station_scores.csv"
  )
  assert list(table.columns) == list(constant.columns)
  assert set(table["score"]) == {"joint_nll"}
  arms = table.groupby("context_length")["arm"].unique()
  assert set(arms[730]) == {*CELL_ARMS, "vine-mixture", *CONSTANT_ARMS[:2]}
  assert set(arms[365]) == {*CELL_ARMS, *CONSTANT_ARMS[:2]}
  logs = pd.read_csv(final / "collect/log_scores.csv")
  expected = logs[
    (logs["station"] == 2)
    & (logs["context_length"] == 730)
    & (logs["arm"] == "vine-mixture")
  ]["joint_nll"].mean()
  got = table[
    (table["station"] == 2)
    & (table["context_length"] == 730)
    & (table["arm"] == "vine-mixture")
  ]["value"]
  assert got.item() == pytest.approx(expected, rel=1e-14)


def test_a_station_mean_off_the_summary_stops_the_script(
  tmp_path: Path,
) -> None:
  """A table that disagrees with the summary's differences is not written.

  The check is what ties the new table to the A1 summary the paper cites;
  if a wrong arm or a stale per-issue table slipped through, the figure
  would quietly contradict ``figure_a1b`` and the recal differences.
  """
  final = _final(tmp_path)
  path = final / "a1/a1_station_recal.csv"
  recal = pd.read_csv(path)
  recal.loc[0, "diff"] += 1e-9
  recal.to_csv(path, index=False)
  out = tmp_path / "out"
  with pytest.raises(SystemExit, match="a1_station_recal.csv must be"):
    _main()(["--final", str(final), "--out", str(out)])
  assert not (out / NAME).exists()


def test_a_constant_station_missing_from_the_table_stops_the_script(
  tmp_path: Path,
) -> None:
  """Every constant copula entry of the summary must be reproduced.

  A check over only the entries both tables share would pass on a table
  that lost a station, and the figure would silently drop it.
  """
  final = _final(tmp_path)
  path = final / "constant/constant_log_scores.csv"
  constant = pd.read_csv(path)
  constant[constant["station"] != 2].to_csv(path, index=False)
  with pytest.raises(SystemExit, match="must cover every entry"):
    _main()(["--final", str(final), "--out", str(tmp_path / "out")])


def test_an_existing_table_is_never_replaced(tmp_path: Path) -> None:
  """A second run must not overwrite a table already written.

  The committed table is copied from the scratch folder; replacing it in
  place would break the md5 recorded beside it.
  """
  final = _final(tmp_path)
  out = tmp_path / "out"
  out.mkdir()
  (out / NAME).write_text("kept\n")
  with pytest.raises(SystemExit, match="must not hold"):
    _main()(["--final", str(final), "--out", str(out)])
  assert (out / NAME).read_text() == "kept\n"
