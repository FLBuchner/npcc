"""``scripts/paper/tau_reliability.py``, on cells whose dependence is known.

The script is no package module, so it is loaded with :mod:`runpy`, as
``tables.py`` is in ``test_paper_tables.py``.
"""

from __future__ import annotations

import runpy
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau, norm

from npcc.experiments.application.scores import date_block_counts

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper"
VARIABLES = ("obs:a", "obs:b", "obs:c")
ARMS = ("chain", "vine-orders", "constant-vine", "constant-gaussian")
DAYS = pd.date_range("2021-01-01", periods=52, freq="7D")
#: Draws on every day, as the corrected application stores them.
DAILY = pd.date_range("2021-01-01", periods=120, freq="D")


@pytest.fixture(scope="module")
def script() -> dict[str, Any]:
  return runpy.run_path(str(SCRIPT / "tau_reliability.py"))


def _pair(rho: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """A pair of uniforms for each entry of ``rho``, their normal correlation."""
  e = rng.standard_normal((2, *rho.shape))
  return norm.cdf(np.stack([e[0], rho * e[0] + np.sqrt(1 - rho**2) * e[1]]))


def _cells(
  root: Path,
  *,
  follow: bool,
  stations: int = 30,
  days: pd.DatetimeIndex = DAYS,
  early: int = 3,
) -> Path:
  """Cells whose first pair has a tau that changes from day to day.

  The predicted correlation of the first two variables is one of two values,
  drawn anew every day; that of the observations is the same (``follow``) or
  their mean on every day. The third variable is independent of both. The
  stored test days are the scored ``days``, after ``early`` days without
  draws.
  """
  rng = np.random.default_rng(5)
  n = len(days)
  for s in range(stations):
    cell = root / f"s{s:03d}_L730"
    cell.mkdir(parents=True)
    rho = rng.choice([-0.8, -0.2], size=n)
    truth = rho if follow else np.full(n, -0.5)
    arrays: dict[str, np.ndarray] = {}
    for arm in ARMS:
      level = rho if arm in ("chain", "vine-orders") else np.full(n, -0.5)
      x = _pair(np.repeat(level[:, None], 100, axis=1), rng)
      third = rng.uniform(size=x.shape[1:])
      arrays[arm] = np.stack([x[0], x[1], third], axis=-1).astype("float32")
    # Uniform margins: the draws are already on the scale of the PITs.
    arrays["independence"] = np.random.default_rng(s).uniform(size=(n, 100, 3))
    v = np.concatenate([_pair(truth, rng), rng.uniform(size=(1, n))]).T
    before = pd.date_range(days[0] - pd.Timedelta(days=31), periods=early)
    np.savez(
      cell / "draws.npz",
      allow_pickle=False,
      v_test=np.concatenate([rng.uniform(size=(early, 3)), v]),
      test_issue=before.append(days).to_numpy(),
      pit_variables=np.array(VARIABLES),
      **arrays,
    )
    scores = pd.DataFrame({"issue": days.strftime("%Y-%m-%d")})
    pd.concat([scores, scores]).sort_values("issue").to_csv(
      cell / "draw_scores.csv", index=False
    )
    (cell / "DONE").touch()
  return root


def _run(
  script: dict[str, Any],
  cells: Path,
  out: Path,
  options: tuple[str, ...] = (),
  n_boot: int | None = 500,
) -> dict[str, pd.DataFrame]:
  """The script's tables, by default with fewer replicates than the paper's."""
  where = ["--cells", str(cells), "--out", str(out)]
  if n_boot is not None:
    where += ["--n-boot", str(n_boot)]
  assert script["main"]([*where, "--context-length", "730", *options]) == 0
  names = ("fifths", "change", "spread", "checks")
  return {n: pd.read_csv(out / f"{n}.csv") for n in names}


def _check(
  table: pd.DataFrame,
  check: str,
  arm: str = "chain",
  pair: str = "obs:a-obs:b",
) -> pd.Series:
  return _row(table[table["check"] == check], arm, pair)


def _row(table: pd.DataFrame, arm: str, pair: str) -> pd.Series:
  rows = table[(table["estimator"] == arm) & (table["pair"] == pair)]
  assert len(rows) == 1
  row = rows.iloc[0]
  assert isinstance(row, pd.Series)
  return row


def test_tau_is_kendalls(script: dict[str, Any]) -> None:
  x = np.random.default_rng(1).normal(size=(4, 2, 30))
  expected = [kendalltau(a, b).statistic for a, b in x]
  np.testing.assert_allclose(script["tau"](x[:, 0], x[:, 1]), expected)


def test_groups_have_equal_sizes(script: dict[str, Any]) -> None:
  values = np.random.default_rng(1).normal(size=52)
  group = script["groups_by_rank"](values)
  assert np.bincount(group).tolist() == [11, 10, 11, 10, 10]
  assert values[group == 0].max() < values[group == 1].min()


def test_observations_that_follow(
  script: dict[str, Any], tmp_path: Path
) -> None:
  got = _run(script, _cells(tmp_path / "cells", follow=True), tmp_path / "o")
  first = "obs:a-obs:b"
  change = _row(got["change"], "chain", first)
  # Two correlations at equal odds: the last and the first fifth hold one each.
  expected = 2 / np.pi * (np.arcsin(-0.2) - np.arcsin(-0.8))
  assert change["predicted"] == pytest.approx(expected, abs=0.03)
  assert change["observed"] == pytest.approx(expected, abs=0.08)
  assert 0 < change["low"] < change["observed"] < change["high"]
  assert change["stations"] == 30
  assert change["days"] == 30 * 52
  spread = _row(got["spread"], "chain", first)
  sd = np.std(2 / np.pi * np.arcsin([-0.8, -0.2]))
  assert spread["sd_within"] == pytest.approx(sd, abs=0.02)
  assert spread["share_month"] == pytest.approx(0, abs=0.05)
  constant = _row(got["spread"], "constant-vine", first)
  assert constant["tau"] == pytest.approx(-1 / 3, abs=0.02)
  assert np.isnan(constant["sd_within"])
  other = _row(got["change"], "chain", "obs:a-obs:c")
  assert other["predicted"] == pytest.approx(0, abs=0.02)
  assert other["low"] < 0 < other["high"]
  assert set(got["fifths"]["estimator"]) == {"chain", "vine-orders"}
  assert len(got["fifths"]) == 2 * 3 * 5
  # The dependence changes from day to day, so it does within a month, too.
  within = _check(got["checks"], "within months")
  assert within["predicted"] == pytest.approx(expected, abs=0.05)
  assert within["observed"] == pytest.approx(within["predicted"], abs=0.08)
  assert within["low"] > 0
  own = _check(got["checks"], "own copula")
  # Slightly less, since the scale of the PITs is read off 100 other draws.
  assert own["observed"] == pytest.approx(change["predicted"], abs=0.04)
  none = _check(got["checks"], "constant copula")
  assert abs(none["observed"]) < 4 * none["se"] < 0.04
  # Without the observations, nothing can be said about the own margins.
  assert len(got["checks"]) == 2 * 3 * 3


def test_observations_that_do_not_follow(
  script: dict[str, Any], tmp_path: Path
) -> None:
  got = _run(script, _cells(tmp_path / "cells", follow=False), tmp_path / "o")
  change = _row(got["change"], "chain", "obs:a-obs:b")
  assert change["predicted"] > 0.4
  assert change["low"] < 0 < change["high"]


def test_days_must_match_the_draws(
  script: dict[str, Any], tmp_path: Path
) -> None:
  cells = _cells(tmp_path / "cells", follow=True, stations=1)
  scores = next(cells.iterdir()) / "draw_scores.csv"
  pd.read_csv(scores).iloc[2:].to_csv(scores, index=False)
  with pytest.raises(ValueError, match="draws of its 51 scored days"):
    _run(script, cells, tmp_path / "o")


def test_season_alone_is_taken_out(script: dict[str, Any]) -> None:
  issue = DAYS.to_numpy()
  month = pd.Series(DAYS).dt.month.to_numpy()
  assert np.ptp(script["less_month"](month / 12.0, issue)) < 1e-12
  values = np.random.default_rng(1).normal(size=len(DAYS))
  got = script["less_month"](values, issue)
  np.testing.assert_allclose(
    got, values - pd.Series(values).groupby(month).transform("mean")
  )


def test_share_below_and_ranks(script: dict[str, Any]) -> None:
  draws = np.array([[[1.0], [2.0], [3.0], [4.0]]])
  at = np.array([[[0.0], [2.0], [3.5], [9.0]]])
  got = script["share_below"](draws, at)[0, :, 0]
  assert got.tolist() == [0.0, 0.375, 0.75, 1.0]
  ranked = np.array([[[0.3], [0.1], [0.9], [0.2]]])
  got = script["with_ranks_of"](draws, ranked)[0, :, 0]
  assert got.tolist() == [3.0, 1.0, 4.0, 2.0]


def test_own_margins(
  script: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  cells = _cells(tmp_path / "cells", follow=True)

  def series(cfg: object, cell: Any) -> SimpleNamespace:
    # The margins are uniform, so the observations equal their PITs.
    with np.load(cells / cell.key / "draws.npz") as stored:
      return SimpleNamespace(issue=stored["test_issue"], y=stored["v_test"])

  monkeypatch.setitem(script["observations"].__globals__, "load_series", series)
  read = [script["read_station"](c, object())[0] for c in cells.iterdir()]
  got = script["checks"](read, "chain", 0).set_index("check")
  _, change = script["reliability"](read, "chain", 0)
  own = got.loc["own margins"]
  assert own["predicted"] == change["predicted"]
  # Equal up to the 100 draws that the PITs are read off.
  assert own["observed"] == pytest.approx(change["observed"], abs=0.04)
  assert own["low"] > 0


def test_own_margins_take_the_bootstrap(
  script: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The interval of the own margins must come from the bootstrap asked for.

  ``checks`` builds the stations of the own margins itself; a call that left
  out the bootstrap would give that row the default interval whatever
  ``--n-boot``, ``--seed`` or ``--block`` said.
  """
  cells = _cells(tmp_path / "cells", follow=True, stations=8)

  def series(cfg: object, cell: Any) -> SimpleNamespace:
    with np.load(cells / cell.key / "draws.npz") as stored:
      return SimpleNamespace(issue=stored["test_issue"], y=stored["v_test"])

  monkeypatch.setitem(script["observations"].__globals__, "load_series", series)
  read = [script["read_station"](c, object())[0] for c in cells.iterdir()]
  boot = script["Bootstrap"](n_boot=120, seed=3, block=2)
  got = script["checks"](read, "chain", 0, boot=boot).set_index("check")
  default = script["checks"](read, "chain", 0).set_index("check")
  own = [replace(s, pits=s.own["chain"]) for s in read]
  _, expected = script["reliability"](own, "chain", 0, boot=boot)
  assert got.loc["own margins", "low"] == expected["low"]
  assert got.loc["own margins", "high"] == expected["high"]
  assert got.loc["own margins", "low"] != default.loc["own margins", "low"]


def test_block_rule_matches_the_library(script: dict[str, Any]) -> None:
  """The script's own block length must draw the library's dates.

  Without a ``--block``, the counts come from ``date_block_counts``; with one,
  from the script's copy of it. A copy that drifted from the library would
  give other intervals for the very block length the rule picks.
  """
  bootstrap = script["Bootstrap"]
  for n_dates in (52, 120, 365):
    rule = round(n_dates ** (1 / 3))
    library = date_block_counts(
      n_dates, n_boot=50, rng=np.random.default_rng(9)
    )
    for block in (None, rule):
      got = bootstrap(n_boot=50, block=block).counts(
        n_dates, np.random.default_rng(9)
      )
      np.testing.assert_array_equal(got, library)
  with pytest.raises(ValueError, match="block and n_boot must be positive"):
    bootstrap(block=0).counts(52, np.random.default_rng(9))


def test_defaults_are_the_papers_bootstrap(
  script: dict[str, Any], tmp_path: Path
) -> None:
  """Without options, the intervals must have the paper's bootstrap.

  The paper's tables have 10,000 replicates, seed 2026 and blocks of
  ``round(n_dates ** (1 / 3))`` dates; a default that moved would change
  every interval of a rerun without anything saying so.
  """
  cells = _cells(tmp_path / "cells", follow=True, stations=8)
  # Up to the 16 digits that a CSV file keeps.
  got = _run(script, cells, tmp_path / "o", n_boot=None)
  stations = [script["read_station"](c)[0] for c in sorted(cells.iterdir())]
  explicit = script["Bootstrap"](n_boot=10_000, seed=2026, block=None)
  for p, pair in enumerate(("obs:a-obs:b", "obs:a-obs:c", "obs:b-obs:c")):
    for arm in ("chain", "vine-orders"):
      table, change = script["reliability"](stations, arm, p, boot=explicit)
      rows = got["fifths"]
      rows = rows[(rows["estimator"] == arm) & (rows["pair"] == pair)]
      for column in ("predicted", "observed", "low", "high"):
        np.testing.assert_allclose(
          rows[column].to_numpy(), table[column].to_numpy(), atol=1e-14
        )
      row = _row(got["change"], arm, pair)
      for column in ("low", "high"):
        assert row[column] == pytest.approx(change[column], abs=1e-14)
      checked = script["checks"](stations, arm, p, boot=explicit)
      within = checked[checked["check"] == "within months"].iloc[0]
      row = _check(got["checks"], "within months", arm, pair)
      for column in ("low", "high"):
        assert row[column] == pytest.approx(within[column], abs=1e-14)


@pytest.mark.parametrize(
  "options",
  [("--n-boot", "200"), ("--seed", "7"), ("--block", "2")],
  ids=["n-boot", "seed", "block"],
)
def test_options_reach_every_interval(
  script: dict[str, Any], tmp_path: Path, options: tuple[str, ...]
) -> None:
  """Each bootstrap option must change every interval, and nothing else.

  An option read but not passed on to one of the comparisons would leave its
  interval at the default, so the tables would mix two bootstraps. The seed
  must reach the simulated checks too, and the other two must not.
  """
  cells = _cells(tmp_path / "cells", follow=True, stations=8)
  default = _run(script, cells, tmp_path / "default")
  got = _run(script, cells, tmp_path / "other", options)
  for name in ("fifths", "change", "checks"):
    before, after = default[name], got[name]
    bootstrapped = before["low"].notna()
    for column in ("predicted", "observed"):
      np.testing.assert_array_equal(
        after[column][bootstrapped], before[column][bootstrapped]
      )
    for column in ("low", "high"):
      assert (after[column] != before[column])[bootstrapped].all()
  pd.testing.assert_frame_equal(got["spread"], default["spread"])
  simulated = got["checks"]["se"].notna()
  before, after = default["checks"][simulated], got["checks"][simulated]
  if options[0] == "--seed":
    for column in ("observed", "se"):
      assert (after[column] != before[column]).all()
  else:
    pd.testing.assert_frame_equal(after, before)
  assert set(got["checks"]["check"][~simulated]) == {"within months"}


def test_draws_on_every_test_day(
  script: dict[str, Any], tmp_path: Path
) -> None:
  """Cells with draws on every test day must be read one day to one row.

  The corrected application draws on every test day, so ``draws.npz`` holds
  a row per day of ``test_issue`` and ``draw_scores.csv`` lists every day.
  A reading that relied on the weekly days, or on stored days without draws,
  would pair a day's draws with another day's PITs.
  """
  cells = _cells(
    tmp_path / "cells", follow=True, stations=10, days=DAILY, early=0
  )
  first = min(cells.iterdir())
  station, names = script["read_station"](first)
  assert names == list(VARIABLES)
  np.testing.assert_array_equal(station.issue, DAILY.to_numpy())
  with np.load(first / "draws.npz") as stored:
    assert len(stored["chain"]) == len(stored["test_issue"]) == len(DAILY)
    np.testing.assert_array_equal(station.pits, stored["v_test"])
  got = _run(script, cells, tmp_path / "o")
  change = _row(got["change"], "chain", "obs:a-obs:b")
  assert change["days"] == 10 * len(DAILY)
  expected = 2 / np.pi * (np.arcsin(-0.2) - np.arcsin(-0.8))
  assert change["predicted"] == pytest.approx(expected, abs=0.03)
  assert change["observed"] == pytest.approx(expected, abs=0.08)
  assert 0 < change["low"] < change["observed"] < change["high"]
  within = _check(got["checks"], "within months")
  assert within["low"] > 0
  spread = _row(got["spread"], "chain", "obs:a-obs:b")
  sd = np.std(2 / np.pi * np.arcsin([-0.8, -0.2]))
  assert spread["sd_within"] == pytest.approx(sd, abs=0.02)


def _subset(
  cell: Path, to: Path, keep: Callable[[pd.DatetimeIndex], Any]
) -> None:
  """Write ``cell`` to ``to`` with only the scored days that ``keep`` keeps."""
  with np.load(cell / "draws.npz") as stored:
    arrays = dict(stored)
  scores = pd.read_csv(cell / "draw_scores.csv")
  days = pd.DatetimeIndex(pd.to_datetime(scores["issue"]).drop_duplicates())
  kept = days[np.asarray(keep(days), dtype=bool)]
  for arm in (*ARMS, "independence"):
    arrays[arm] = arrays[arm][days.isin(kept)]
  stored_days = pd.DatetimeIndex(arrays["test_issue"])
  rows = stored_days.isin(kept) | ~stored_days.isin(days)
  arrays["test_issue"] = arrays["test_issue"][rows]
  arrays["v_test"] = arrays["v_test"][rows]
  to.mkdir(parents=True, exist_ok=True)
  np.savez(to / "draws.npz", allow_pickle=False, **arrays)
  scores[pd.to_datetime(scores["issue"]).isin(kept)].to_csv(
    to / "draw_scores.csv", index=False
  )
  (to / "DONE").touch()


def test_every_seventh_day_of_a_daily_cell(
  script: dict[str, Any], tmp_path: Path
) -> None:
  """A daily cell read with ``--every 7`` must give a weekly cell's tables.

  The 2022 plan reports tau on every seventh day beside every day, and the
  cells are drawn on every day. A stride counted from another day than the
  station's first scored day, or applied after the days were grouped, would
  compare other days than a run drawn on every seventh day scores.
  """
  # Five weeks a fifth, so that every group has days in every replicate.
  days = pd.date_range("2021-01-01", periods=245, freq="D")
  daily = _cells(
    tmp_path / "daily", follow=True, stations=8, days=days, early=0
  )
  # The stations start on different days, so each has a stride of its own.
  for s, cell in enumerate(sorted(daily.iterdir())):
    start = days[0] + pd.Timedelta(days=s % 3)
    _subset(cell, cell, lambda d, start=start: d >= start)
  weekly = tmp_path / "weekly"
  for cell in sorted(daily.iterdir()):
    _subset(cell, weekly / cell.name, lambda d: (d - d.min()).days % 7 == 0)
  got = _run(script, daily, tmp_path / "o", ("--every", "7"))
  expected = _run(script, weekly, tmp_path / "w")
  for name, frame in expected.items():
    pd.testing.assert_frame_equal(got[name], frame)
  every_day = _run(script, daily, tmp_path / "all")
  kept, all_days = got["change"]["days"], every_day["change"]["days"]
  assert (kept < all_days / 6).all()


def test_every_day_by_default(script: dict[str, Any], tmp_path: Path) -> None:
  """Without ``--every`` or ``--between``, every scored day must enter.

  A default that thinned the days, or a stride of one that dropped a day,
  would change every table of a rerun without anything saying so.
  """
  cells = _cells(tmp_path / "cells", follow=True, stations=8)
  got = _run(script, cells, tmp_path / "o")
  for options in (
    ("--every", "1"),
    ("--every", "7"),
    ("--between", "2021-01-01", "2021-12-31"),
  ):
    # The stored days are a week apart and all of 2021, so none is dropped.
    again = _run(script, cells, tmp_path / options[1], options)
    for name, frame in got.items():
      pd.testing.assert_frame_equal(again[name], frame)
  assert (got["change"]["days"] == 8 * len(DAYS)).all()
  first = min(cells.iterdir())
  station = script["read_station"](first)[0]
  explicit = script["read_station"](first, every=None)[0]
  np.testing.assert_array_equal(station.issue, explicit.issue)
  np.testing.assert_array_equal(station.pits, explicit.pits)
  for arm, halves in station.halves.items():
    np.testing.assert_array_equal(halves, explicit.halves[arm])
  with pytest.raises(ValueError, match="every must be a positive number"):
    script["every_nth"](station.issue, 0)


def test_window_of_days(script: dict[str, Any], tmp_path: Path) -> None:
  """``--between`` must give the tables of cells with only those days.

  The plan reports January to September 2021 beside 2022. A window applied
  after the days were grouped, or a stride counted from a day outside it,
  would compare other days than cells that scored only the window.
  """
  days = pd.date_range("2021-01-01", periods=245, freq="D")
  daily = _cells(
    tmp_path / "daily", follow=True, stations=8, days=days, early=0
  )
  # The stations start on different days, some before the window and some in
  # it, so a stride from the first scored day would differ from one from the
  # first day kept.
  for s, cell in enumerate(sorted(daily.iterdir())):
    start = days[0] + pd.Timedelta(days=17 + s % 5)
    _subset(cell, cell, lambda d, start=start: d >= start)
  first, last = pd.Timestamp("2021-01-21"), pd.Timestamp("2021-08-20")
  window = ("--between", "2021-01-21", "2021-08-20")
  inside, weekly = tmp_path / "inside", tmp_path / "weekly"
  for cell in sorted(daily.iterdir()):
    _subset(cell, inside / cell.name, lambda d: (d >= first) & (d <= last))
    _subset(
      inside / cell.name,
      weekly / cell.name,
      lambda d: (d - d.min()).days % 7 == 0,
    )
  for options, built in ((window, inside), ((*window, "--every", "7"), weekly)):
    got = _run(script, daily, tmp_path / f"o{len(options)}", options)
    expected = _run(script, built, tmp_path / f"e{len(options)}")
    for name, frame in expected.items():
      pd.testing.assert_frame_equal(got[name], frame)
  with pytest.raises(ValueError, match="must have scored days from"):
    _run(
      script, daily, tmp_path / "x", ("--between", "2021-11-01", "2021-11-30")
    )


@pytest.mark.parametrize("value", [None, "yes"], ids=["unset", "wrong"])
def test_days_of_2022_are_refused(
  script: dict[str, Any],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  value: str | None,
) -> None:
  """A day of 2022 must be refused until the reading plan is committed.

  The year 2022 is held out; a script that read a cell, or the observations,
  of a day from 2022-01-01 on before the plan opened it would unseal it.
  """
  monkeypatch.delenv(script["GO_VARIABLE"], raising=False)
  if value is not None:
    monkeypatch.setenv(script["GO_VARIABLE"], value)
  late = pd.date_range("2021-07-02", periods=52, freq="7D")
  cells = _cells(tmp_path / "cells", follow=True, stations=2, days=late)
  with pytest.raises(ValueError, match="NPCC_A1_2022_GO"):
    _run(script, cells, tmp_path / "o")
  assert not (tmp_path / "o").exists()
  with pytest.raises(ValueError, match="NPCC_A1_2022_GO"):
    script["read_station"](min(cells.iterdir()))
  # Stored test days alone are enough to refuse a cell.
  early = _cells(tmp_path / "early", follow=True, stations=1)
  cell = min(early.iterdir())
  with np.load(cell / "draws.npz") as stored:
    arrays = dict(stored)
  arrays["test_issue"] = arrays["test_issue"].copy()
  arrays["test_issue"][-1] = np.datetime64("2022-01-03")
  np.savez(cell / "draws.npz", allow_pickle=False, **arrays)
  with pytest.raises(ValueError, match=r"draws\.npz must hold no day"):
    script["check_cell"](cell)

  def series(cfg: object, cell: object) -> None:
    raise AssertionError("the observations of 2022 were loaded")

  monkeypatch.setitem(script["observations"].__globals__, "load_series", series)
  with pytest.raises(ValueError, match="the observations of s000_L730"):
    script["observations"](object(), "s000_L730", late.to_numpy(), 3)


def test_days_of_2022_open_with_the_plan(
  script: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Once the variable says the plan is committed, 2022 must be read.

  A check that refused the days whatever the variable said would leave the
  reading of 2022 impossible once its plan is committed.
  """
  monkeypatch.setenv(script["GO_VARIABLE"], script["GO_VALUE"])
  late = pd.date_range("2021-07-02", periods=52, freq="7D")
  cells = _cells(tmp_path / "cells", follow=True, stations=8, days=late)
  got = _run(script, cells, tmp_path / "o")
  assert (got["change"]["days"] == 8 * len(late)).all()
