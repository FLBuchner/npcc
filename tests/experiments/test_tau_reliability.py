"""``scripts/paper/tau_reliability.py``, on cells whose dependence is known.

The script is no package module, so it is loaded with :mod:`runpy`, as
``tables.py`` is in ``test_paper_tables.py``.
"""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau, norm

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper"
VARIABLES = ("obs:a", "obs:b", "obs:c")
ARMS = ("chain", "vine-orders", "constant-vine", "constant-gaussian")
DAYS = pd.date_range("2021-01-01", periods=52, freq="7D")


@pytest.fixture(scope="module")
def script() -> dict[str, Any]:
  return runpy.run_path(str(SCRIPT / "tau_reliability.py"))


def _pair(rho: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """A pair of uniforms for each entry of ``rho``, their normal correlation."""
  e = rng.standard_normal((2, *rho.shape))
  return norm.cdf(np.stack([e[0], rho * e[0] + np.sqrt(1 - rho**2) * e[1]]))


def _cells(root: Path, *, follow: bool, stations: int = 30) -> Path:
  """Cells whose first pair has a tau that changes from day to day.

  The predicted correlation of the first two variables is one of two values,
  drawn anew every day; that of the observations is the same (``follow``) or
  their mean on every day. The third variable is independent of both.
  """
  rng = np.random.default_rng(5)
  for s in range(stations):
    cell = root / f"s{s:03d}_L730"
    cell.mkdir(parents=True)
    rho = rng.choice([-0.8, -0.2], size=len(DAYS))
    truth = rho if follow else np.full(len(DAYS), -0.5)
    arrays: dict[str, np.ndarray] = {}
    for arm in ARMS:
      level = rho if arm in ("chain", "vine-orders") else np.full(52, -0.5)
      x = _pair(np.repeat(level[:, None], 100, axis=1), rng)
      third = rng.uniform(size=x.shape[1:])
      arrays[arm] = np.stack([x[0], x[1], third], axis=-1).astype("float32")
    # Uniform margins: the draws are already on the scale of the PITs.
    arrays["independence"] = np.random.default_rng(s).uniform(size=(52, 100, 3))
    v = np.concatenate([_pair(truth, rng), rng.uniform(size=(1, 52))]).T
    # The stored test days include some without draws, before the scored ones.
    early = pd.date_range("2020-12-01", periods=3)
    np.savez(
      cell / "draws.npz",
      allow_pickle=False,
      v_test=np.concatenate([rng.uniform(size=(3, 3)), v]),
      test_issue=early.append(DAYS).to_numpy(),
      pit_variables=np.array(VARIABLES),
      **arrays,
    )
    scores = pd.DataFrame({"issue": DAYS.strftime("%Y-%m-%d")})
    pd.concat([scores, scores]).sort_values("issue").to_csv(
      cell / "draw_scores.csv", index=False
    )
    (cell / "DONE").touch()
  return root


def _run(
  script: dict[str, Any], cells: Path, out: Path
) -> dict[str, pd.DataFrame]:
  options = ["--cells", str(cells), "--out", str(out)]
  assert script["main"]([*options, "--context-length", "730"]) == 0
  names = ("fifths", "change", "spread", "checks")
  return {n: pd.read_csv(out / f"{n}.csv") for n in names}


def _check(table: pd.DataFrame, check: str) -> pd.Series:
  return _row(table[table["check"] == check], "chain", "obs:a-obs:b")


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
