"""A1's scores read again from stored draws, on small synthetic draws."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.application.derived import derive
from npcc.experiments.application.rescore import (
  ADDED_MARKER,
  VARIOGRAM_PAIRS,
  pair_column,
  rescore_draws,
  same_margins,
  summarize_rescored,
)
from npcc.experiments.application.scores import (
  CENTERED,
  INDEPENDENCE,
  score_draws,
)
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.scores import crps_sample, variogram_score

_ARMS = ("vine-mixture", "chain-mixture", INDEPENDENCE)
_CENTER = np.array([10.0, 70.0, 950.0])
_SPREAD = np.array([5.0, 10.0, 5.0])


def _triple(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
  """Values of (T, RH, p) near a Swiss station's, RH inside (0, 100)."""
  values = _CENTER + _SPREAD * rng.standard_normal((*shape, 3))
  values[..., 1] = values[..., 1].clip(5.0, 99.0)
  return values


def _full(triple: np.ndarray) -> np.ndarray:
  """The five variables of a triple: the measured three, then the derived."""
  return np.concatenate([triple, derive(triple, MODELED, DERIVED)], axis=-1)


def _cell(
  rng: np.random.Generator, n: int = 5, m: int = 8, *, vine_t_first: bool
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """One cell's observations and draws; the vine shares T when asked."""
  draws = {arm: _triple(rng, (n, m)) for arm in _ARMS}
  if vine_t_first:
    draws["vine-mixture"][..., 0] = draws[INDEPENDENCE][..., 0]
  return _full(_triple(rng, (n,))), {a: _full(d) for a, d in draws.items()}


def _frames(
  *, vine_t_first: bool = True, n: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Rescored rows, training moments and stored scores of two stations."""
  rng = np.random.default_rng(7)
  issues = np.datetime64("2021-01-01") + 7 * np.arange(n)
  rescored: list[pd.DataFrame] = []
  training: list[dict[str, object]] = []
  stored: list[pd.DataFrame] = []
  for station in (3, 9):
    observed, draws = _cell(rng, n, vine_t_first=vine_t_first)
    mean = _CENTER + rng.standard_normal(3)
    scale = _SPREAD * (1.0 + 0.1 * rng.random(3))
    frame = rescore_draws(observed, draws, mean, scale)
    case = {"station": station, "context_length": 365}
    frame.insert(0, "issue", np.tile(issues, len(frame) // n))
    for key, value in reversed(case.items()):
      frame.insert(0, key, value)
    rescored.append(frame)
    names = [v.removeprefix("obs:") for v in MODELED]
    training.append(
      {
        **case,
        **{f"mean_{k}": v for k, v in zip(names, mean, strict=True)},
        **{f"sd_{k}": v for k, v in zip(names, scale, strict=True)},
      }
    )
    for arm, values in draws.items():
      scores = score_draws(observed, values, np.r_[scale, 1.0, 1.0])
      stored.append(scores.assign(**case, issue=issues, arm=arm))
  return (
    pd.concat(rescored, ignore_index=True),
    pd.DataFrame(training),
    pd.concat(stored, ignore_index=True),
  )


def test_same_margins_breaks_ties_by_the_draws_index() -> None:
  """Tied draws must take their ranks in draw order, as a stable sort does.

  An unstable sort may give two tied draws either rank, so the same stored
  draws could be re-ranked differently from one run, or one NumPy, to
  the next, and the diagnostic would not be reproducible.
  """
  ranked = np.array([[3.0, 1.0, 3.0, 3.0, 0.0]])[..., None]
  margins = np.array([[50.0, 10.0, 40.0, 20.0, 30.0]])[..., None]
  out = same_margins(ranked, margins)
  np.testing.assert_array_equal(out[0, :, 0], [30.0, 20.0, 40.0, 50.0, 10.0])


def test_same_margins_keeps_the_ranks_and_the_values() -> None:
  """Each variable must keep one arm's ranks and the other arm's values.

  Re-ranking jointly, or sorting the values with the ranks, would change
  the pairing the diagnostic exists to isolate.
  """
  rng = np.random.default_rng(0)
  ranked, margins = rng.random((4, 9, 3)), rng.random((4, 9, 3))
  out = same_margins(ranked, margins)
  np.testing.assert_array_equal(np.sort(out, axis=1), np.sort(margins, axis=1))
  np.testing.assert_array_equal(
    np.argsort(out, axis=1, kind="stable"),
    np.argsort(ranked, axis=1, kind="stable"),
  )
  with pytest.raises(ValueError, match="one shape"):
    same_margins(ranked, margins[:, :5])


def test_measured_crps_is_identical_for_every_arm_under_same_margins() -> None:
  """Under the same margins, T, RH and p must score bit-identically.

  Every arm then holds the independence arm's values in another order, so
  any difference in their CRPS means that the values were not carried
  over whole; the summary refuses rather than reporting such a table.
  """
  rescored, training, stored = _frames()
  same = rescored[rescored["margins"] == INDEPENDENCE]
  columns = [f"crps_{v.removeprefix('obs:')}" for v in MODELED]
  by_arm = {
    arm: same.loc[same["arm"] == arm, columns].to_numpy() for arm in _ARMS
  }
  for arm in _ARMS:
    np.testing.assert_array_equal(by_arm[arm], by_arm[INDEPENDENCE])
  tables = summarize_rescored(rescored, training, stored)
  table = tables["summary_added_after_l365_same_margins"]
  assert (table["margins_crps_max_abs_diff"] == 0.0).all()
  broken = rescored.copy()
  row = broken.index[
    (broken["margins"] == INDEPENDENCE) & (broken["arm"] == "chain-mixture")
  ][0]
  broken.loc[row, columns[1]] += 1e-12
  with pytest.raises(ValueError, match="identical for every arm"):
    summarize_rescored(broken, training, stored)


def test_derived_variables_are_derived_again_not_reranked() -> None:
  """The dew point and mixing ratio must come from the re-ranked triples.

  Ranking them like a measured variable would pair a dew point with a
  temperature it was not computed from, so the stored derived columns are
  replaced by nonsense here, and must not reach any score.
  """
  rng = np.random.default_rng(3)
  observed, draws = _cell(rng, vine_t_first=False)
  junk = {arm: d.copy() for arm, d in draws.items()}
  for values in junk.values():
    values[..., 3:] = -50.0
  mean, scale = _CENTER, _SPREAD
  frame = rescore_draws(observed, junk, mean, scale)
  same = frame[(frame["margins"] == INDEPENDENCE)]
  chain = same[same["arm"] == "chain-mixture"]
  triple = same_margins(
    draws["chain-mixture"][..., :3], draws[INDEPENDENCE][..., :3]
  )
  derived = derive(triple, MODELED, DERIVED)
  for j, variable in enumerate(DERIVED):
    expected = crps_sample(derived[..., j], observed[:, 3 + j])
    column = f"crps_{variable.removeprefix('obs:')}"
    np.testing.assert_allclose(chain[column].to_numpy(), expected)
    reranked = same_margins(
      draws["chain-mixture"][..., 3:], draws[INDEPENDENCE][..., 3:]
    )
    assert not np.allclose(
      chain[column].to_numpy(),
      crps_sample(reranked[..., j], observed[:, 3 + j]),
    )


def test_the_vine_ties_independence_on_t_when_it_draws_t_first() -> None:
  """With the vine's T draws equal to independence's, its T CRPS must tie.

  The vine's sampler draws T first from the common random numbers, so a
  nonzero difference, or an interval around zero, would come from the
  rescoring and not from the forecasts.
  """
  rescored, training, stored = _frames(vine_t_first=True)
  table = summarize_rescored(rescored, training, stored)[
    "summary_added_after_l365_crps_margins"
  ].set_index(["score", "minuend", "subtrahend"])
  row = table.loc[("crps_air_temperature", "vine-mixture", INDEPENDENCE)]
  assert (row["mean"], row["low"], row["high"]) == (0.0, 0.0, 0.0)
  other = table.loc[("crps_relative_humidity", "vine-mixture", INDEPENDENCE)]
  assert other["mean"] != 0.0


def test_the_added_tables_say_they_were_added_after_the_results() -> None:
  """Each table added after reading L = 365 must say so, in name and column.

  The paper's supplement marks them; a table that reached it unmarked would
  read as fixed before the results.
  """
  rescored, training, stored = _frames()
  tables = summarize_rescored(rescored, training, stored)
  assert set(tables) == {
    f"summary_{ADDED_MARKER}_{name}"
    for name in (
      "crps_margins",
      "same_margins",
      "checks",
      "variogram_pairs",
      "variogram_shares",
      "station_scores",
    )
  }
  for frame in tables.values():
    assert frame[ADDED_MARKER].all()
  same = tables["summary_added_after_l365_same_margins"]
  assert {"energy", "variogram", CENTERED} <= set(same["score"])
  assert set(zip(same["minuend"], same["subtrahend"], strict=True)) == {
    ("chain-mixture", INDEPENDENCE),
    ("vine-mixture", INDEPENDENCE),
    ("vine-mixture", "chain-mixture"),
  }


def test_a_rescored_score_must_match_the_stored_one() -> None:
  """A rescored score away from the stored one must stop the summary.

  The stored and the rescored scores are one computation on one set of
  draws; a gap beyond the storage's rounding means the cells and the
  series were matched wrongly, and every added table would be wrong.
  """
  rescored, training, stored = _frames()
  tables = summarize_rescored(rescored, training, stored)
  checks = tables["summary_added_after_l365_checks"]
  assert checks["energy_centering_max_abs_diff"].max() <= 1e-9
  assert checks["variogram_stored_max_abs_diff"].max() <= 1e-12
  moved = stored.assign(variogram=stored["variogram"] + 1e-3)
  with pytest.raises(ValueError, match="match the stored one"):
    summarize_rescored(rescored, training, moved)


def test_the_centered_variogram_score_subtracts_the_training_mean() -> None:
  """The centered score must remove the offsets; the energy must not move.

  With the variables less their training means first, the score is the
  uncentered one of the shifted draws and observation; the energy score,
  which depends on differences only, is the same either way.
  """
  rng = np.random.default_rng(11)
  observed, draws = _cell(rng, vine_t_first=False)
  mean = _CENTER + 1.0
  frame = rescore_draws(observed, draws, mean, _SPREAD)
  own = frame[(frame["margins"] == "own") & (frame["arm"] == INDEPENDENCE)]
  x = (draws[INDEPENDENCE][..., :3] - mean) / _SPREAD
  y = (observed[:, :3] - mean) / _SPREAD
  np.testing.assert_allclose(own[CENTERED], variogram_score(x, y))
  np.testing.assert_allclose(own["energy_centered"], own["energy"], atol=1e-12)
  assert not np.allclose(own[CENTERED], own["variogram"])


def test_the_variogram_pairs_add_up_and_carry_the_offsets() -> None:
  """The pairs' parts must sum to the score, beside the means' distance.

  The supplement reads which pair the uncentered score is made of; parts
  that did not add up, or a distance on other rows than the scale's, would
  misstate it.
  """
  rescored, training, stored = _frames()
  parts = [pair_column(label) for label, _, _ in VARIOGRAM_PAIRS]
  np.testing.assert_allclose(
    rescored[parts].sum(axis=1), rescored["variogram"], rtol=1e-12
  )
  tables = summarize_rescored(rescored, training, stored)
  pairs = tables["summary_added_after_l365_variogram_pairs"]
  first = training.iloc[0]
  station = pairs[(pairs["station"] == first["station"])].set_index("pair")
  z = [
    first[f"mean_{v.removeprefix('obs:')}"]
    / first[f"sd_{v.removeprefix('obs:')}"]
    for v in MODELED
  ]
  assert station.loc["T,RH", "distance"] == pytest.approx(abs(z[0] - z[1]))
  own = rescored[rescored["margins"] == "own"]
  shares = tables["summary_added_after_l365_variogram_shares"].set_index("pair")
  for arm, short in (("vine-mixture", "vine"), (INDEPENDENCE, "independence")):
    whole = own[own["arm"] == arm].groupby("station")["variogram"].mean()
    part = own[own["arm"] == arm].groupby("station")["variogram_T_RH"].mean()
    assert shares.loc["T,RH", f"share_{short}"] == pytest.approx(
      part.mean() / whole.mean()
    )
  total = shares[[f"share_{s}" for s in ("chain", "vine", "independence")]]
  np.testing.assert_allclose(total.sum(axis=0), 1.0)


def test_the_station_scores_are_each_stations_centered_mean() -> None:
  """Table A1-a must get each station's mean centered score, per arm.

  Its levels are means of station means, read from this table; a mean over
  the cases instead, or another margins' rows, would weigh stations by
  their days or score the re-ranked draws.
  """
  rescored, training, stored = _frames()
  table = summarize_rescored(rescored, training, stored)[
    "summary_added_after_l365_station_scores"
  ]
  assert set(table["score"]) == {CENTERED}
  assert table[ADDED_MARKER].all()
  own = rescored[rescored["margins"] == "own"]
  expected = own.groupby(["station", "arm"])[CENTERED].mean()
  got = table.set_index(["station", "arm"])["value"]
  pd.testing.assert_series_equal(
    got.sort_index(), expected.sort_index(), check_names=False
  )
