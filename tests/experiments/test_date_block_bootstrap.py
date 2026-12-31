"""The application's date-block bootstrap, against a plain loop over it."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from npcc.experiments.application.scores import (
  Bootstrap,
  date_block_interval,
  date_block_summary,
)


def _panel() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Nine stations over sixty dates, each with days of its own missing."""
  rng = np.random.default_rng(5)
  days = np.arange("2021-01-01", "2021-03-02", dtype="datetime64[D]")
  stations, dates = np.meshgrid(np.arange(9), days, indexing="ij")
  held = rng.random(stations.shape) < 0.8
  # One station with three dates, which some replicates draw none of.
  held[4] = np.isin(np.arange(len(days)), [3, 4, 50])
  values = rng.normal(0.1, 1.0, stations.shape) + stations / 10.0
  order = rng.permutation(int(held.sum()))
  return stations[held][order], dates[held][order], values[held][order]


def _loop(
  stations: np.ndarray,
  dates: np.ndarray,
  values: np.ndarray,
  *,
  seed: int,
  n_boot: int,
  block: int,
) -> tuple[float, float, float]:
  """The interval and its SE, one replicate, station and date at a time."""
  station_ids, date_ids = np.unique(stations), np.unique(dates)
  held = {
    (s, d): v
    for s, d, v in zip(
      stations.tolist(), dates.tolist(), values.tolist(), strict=True
    )
  }
  n_dates, n_stations = len(date_ids), len(station_ids)
  rng = np.random.default_rng(seed)
  starts = rng.integers(n_dates, size=(n_boot, -(-n_dates // block)))
  picks = rng.integers(n_stations, size=(n_boot, n_stations))
  replicates = []
  for first, chosen in zip(starts, picks, strict=True):
    drawn = [(s + k) % n_dates for s in first for k in range(block)]
    means = []
    for i in chosen:
      own = [
        held[key]
        for t in drawn[:n_dates]
        if (key := (station_ids[i].item(), date_ids[t].item())) in held
      ]
      if own:
        means.append(np.mean(own))
    replicates.append(np.mean(means))
  low, high = np.quantile(replicates, [0.025, 0.975])
  return float(low), float(high), float(np.std(replicates, ddof=1))


@pytest.mark.parametrize("block", [None, 11])
@pytest.mark.parametrize("seed", [2026, 1])
def test_the_interval_is_that_of_a_plain_loop(
  seed: int, block: int | None
) -> None:
  """Resampling by matrix products must not change an interval.

  The replicates' counts are drawn once and shared by every comparison of
  the same size. A draw taken in another order, a date without a value
  counted as zero, or a station without a drawn date kept in the mean would
  move every interval of the paper's tables. Each panel is read twice, so
  that the second reads the shared counts.
  """
  stations, dates, values = _panel()
  rule = round(len(np.unique(dates)) ** (1.0 / 3.0))
  expected = _loop(
    stations, dates, values, seed=seed, n_boot=500, block=block or rule
  )
  for _ in range(2):
    mean, *got = date_block_summary(
      stations, dates, values, seed=seed, n_boot=500, block=block
    )
    assert got == pytest.approx(expected, rel=1e-10)
    per_station = [values[stations == s].mean() for s in np.unique(stations)]
    assert mean == pytest.approx(np.mean(per_station), rel=1e-12)


def test_an_interval_has_ten_thousand_replicates_unless_told() -> None:
  """The paper's number of replicates must be the default everywhere.

  With 500 replicates some comparisons changed sides with the seed. A
  default left behind in one place would give one table fewer replicates
  than the paper states, and nothing in the table would show it.
  """
  assert Bootstrap() == Bootstrap(n_boot=10_000, seed=2026, block=None)
  for function in (date_block_summary, date_block_interval):
    settings = inspect.signature(function).parameters
    assert settings["n_boot"].default == 10_000
    assert settings["seed"].default == 2026
    assert settings["block"].default is None
  stations, dates, values = _panel()
  assert date_block_interval(stations, dates, values) == (
    date_block_interval(stations, dates, values, seed=2026, n_boot=10_000)
  )
