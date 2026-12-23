"""Calendar indexing for batches of independent forecast dates."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from npcc.experiments.application.data import CaseSelection
from npcc.experiments.application.rolling_data import DailyCases, RollingConfig


@pytest.fixture
def cases() -> DailyCases:
  """Leave several gaps in a station record crossing a year boundary."""
  selection = CaseSelection(
    train=(date(2020, 12, 27), date(2020, 12, 31)),
    test=(date(2021, 1, 1), date(2021, 1, 8)),
    init_hour=6,
  )
  cfg = RollingConfig(
    Path("."), Path("model"), selection, context_length=5, min_history=2
  )
  issue = np.datetime64("2020-12-27T06") + np.array(
    [0, 1, 3, 5, 6, 8, 9, 10, 12], dtype="timedelta64[D]"
  )
  values = np.arange(18.0).reshape(-1, 2)
  return DailyCases(
    issue,
    issue + np.timedelta64(24, "h"),
    issue >= np.datetime64("2021-01-01"),
    values,
    values,
    0,
    cfg,
  )


@pytest.mark.parametrize("delay", [0, 1, 24, 25])
def test_verified_windows(cases: DailyCases, delay: int) -> None:
  """Prevent date compression, reading pending observations and batch reordering."""
  cases = replace(cases, cfg=replace(cases.cfg, reporting_lag_hours=delay))
  np.testing.assert_array_equal(cases.lengths, [0, 1, 3, 5, 5, 5, 5, 5, 5])
  indices = np.array([8, 3, 4, 6, 3])
  actual = cases.windows(indices, cases.y)
  np.testing.assert_array_equal(
    cases.indices(indices) == -1, np.isnan(actual[..., 0])
  )
  expected = np.full_like(actual, np.nan)
  for b, i in enumerate(indices):
    for j in range(5):
      day = cases.issue[i] - np.timedelta64(5 - j, "D")
      match = np.flatnonzero(cases.issue == day)
      if (
        len(match)
        and cases.valid[match[0]] + np.timedelta64(delay, "h") <= cases.issue[i]
      ):
        expected[b, j] = cases.y[match[0]]
  np.testing.assert_array_equal(actual, expected)


def test_eligible_ranks(cases: DailyCases) -> None:
  """Partial and missing conditional ranks must both reduce the verified count."""
  ranks = np.ones((len(cases.issue), 3, 2))
  ranks[1, 0, 0] = np.nan
  ranks[3] = np.nan
  eligible = cases.eligible(ranks)
  for i in range(len(ranks)):
    past = cases.history(i, ranks)
    count = np.isfinite(past).all(axis=(1, 2)).sum()
    assert eligible[i] == (count >= cases.cfg.min_history)
  with pytest.raises(ValueError, match="lengths"):
    cases.windows(np.array([1, 3]), ranks)
