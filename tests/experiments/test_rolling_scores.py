"""Checks on the scales and case pairing of rolling weather scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from npcc.experiments.application.rolling_scores import (
  MODELED,
  score_case,
  summarize,
)

if TYPE_CHECKING:
  from pathlib import Path


def test_measured_scores() -> None:
  """Errors confined to derived responses must leave triple scores unchanged."""
  obs = np.array([10.0, 60, 1000, 2, 4])
  draws = np.tile(obs, (4, 1))
  draws[:, 3] += 10
  scores = score_case(
    0, np.datetime64("2021-01-01"), "mixture", obs, draws, np.full(5, 2.0), 7.0
  )
  assert scores["energy"] == pytest.approx(5)
  assert scores["crps_dew_point_temperature"] == pytest.approx(10)
  assert scores["violation_td_above_t"] == pytest.approx(1)
  assert scores["energy_trhp"] == pytest.approx(0)
  assert scores["variogram_trhp"] == pytest.approx(0)
  assert scores["joint_nll_modeled"] == pytest.approx(7)
  assert len([c for c in scores if c.startswith("crps_")]) == 5


def test_paired_issues(tmp_path: Path) -> None:
  """Gaps across stations must preserve equal weights and gaps across arms must fail."""
  rows = []
  margins = []
  obs = np.array([10.0, 60, 1000, 2, 4])
  for station, day in [(0, 1), (0, 2), (1, 1)]:
    issue = np.datetime64(f"2021-01-0{day}")
    for arm, nll in [("vine-mixture", 2.0 * station), ("gaussian", 0.0)]:
      rows.append(
        score_case(
          station, issue, arm, obs, np.tile(obs, (2, 1)), np.ones(5), nll
        )
      )
    for variable in MODELED:
      margins.append(
        {
          "station": station,
          "issue": issue,
          "variable": variable,
          "pit": 0.5,
          "logpdf": -1.0,
          "crps": 1.0,
        }
      )
  scores, calibration = pd.DataFrame(rows), pd.DataFrame(margins)
  summarize(scores, calibration, tmp_path)
  means = pd.read_csv(tmp_path / "rolling_scores.csv", index_col="arm")
  pairs = pd.read_csv(tmp_path / "rolling_paired.csv", index_col="score")
  assert means.loc["vine-mixture", "joint_nll_modeled"] == pytest.approx(1)
  assert pairs.loc[
    "joint_nll_modeled", "primary_minus_reference"
  ] == pytest.approx(1)
  assert set(pd.read_csv(tmp_path / "rolling_margins.csv")["variable"]) == set(
    MODELED
  )
  with pytest.raises(ValueError, match="identical cases"):
    summarize(scores.iloc[:-1], calibration, tmp_path)
  with pytest.raises(ValueError, match="matching marginal"):
    summarize(scores, calibration.iloc[:-1], tmp_path)
