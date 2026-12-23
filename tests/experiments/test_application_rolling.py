"""Model A2 through the real CLI, with a hermetic one-step forecaster."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from scripts.paper.application import rolling_study

from npcc import BackendSpec
from npcc.core import registry
from npcc.core.backends._history import OneStepMargin
from npcc.experiments.application import cli
from npcc.experiments.application.data import load_station, write_synthetic
from npcc.experiments.application.derived import derive
from npcc.experiments.application.rolling import ARMS
from npcc.experiments.application.rolling_data import (
  daily_series,
  load_rolling_config,
)
from npcc.experiments.application.rolling_scores import DERIVED, MODELED

if TYPE_CHECKING:
  from pathlib import Path

_CONFIG = """[rolling]
data_dir = "{root}"
model_path = "{root}/model.ckpt"
stations = [0]
verify = false
train = [2020-12-15, 2020-12-31]
test = [2021-01-01, 2021-01-03]
context_length = 8
min_history = 3
past_observations = {past}
k = 3
batch_size = 4
n_draws = 6
save_draws = true
"""


@pytest.fixture(params=[False, True], ids=["pit-history", "past-observations"])
def config(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
  """One station across the year boundary, under either choice of ``Z``."""
  write_synthetic(
    tmp_path,
    n_stations=1,
    start=dt.date(2020, 12, 15),
    end=dt.date(2021, 1, 3),
    measured=True,
  )
  (tmp_path / "model.ckpt").write_bytes(b"fixture")
  path = tmp_path / "rolling.toml"
  past = "true" if request.param else "false"
  path.write_text(_CONFIG.format(root=tmp_path, past=past))
  return path


@pytest.fixture()
def calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
  """Register a forecaster that checks every window it is handed.

  Each window must end in the pending row, hold at least ``min_history``
  verified responses, and carry finite features wherever its response is
  observed; each query must hold zero placeholders for the past-only
  columns. The forecast reads the window and the query, so a value read from
  the wrong rows changes it.
  """
  counts: list[int] = []

  class Weather(OneStepMargin):
    def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
      return x.new_tensor([0.05, 0.25, 0.5, 0.75, 0.95])

    def _forecast_windows(
      self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
    ) -> torch.Tensor:
      valid = targets.isfinite()
      assert targets.shape[1] <= self.context_length
      assert (valid.sum(1) >= 3).all()
      assert not valid[:, -1].any()
      assert features[valid].isfinite().all()
      assert len(queries) <= self.batch_size
      counts.append(self.history_columns)
      center = targets.double().nanmean(1)
      if self.history_columns:
        assert torch.count_nonzero(queries[:, -self.history_columns :]) == 0
        past = features[:, :, -self.history_columns :].double().tanh()
        center += 0.02 * past.masked_fill(~valid[..., None], torch.nan).nanmean(
          (1, 2)
        )
      scale = (
        ((targets - center[:, None]).square().nanmean(1)).sqrt().clamp_min(1.0)
      )
      center += 0.03 * features[:, :, 0].double().tanh().nanmean(1)
      loc = center[:, None] + 0.1 * queries[:, :1].tanh()
      levels = self._native_levels(queries)
      result = loc + scale[:, None] * torch.special.ndtri(levels)
      assert isinstance(result, torch.Tensor)
      return result

  for backend in ("tsicl", "timesfm"):
    monkeypatch.setitem(
      registry._REGISTRY,
      backend,
      BackendSpec(Weather, supports_missing_history=True),
    )
  return counts


def _stage(config: Path, stage: str, *extra: str, folder: str = "run") -> Path:
  out = config.parent / folder
  assert (
    cli.main([stage, "--config", str(config), "--out", str(out), *extra]) == 0
  )
  return out / "stations" / "000" / "a2"


def test_verification_clock(config: Path) -> None:
  """A reporting delay must make the previous day's observation pending.

  At +24 h and a one-hour delay, the observation valid at an issue is
  reported after it, so one row is pending in every window; with no delay,
  none is. The daily series keeps a missing day as a gap row.
  """
  cfg = load_rolling_config(config)
  assert cfg is not None
  assert cfg.pending_rows == 1
  assert replace(cfg, reporting_lag_hours=0).pending_rows == 0
  assert replace(cfg, reporting_lag_hours=24).pending_rows == 1
  assert replace(cfg, reporting_lag_hours=25).pending_rows == 2
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  series = daily_series(station, cfg, MODELED + DERIVED, modeled=len(MODELED))
  assert len(series.issue) == 20
  assert (np.diff(series.issue) == np.timedelta64(1, "D")).all()
  assert series.test.sum() == 3
  with pytest.raises(ValueError, match="context_length"):
    replace(cfg, context_length=3)


def test_short_warmup(config: Path, calls: list[int]) -> None:
  """Enough observations for a margin may still leave the second tree empty."""
  config.write_text(config.read_text().replace("2020-12-15", "2020-12-22"))
  with pytest.raises(ValueError, match="second-tree PITs"):
    _stage(config, "preflight")
  assert not calls


def test_rolling_pipeline(config: Path, calls: list[int]) -> None:
  """Every arm must be scored on the same cases, and resume reuse its stage.

  The mixtures' scores must be read from their members' log densities, the
  draws must keep the derived variables consistent with the measured ones,
  and ``Z`` must reach margins and copulas alike.
  """
  cfg = load_rolling_config(config)
  assert cfg is not None
  history = 3 if cfg.past_observations else 0
  _stage(config, "preflight")
  root = _stage(config, "margins")
  assert set(calls) == {history}
  n = len(calls)
  _stage(config, "margins", "--resume")
  assert len(calls) == n
  _stage(config, "copulas")
  assert set(calls[n:]) == {history}
  n = len(calls)
  _stage(config, "copulas", "--resume")
  assert len(calls) == n
  _stage(config, "evaluate")
  tables = config.parent / "run" / "tables"
  paired = pd.read_csv(tables / "rolling_paired.csv")
  assert set(paired["reference"]) == set(ARMS) - {"vine-mixture"}
  assert (paired["n_cases"] == 3).all()
  assert len(pd.read_parquet(root / "margins" / "margins.parquet")) == 9
  copulas = root / "copulas"
  with np.load(copulas / "logs.npz") as logs:
    test = np.isin(logs["issue"], logs["issue"][-3:])
    for name in ("chain", "vine"):
      members = logs[f"{name}-mixture_members"]
      assert members.shape[0] == 3
      np.testing.assert_allclose(
        logs[f"{name}-mixture"][test],
        np.logaddexp.reduce(members[:, test], axis=0) - np.log(3),
      )
      np.testing.assert_array_equal(logs[name], members[0])
  with np.load(copulas / "draws.npz") as data:
    assert tuple(data["variables"]) == MODELED + DERIVED
    for arm in ARMS:
      draws = data[arm]
      assert draws.shape == (3, 6, 5)
      assert np.isfinite(draws).all()
      np.testing.assert_allclose(
        draws[..., 3:],
        derive(draws[..., :3], MODELED, DERIVED),
        atol=1e-4,
        rtol=1e-5,
      )
  scores = pd.read_parquet(copulas / "scores.parquet")
  nll = scores.pivot(index="issue", columns="arm", values="joint_nll_modeled")
  assert nll.shape == (3, len(ARMS))
  assert np.isfinite(nll.to_numpy()).all()
  assert (copulas / "timing.json").is_file()


def test_unverified_values(config: Path, calls: list[int]) -> None:
  """Neither today's truth nor a pending verification may move today's forecast.

  The observations of the last two issues are changed. The last issue's
  marginal quantiles, copula log densities and draws were issued before
  either was verified, so they must not move; its PITs must, being read at
  its own changed observation.
  """
  root = _stage(config, "margins")
  _stage(config, "copulas")
  path = config.parent / "y.nc"
  with xr.open_dataset(path, engine="h5netcdf") as reader:
    y = reader.load()
  mask = (
    y["forecast_reference_time"].values >= np.datetime64("2021-01-02")
  ) & (y["t"].values == 24)
  y[MODELED[0]].values[mask] += 2.0
  y.to_netcdf(path, engine="h5netcdf")
  other = _stage(config, "margins", folder="again")
  _stage(config, "copulas", folder="again")
  with (
    np.load(root / "margins" / "predictions.npz") as prev,
    np.load(other / "margins" / "predictions.npz") as changed,
  ):
    assert (prev["pits"][-2:, 0] != changed["pits"][-2:, 0]).all()
    np.testing.assert_array_equal(
      prev["quantiles"][-1], changed["quantiles"][-1]
    )
  with (
    np.load(root / "copulas" / "draws.npz") as old,
    np.load(other / "copulas" / "draws.npz") as new,
  ):
    for arm in ARMS:
      np.testing.assert_array_equal(old[arm][-1], new[arm][-1])


def test_timesfm_study(config: Path, calls: list[int]) -> None:
  """Both forecast stages must honor a TimesFM directory and its digest."""
  folder = config.parent / "timesfm"
  folder.mkdir()
  (folder / "config.json").write_text("{}")
  weights = folder / "model.safetensors"
  weights.write_bytes(b"fixture")
  config.write_text(
    config.read_text()
    .replace("[rolling]", '[rolling]\nbackend = "timesfm"')
    .replace("model.ckpt", "timesfm")
  )
  _stage(config, "margins")
  _stage(config, "copulas")
  assert calls
  weights.write_bytes(b"changed")
  with pytest.raises(ValueError, match="match"):
    _stage(config, "copulas", "--resume")


def test_rolling_study_profiles_one_station(
  config: Path, calls: list[int]
) -> None:
  """The profiling script must time each step and score each draw count.

  The copulas are fitted once and drawn from at every count, so a larger
  count must not refit them.
  """
  root = config.parent / "study"
  root.mkdir()
  (root / "tsicl.toml").write_text(config.read_text())
  rolling_study.run(root, "tsicl", None, [])
  margins = root / "tsicl" / "margins"
  assert (margins / "stats.json").is_file()
  rolling_study.run(root, "tsicl", "tsicl", [3, 5])
  for count in (3, 5):
    folder = root / "tsicl" / "tsicl" / str(count)
    scores = pd.read_parquet(folder / "scores.parquet")
    assert set(scores["arm"]) == set(ARMS)
    assert (folder / "tables" / "rolling_scores.csv").is_file()
    assert (folder / "stats.json").is_file()
