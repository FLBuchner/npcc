"""Chronological forecasts from the real rolling CLI with a CPU test model."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from scripts.paper.application import timesfm_dependence as study

from npcc import BackendSpec
from npcc.core import registry
from npcc.core.backends._history import OneStepMargin
from npcc.experiments.application import cli
from npcc.experiments.application.data import load_station, write_synthetic
from npcc.experiments.application.derived import derive
from npcc.experiments.application.rolling import _replay
from npcc.experiments.application.rolling_data import (
  daily_cases,
  load_rolling_config,
)
from npcc.experiments.application.rolling_scores import DERIVED, MODELED

if TYPE_CHECKING:
  from pathlib import Path

_ROOTS = ("root_T", "root_RH", "root_P")
_ARMS = (*_ROOTS, "mixture", "gaussian", "independence")


@pytest.fixture()
def config(tmp_path: Path) -> Path:
  """Exercise the year boundary with shuffled rows and two distractor leads."""
  write_synthetic(
    tmp_path,
    n_stations=1,
    start=dt.date(2020, 12, 15),
    end=dt.date(2021, 1, 3),
    measured=True,
  )
  (tmp_path / "model.ckpt").write_bytes(b"fixture")
  path = tmp_path / "rolling.toml"
  path.write_text(f"""[rolling]
data_dir = "{tmp_path}"
model_path = "{tmp_path}/model.ckpt"
stations = [0]
verify = false
train = [2020-12-15, 2020-12-31]
test = [2021-01-01, 2021-01-03]
context_length = 8
min_history = 3
batch_size = 4
n_draws = 6
save_draws = true
""")
  return path


@pytest.fixture()
def calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
  """Track prediction calls and enforce the historical-only feature contract."""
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
      # Include the root covariate and historical conditioning direction.
      center += 0.03 * features[:, :, 0].double().tanh().nanmean(1)
      loc = (
        center[:, None]
        + 0.1 * queries[:, :1].tanh()
        + 0.05 * queries[:, 1:2].tanh().sum(dim=1, keepdim=True)
      )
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


def test_midnight_history(config: Path) -> None:
  """A reporting delay must keep the previous midnight observation off the clock."""
  cfg = load_rolling_config(config)
  assert cfg is not None
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  panel = daily_cases(station, cfg, MODELED + DERIVED)
  index = np.flatnonzero(panel.test)[0]
  past = panel.history(index, panel.y)
  assert past.shape == (8, 5)
  assert np.isnan(past[-1]).all()
  np.testing.assert_array_equal(past[:-1], panel.y[index - 8 : index - 1])
  immediate = replace(panel, cfg=replace(cfg, reporting_lag_hours=0))
  np.testing.assert_array_equal(
    immediate.history(index, panel.y), panel.y[index - 8 : index]
  )
  with pytest.raises(ValueError, match="context_length"):
    replace(cfg, context_length=3)


def test_short_warmup(config: Path, calls: list[int]) -> None:
  """Enough observations for a margin may still leave the second tree empty."""
  config.write_text(config.read_text().replace("2020-12-15", "2020-12-21"))
  with pytest.raises(ValueError, match="conditional PITs"):
    _stage(config, "preflight")
  assert not calls


def test_rolling_pipeline(config: Path, calls: list[int]) -> None:
  """Keep all roots and both derived variables through scoring and resume."""
  _stage(config, "preflight")
  root = _stage(config, "margins")
  assert set(calls) == {2}
  n = len(calls)
  _stage(config, "margins", "--resume")
  assert len(calls) == n
  _stage(config, "copulas")
  assert set(calls[n:]) == {6}
  n = len(calls)
  _stage(config, "copulas", "--resume")
  assert len(calls) == n
  _stage(config, "evaluate")
  tables = config.parent / "run" / "tables"
  paired = pd.read_csv(tables / "rolling_paired.csv")
  assert set(paired["reference"]) == set(_ARMS) - {"mixture"}
  assert (paired["n_cases"] == 3).all()
  assert (root / "margins" / "predictions.npz").is_file()
  assert len(pd.read_parquet(root / "margins" / "margins.parquet")) == 9
  copulas = root / "copulas"
  ranks = np.load(copulas / "ranks.npy")
  assert ranks.shape[1:] == (3, 2)
  assert np.isnan(ranks[0]).all() and np.isfinite(ranks[-2]).all()
  with np.load(copulas / "draws.npz") as data:
    assert tuple(data["variables"]) == MODELED + DERIVED
    for root_arm in _ROOTS:
      selected = (data[root_arm] == data["mixture"]).all(axis=-1)
      assert (selected.sum(axis=1) == 2).all()
    for arm in _ARMS:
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
  assert nll.shape == (3, 6)
  expected = np.log(3) - np.logaddexp.reduce(
    -nll[list(_ROOTS)].to_numpy(), axis=1
  )
  np.testing.assert_allclose(nll["mixture"], expected)


def test_unverified_values(config: Path, calls: list[int]) -> None:
  """Neither current truth nor a pending verification may affect today's draws."""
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
    # The altered measurements change verification without changing the
    # distribution that was already available at forecast time.
    assert (prev["pits"][-2:, 0] != changed["pits"][-2:, 0]).all()
    np.testing.assert_array_equal(
      prev["quantiles"][-1], changed["quantiles"][-1]
    )
  with (
    np.load(root / "copulas" / "draws.npz") as old,
    np.load(other / "copulas" / "draws.npz") as new,
  ):
    for arm in _ARMS:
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
  assert set(calls) == {2, 6}
  weights.write_bytes(b"changed")
  with pytest.raises(ValueError, match="match"):
    _stage(config, "copulas", "--resume")


def test_batched_replay(config: Path, calls: list[int]) -> None:
  """Catch reordered forecasts and draws when dates share a model call."""
  from npcc.experiments.application import rolling

  cfg = load_rolling_config(config)
  assert cfg is not None
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  panel = daily_cases(station, cfg, MODELED + DERIVED)
  # An absent issue moves through several different slots during replay.
  keep = np.arange(len(panel.issue)) != 10
  panel = replace(
    panel,
    issue=panel.issue[keep],
    valid=panel.valid[keep],
    x=panel.x[keep],
    y=panel.y[keep],
    test=panel.test[keep],
  )
  small, large = config.parent / "single", config.parent / "batch"
  counts = []
  for size, out in ((1, small), (24, large)):
    cases = replace(panel, cfg=replace(cfg, batch_size=size))
    out.mkdir()
    calls.clear()
    rolling.fit_margins(cases, out)
    rolling.fit_copulas(cases, out, out)
    counts.append((calls.count(2), calls.count(6)))
  assert counts[1][0] < counts[0][0] / 3
  assert counts[1][1] < counts[0][1] / 3
  for name in ("predictions.npz", "draws.npz"):
    with np.load(small / name) as a, np.load(large / name) as b:
      for key in a:
        if a[key].dtype.kind == "f":
          np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=0)
  np.testing.assert_allclose(
    np.load(small / "ranks.npy"),
    np.load(large / "ranks.npy"),
    atol=1e-12,
    rtol=0,
  )
  for name in ("margins.parquet", "scores.parquet"):
    pd.testing.assert_frame_equal(
      pd.read_parquet(small / name),
      pd.read_parquet(large / name),
      atol=1e-12,
      rtol=0,
    )


def test_replay_matches_scalar_vines(config: Path, calls: list[int]) -> None:
  """Detect wrong directions, root covariates or simulated rank histories."""
  from pyvinecopulib.core.extend import to_numpy

  from npcc import FitControlsRosenblattBicop, fit_rolling_vines
  from npcc.experiments.application import rolling
  from npcc.experiments.application.joint_scores import inverse_margins

  cfg = load_rolling_config(config)
  assert cfg is not None
  cfg = replace(cfg, batch_size=24)
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  cases = daily_cases(station, cfg, MODELED + DERIVED)
  out = config.parent
  rolling.fit_margins(cases, out)
  rolling.fit_copulas(cases, out, out)
  with np.load(out / "predictions.npz") as data:
    pits, logpdf, quantiles = data["pits"], data["logpdf"], data["quantiles"]
  ranks = np.load(out / "ranks.npy")
  scores = pd.read_parquet(out / "scores.parquet").set_index(["issue", "arm"])
  controls = FitControlsRosenblattBicop(
    backend=cfg.backend,
    backend_kwargs=rolling._kwargs(cfg, 6),
    feature_transform="logit",
    batch_size=cfg.batch_size,
    quantile_table_config=rolling._GRID,
  )
  features = np.column_stack([cases.x, cases.y[:, :3], pits])
  with np.load(out / "draws.npz") as draws:
    for row, i in enumerate(np.flatnonzero(cases.test)):
      fit = fit_rolling_vines(
        torch.from_numpy(cases.history(i, pits)),
        controls,
        x=torch.from_numpy(cases.history(i, features)),
        conditional_history=torch.from_numpy(cases.history(i, ranks)),
      )
      x = torch.from_numpy(np.r_[cases.x[i], np.zeros(6)][None])
      u = torch.from_numpy(pits[i : i + 1])
      torch.testing.assert_close(
        fit.conditional_pits(u, x=x)[0], torch.from_numpy(ranks[i])
      )
      base, _ = rolling._uniforms(cases, i)
      for name, vine in zip(_ROOTS, fit.vines, strict=True):
        expected = -vine.logpdf(u, x=x).item() - logpdf[i].sum()
        assert scores.loc[
          (cases.issue[i], name), "joint_nll_modeled"
        ] == pytest.approx(expected, abs=1e-10)
        values = vine.inverse_rosenblatt(
          torch.from_numpy(base), x=x.expand(len(base), -1)
        )
        measured = inverse_margins(
          to_numpy(values)[None], rolling._LEVELS, quantiles[i : i + 1]
        )
        np.testing.assert_allclose(
          draws[name][row, :, :3], measured[0], rtol=1e-6, atol=1e-6
        )


def test_replay_matches_scalar_margins(config: Path, calls: list[int]) -> None:
  """Mixing responses in a batch must preserve each transform and scale."""
  from npcc import create_backend
  from npcc.experiments.application import rolling

  cfg = load_rolling_config(config)
  assert cfg is not None
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  cases = daily_cases(station, cfg, MODELED + DERIVED)
  rolling.fit_margins(cases, config.parent)
  with np.load(config.parent / "predictions.npz") as data:
    for j, spec in enumerate(rolling._SPECS):
      model = create_backend(
        cfg.backend,
        transform=spec.transform,
        eps=rolling._EPS,
        device=cfg.device,
        batch_size=cfg.batch_size,
        quantile_table_config=rolling._GRID,
        backend_kwargs=rolling._kwargs(cfg, 2),
      )
      y = spec.to_model(cases.y[:, j], MODELED[j])
      features = np.column_stack(
        (cases.x, np.delete(cases.y[:, :3], j, axis=1))
      )
      for i in np.flatnonzero(cases.test):
        model.fit(
          torch.from_numpy(cases.history(i, y)),
          x=torch.from_numpy(cases.history(i, features)),
        )
        x = torch.from_numpy(np.r_[cases.x[i], np.zeros(2)][None])
        obs = torch.from_numpy(y[i : i + 1])
        pit = model.cdf(obs, x=x).clamp(rolling._EPS, 1 - rolling._EPS)
        assert data["pits"][i, j] == pytest.approx(pit.item(), abs=1e-12)
        expected = model.pdf(obs, x=x).log().item() - spec.log_scale
        assert data["logpdf"][i, j] == pytest.approx(expected, abs=1e-12)
        levels = torch.from_numpy(rolling._LEVELS)
        q = model.icdf(levels, x=x.expand(len(levels), -1))
        torch.testing.assert_close(
          torch.from_numpy(data["quantiles"][i, :, j]), q * spec.scale
        )


def test_timesfm_dependence(config: Path, calls: list[int]) -> None:
  """Shortened replay must preserve full scores and exclude late observations."""
  cfg = load_rolling_config(config)
  assert cfg is not None
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  cases = daily_cases(station, cfg, MODELED + DERIVED)
  pits = np.random.default_rng(42).uniform(0.05, 0.95, (len(cases.issue), 3))
  _, _, ranks, logs = _replay(cases, pits)
  for scope, width in study.SCOPES.items():
    calls.clear()
    scores, replay = study.evaluate(cases, pits, scope, "logit")
    probit, _ = study.evaluate(cases, pits, scope, "probit")
    assert set(calls) == {width}
    assert np.isfinite(probit).all() and np.isfinite(scores).all()
    assert not np.allclose(scores, probit)
    if scope == "full":
      np.testing.assert_allclose(scores, logs[cases.test])
      np.testing.assert_allclose(replay, ranks[cases.test])
  study.diagnostics(cases, pits, config.parent)
  calibration = pd.read_csv(config.parent / "calibration.csv")
  assert calibration.n.tolist() == [16] * 3 + [3] * 3
  dependence = pd.read_csv(config.parent / "dependence.csv")
  assert dependence.n.tolist() == calibration.n.tolist()
  daily = pd.DataFrame(index=cases.issue[cases.test])
  daily["independence"] = 2.0
  for scope in study.SCOPES:
    daily[f"{scope}_logit"] = 3.0
    daily[f"{scope}_probit"] = 1.0
  comparisons = study.comparisons(daily, cases.station)
  np.testing.assert_allclose(comparisons.delta, [-2, 1, -1] * 3)


def test_timesfm_context(config: Path, calls: list[int]) -> None:
  """Switching lengths must rebuild the clock and preserve directional forecasts."""
  cfg = load_rolling_config(config)
  assert cfg is not None
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  cases = daily_cases(station, cfg, MODELED + DERIVED)
  assert cases.lengths[-1] == 8
  shorter = study.window(cases, 4)
  assert shorter.lengths[-1] == 4
  longer = replace(cases, cfg=replace(cfg, context_length=256, min_history=64))
  assert study.window(longer, 32).cfg.min_history == 24
  assert study.window(longer, 64).cfg.min_history == 48
  assert study.window(longer, 512).cfg.min_history == 64
  pits = np.random.default_rng(42).uniform(0.05, 0.95, (len(cases.issue), 3))
  cache: dict[str, np.ndarray] = {}
  logs, _ = study.evaluate(shorter, pits, "intermediate", "probit", cache=cache)
  assert set(calls) == {3}
  np.testing.assert_allclose(cache["lower_logs"] + cache["upper_logs"], logs)
  np.testing.assert_array_equal(cache["upper_issue"], cases.issue[cases.test])
  for tree in ("lower", "upper"):
    q = cache[f"{tree}_quantiles"]
    assert q.shape == (len(cache[f"{tree}_issue"]), 6, len(cache["levels"]))
    assert np.isfinite(q).all()
