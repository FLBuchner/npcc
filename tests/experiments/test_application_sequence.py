"""Chronological A3 weather forecasts using a small deterministic backend."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from npcc import NativeQuantiles, SequenceBackend, SequenceContext
from npcc.experiments.application import cli
from npcc.experiments.application.data import write_synthetic
from npcc.experiments.application.sequence_data import (
  LEADS,
  MODELED,
  SequenceConfig,
  StationPanel,
  load_panels,
  load_sequence_config,
)
from npcc.experiments.application.sequence_scores import (
  baseline_copula,
  summarize,
)

if TYPE_CHECKING:
  from pathlib import Path


class _Weather(SequenceBackend):
  calls: int = 0

  def _predict(self, context: SequenceContext, horizon: int) -> NativeQuantiles:
    self.calls += 1
    assert horizon == 8
    target = context.target_history
    assert target[:, -1].isnan().all()
    center = target.nanmean(1, keepdim=True).expand(-1, horizon)
    if context.queries is None:
      scale = (
        (target - center[:, :1])
        .square()
        .nanmean(1, keepdim=True)
        .sqrt()
        .clamp_min(0.8)
      )
    else:
      scale = 2.0
      center = 0.15 * center + 0.2 * context.queries.sum(-1)
    p = target.new_tensor([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    q = center[..., None] + (
      torch.as_tensor(scale) * torch.special.ndtri(p)
    ).reshape(-1, 1, len(p))
    return NativeQuantiles(values=q, levels=p)


@pytest.fixture()
def sequence_file(tmp_path: Path) -> Path:
  """Exercise the year boundary without a model download or weather archive."""
  write_synthetic(
    tmp_path,
    n_stations=1,
    start=dt.date(2020, 12, 10),
    end=dt.date(2021, 1, 4),
    lead_hours=LEADS,
    measured=True,
  )
  (tmp_path / "model.ckpt").write_bytes(b"fixture")
  path = tmp_path / "sequence.toml"
  path.write_text(f"""[sequence]
data_dir = "{tmp_path}"
model_path = "{tmp_path}/model.ckpt"
verify = false
warmup_start = 2020-12-10
train = [2020-12-16, 2020-12-31]
test = [2021-01-01, 2021-01-04]
context_length = 24
min_history = 8
batch_size = 8
block_size = 4
n_draws = 4
""")
  return path


def _config(path: Path) -> SequenceConfig:
  cfg = load_sequence_config(path)
  assert cfg is not None
  return cfg


def test_a3_schedule(sequence_file: Path) -> None:
  """Reject unordered leads, overlapping splits and impossible sample sizes."""
  cfg = _config(sequence_file)
  with pytest.raises(ValueError, match="lead_hours"):
    replace(cfg, lead_hours=LEADS[::-1])
  with pytest.raises(ValueError, match="dates"):
    replace(cfg, test=(cfg.train[1], cfg.test[1]))
  with pytest.raises(ValueError, match="n_draws"):
    replace(cfg, n_draws=1)


def test_midnight_cutoff(sequence_file: Path) -> None:
  """Keep midnight's previous-day lead out of a New Year forecast."""
  cfg = _config(sequence_file)
  panel = next(load_panels(cfg, (0,)))
  day = np.flatnonzero(panel.test)[:1]
  assert panel.train[day - 1].all()
  assert panel.valid[day - 1, -1] == panel.issue[day]
  hist = panel.history(panel.y, day, 8)
  assert np.isnan(hist[0, -1]).all()
  np.testing.assert_array_equal(hist[0, :-1], panel.y[day[0] - 1, :-1])
  assert np.isnan(panel.history(panel.y, np.array([0]), 8)).all()
  lagged = next(load_panels(replace(cfg, reporting_lag_hours=6), (0,)))
  past = lagged.history(lagged.y, day, 8)
  assert np.isnan(past[0, -2:]).all()
  np.testing.assert_array_equal(past[0, :-2], hist[0, :-2])
  immediate = next(load_panels(replace(cfg, reporting_lag_hours=0), (0,)))
  np.testing.assert_array_equal(
    immediate.history(immediate.y, day, 8), panel.y[day - 1]
  )


def test_gaussian_cutoff(sequence_file: Path) -> None:
  """A late training PIT must not affect the frozen reference correlation."""
  panel = next(load_panels(_config(sequence_file), (0,)))
  indices = np.flatnonzero(panel.test)
  rng = np.random.default_rng(42)
  pits = rng.uniform(size=panel.y.shape)
  draws = rng.uniform(size=(len(indices), 4, len(LEADS), 3))
  before = baseline_copula(panel, pits, indices, draws, arm="gaussian")
  pits[indices[0] - 1, -1] = [0.01, 0.99, 0.99]
  after = baseline_copula(panel, pits, indices, draws, arm="gaussian")
  for expected, actual in zip(before, after, strict=True):
    np.testing.assert_array_equal(expected, actual)


def _change_rows(cfg: SequenceConfig, indices: np.ndarray) -> None:
  for name in ("x.nc", "y.nc"):
    path = cfg.data_dir / name
    with xr.open_dataset(path, engine="h5netcdf") as reader:
      ds = reader.load().isel(s=indices)
    ds.to_netcdf(path, engine="h5netcdf")


def test_panel_gaps_and_duplicates(sequence_file: Path) -> None:
  """A missing row must keep its clock slot and a repeated key must fail."""
  cfg = _config(sequence_file)
  panel = next(load_panels(cfg, (0,)))
  row = panel.row[-2, 3]
  with xr.open_dataset(cfg.data_dir / "x.nc", engine="h5netcdf") as x:
    indices = np.arange(x.sizes["s"])[::-1]
  _change_rows(cfg, indices[indices != row])
  modified = next(load_panels(cfg, (0,)))
  assert not modified.available[-2, 3]
  hist = modified.history(modified.y, np.array([len(panel.issue) - 1]), 8)
  assert np.isnan(hist[0, 3]).all()
  np.testing.assert_array_equal(hist[0, 4], panel.y[-2, 4])
  duplicate = modified.row[-2, 4]
  _change_rows(cfg, np.append(np.arange(len(indices) - 1), duplicate))
  with pytest.raises(ValueError, match="duplicate"):
    next(load_panels(cfg, (0,)))


@pytest.fixture()
def weather(monkeypatch: pytest.MonkeyPatch) -> _Weather:
  """Keep inference deterministic while recording calls across CLI stages."""
  from npcc.experiments.application import sequence_runner

  backend = _Weather(batch_size=8)
  monkeypatch.setattr(
    sequence_runner, "create_sequence_backend", lambda *a, **kw: backend
  )
  return backend


def _run(config: Path, stage: str, *extra: str, folder: str = "run") -> Path:
  out = config.parent / folder
  assert (
    cli.main([stage, "--config", str(config), "--out", str(out), *extra]) == 0
  )
  return out / "stations" / "000" / "a3"


def test_a3_stages(sequence_file: Path, weather: _Weather) -> None:
  """A3 runs all leads, keeps the physical units and resumes verified blocks."""
  _run(sequence_file, "preflight")
  assert weather.calls == 0
  root = _run(sequence_file, "margins")
  calls = weather.calls
  assert calls > 0
  _run(sequence_file, "margins", "--resume")
  assert weather.calls == calls
  _run(sequence_file, "copulas")
  assert weather.calls > calls
  calls = weather.calls
  _run(sequence_file, "copulas", "--resume")
  assert weather.calls == calls
  _run(sequence_file, "evaluate")
  for arm in ("a3", "independence", "gaussian"):
    frame = pd.concat(
      [pd.read_parquet(p) for p in (root / arm).glob("*/scores.parquet")]
    )
    assert len(frame) == 4 * 8
    assert np.isfinite(frame["joint_nll_modeled"]).all()
    assert set(frame["lead_hours"]) == set(LEADS)
    for path in (root / arm).glob("*/draws.npz"):
      with np.load(path) as file:
        draws = file["values"]
        assert draws.shape[1:] == (4, 8, 5)
        assert np.isfinite(draws).all()
        assert ((draws[..., 1] >= 0) & (draws[..., 1] <= 100)).all()
        assert (draws[..., 3] <= draws[..., 0]).all()
  tables = sequence_file.parent / "run" / "tables"
  paired = pd.read_csv(tables / "sequence_paired_all.csv")
  assert set(paired["reference"]) == {"independence", "gaussian"}
  assert (paired["n_issues"] == 4).all()
  for _, group in paired.groupby(["score", "reference"]):
    differences = group.set_index("lead_hours")["a3_minus_reference"]
    assert set(differences.index) == {"overall", *map(str, LEADS)}
    assert differences["overall"] == pytest.approx(
      differences.drop("overall").mean()
    )
  file = next((root / "margins").glob("*/native.npz"))
  file.write_bytes(b"broken")
  with pytest.raises(ValueError, match="digest"):
    _run(sequence_file, "margins", "--resume")
  sequence_file.write_text(sequence_file.read_text().replace("24", "32"))
  with pytest.raises(ValueError, match="matching"):
    _run(sequence_file, "margins", "--resume")


def test_unverified_values(sequence_file: Path, weather: _Weather) -> None:
  """Changing current observations cannot change its forecast or simulations."""
  cfg = _config(sequence_file)
  root = _run(sequence_file, "margins")
  _run(sequence_file, "copulas", "--copulas", "a3")
  panel = next(load_panels(cfg, (0,)))
  path = cfg.data_dir / "y.nc"
  with xr.open_dataset(path, engine="h5netcdf") as reader:
    y = reader.load()
  # Includes the most recent +24h observation and today's unverified values.
  rows = np.r_[panel.row[-2, -1], panel.row[-1]]
  y["obs:air_temperature"].values[rows] += 1.0
  # Missing derived measurements affect the score scale only. They must
  # neither invalidate the measured triple nor poison the scale with NaN.
  train_row = panel.row[panel.train][0, 0]
  y["obs:dew_point_temperature"].values[train_row] = np.nan
  y.to_netcdf(path, engine="h5netcdf")
  other = _run(sequence_file, "margins", folder="again")
  _run(sequence_file, "copulas", "--copulas", "a3", folder="again")
  for name in ("margins/*/native.npz", "a3/*/draws.npz"):
    a = sorted(root.glob(name))[-1]
    b = other / a.relative_to(root)
    with np.load(a) as old, np.load(b) as new:
      np.testing.assert_array_equal(old["values"][-1], new["values"][-1])


def test_replay_space_limit(sequence_file: Path, weather: _Weather) -> None:
  """A low disk limit must stop replay before the first rank is predicted."""
  root = _run(sequence_file, "margins")
  calls = weather.calls
  status = cli.main(
    [
      "copulas",
      "--config",
      str(sequence_file),
      "--out",
      str(sequence_file.parent / "run"),
      "--min-free-gb",
      "1e12",
    ]
  )
  assert status == 3
  assert weather.calls == calls
  assert not (root / "ranks").exists()


def test_arm_accounting(
  sequence_file: Path, weather: _Weather, monkeypatch: pytest.MonkeyPatch
) -> None:
  """An arm must own its prediction time and cannot reuse another arm's block."""
  from npcc.experiments.application import sequence_runner

  root = _run(sequence_file, "margins")
  elapsed = 0.0

  def timed_reference(
    panel: StationPanel,
    pits: np.ndarray,
    idx: np.ndarray,
    uniforms: np.ndarray,
    *,
    arm: str,
  ) -> tuple[np.ndarray, np.ndarray]:
    nonlocal elapsed
    elapsed += 10.0 if arm == "gaussian" else 1.0
    return baseline_copula(panel, pits, idx, uniforms, arm=arm)

  monkeypatch.setattr(sequence_runner, "perf_counter", lambda: elapsed)
  monkeypatch.setattr(sequence_runner, "baseline_copula", timed_reference)
  _run(sequence_file, "copulas")
  for arm, duration in (("a3", 0), ("gaussian", 10), ("independence", 1)):
    blocks = list((root / arm).glob("*/block.json"))
    assert blocks
    for block in blocks:
      assert json.loads(block.read_text())["seconds"] == pytest.approx(duration)
  (root / "gaussian").rename(root / "swapped")
  (root / "independence").rename(root / "gaussian")
  with pytest.raises(ValueError, match="stage"):
    _run(sequence_file, "copulas", "--copulas", "gaussian", "--resume")


def test_station_weighting(tmp_path: Path) -> None:
  """Unequal coverage must not change the station weights between reports."""
  cases = pd.DataFrame(
    [
      (station, pd.Timestamp(2021, 1, day), h)
      for station, day in [(0, 1), (0, 2), (1, 1)]
      for h in LEADS
    ],
    columns=["station", "issue", "lead_hours"],
  )
  scores = cases.merge(pd.DataFrame({"arm": ["gaussian", "a3"]}), how="cross")
  for metric in (
    "joint_nll_modeled",
    "energy",
    "variogram",
    "energy_trhp",
    "variogram_trhp",
  ):
    scores[metric] = np.where(scores.arm == "a3", 2.0 * scores.station, 0.0)
  margins = cases.merge(pd.DataFrame({"variable": MODELED}), how="cross")
  margins = margins.assign(pit=0.5, crps=0.1, logpdf=-1.0)
  summarize(scores.assign(shifted=False), margins, tmp_path)
  summarize(scores.assign(shifted=True), margins, tmp_path)
  means = pd.read_csv(tmp_path / "sequence_scores_all.csv")
  paired = pd.read_csv(tmp_path / "sequence_paired_all.csv")
  np.testing.assert_allclose(means.loc[means.arm == "a3", "energy"], 1.0)
  np.testing.assert_allclose(paired["a3_minus_reference"], 1.0)
  for table in ("scores", "paired"):
    assert pd.read_csv(tmp_path / f"sequence_{table}_unshifted.csv").empty
