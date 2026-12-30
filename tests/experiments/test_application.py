"""The weather application (A1) through its command, on a hermetic forecaster."""

from __future__ import annotations

import datetime as dt
import json
import math
import runpy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from pyvinecopulib.core.extend import to_numpy
from scipy import stats

from npcc import (
  RosenblattMixture,
  RosenblattVinecop,
  forecast_at,
  mixture_log_density,
)
from npcc.core import registry
from npcc.core._quantile_table import QuantileTable
from npcc.core._transform import resolve_transform
from npcc.core.mixture import _structure_key
from npcc.experiments.application import cli
from npcc.experiments.application import constant as app_constant
from npcc.experiments.application.config import load_config
from npcc.experiments.application.data import load_station, write_synthetic
from npcc.experiments.application.derived import (
  derive,
  mixing_ratio,
)
from npcc.experiments.application.forecast import (
  ARMS,
  LEVELS,
  MARGINS,
  RECAL,
  SAMPLED,
  Margins,
  common_uniforms,
  copula_controls,
  copula_data,
  copula_logs,
  fit_margins,
  fit_mixtures,
  inverse_margins,
  member_index,
  order_choices,
  scored_issues,
  simulate,
)
from npcc.experiments.application.runner import (
  Cell,
  case_counts,
  humidity_on_test_days,
  load_series,
  signature,
  summarize_members,
)
from npcc.experiments.application.scores import (
  CENTERED,
  CHAIN_PAIRED,
  DRAW_PAIRED,
  UNSATURATED,
  crps_column,
  score_draws,
  summarize_unsaturated,
)
from npcc.experiments.application.scores import INDEPENDENCE as INDEPENDENCE_ARM
from npcc.experiments.application.series import (
  DERIVED,
  HUMIDITY_CAP,
  MODELED,
  DailySeries,
  cap_humidity,
  daily_series,
)
from npcc.experiments.constant import GaussianCopula
from npcc.experiments.scores import joint_nll
from npcc.experiments.study import runner as study_runner
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import load_study, native_table_config
from npcc.experiments.summary import cli as summary_cli
from tests.conftest import ARForecaster, normal_quantiles

if TYPE_CHECKING:
  from collections.abc import Iterator

_CONFIG = """[application]
backend = "ar-forecaster"
data_dir = "{root}"
stations = [0]
verify = false
train = [2020-12-15, 2020-12-31]
test = [2021-01-01, 2021-01-03]
context_lengths = [6, 8]
feature_transform = "identity"
min_history = 3
past_observations = {past}
k = 3
device = "cpu"
batch_size = 4
n_draws = 6
draw_stride = 2
save_draws = true
"""
_N_TEST = 3
#: The test days drawn at: the first and the third.
_N_SCORED = 2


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
  path = tmp_path / "application.toml"
  past = "true" if request.param else "false"
  path.write_text(_CONFIG.format(root=tmp_path, past=past))
  return path


class _WeatherAR(ARForecaster):
  """:class:`ARForecaster` on each window's deviations from its own mean.

  Weather variables sit far from zero -- pressure near 950 hPa -- where an
  AR(1) toward zero would put every observation in a tail and give it no
  density. Centered on the window's mean and scaled by its spread, the
  forecast stays an AR(1) in the deviations, read from the last observed
  slot as the parent reads it, and it reads the query, so a value read from
  the wrong rows changes it.
  """

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    del features
    t = targets.double()
    last = int(t.isfinite().any(0).nonzero().max())
    lag = t.shape[1] - last
    center = t.nanmean(1)
    spread = (t - center[:, None]).square().nanmean(1).sqrt().clamp_min(0.1)
    mean = (
      center
      + self.phi**lag * (t[:, last] - center)
      + 0.1 * queries[:, 0].double().tanh()
    )
    levels = normal_quantiles(self._native_levels(queries))
    q = mean[:, None] + spread[:, None] * levels
    return self._quantile_rows(q, queries, levels_first=False)


@pytest.fixture
def calls(
  monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[tuple[int, int, int]]]:
  """Register :class:`_WeatherAR` as ``"ar-forecaster"``; record its calls.

  Each call's ``(context_length, window, history_columns)`` is kept. Every
  window must fit the forecaster's context length, hold ``min_history``
  observed rows and end in its pending row, and every query's past-only
  placeholders must be zero.
  """
  seen: list[tuple[int, int, int]] = []
  forecast = _WeatherAR._forecast_windows

  def record(
    self: _WeatherAR,
    targets: torch.Tensor,
    features: torch.Tensor,
    queries: torch.Tensor,
  ) -> torch.Tensor:
    valid = targets.isfinite()
    assert targets.shape[1] <= self.context_length
    assert (valid.sum(1) >= self.min_history).all()
    assert not valid[:, -1].any()
    if self.history_columns:
      assert torch.count_nonzero(queries[:, -self.history_columns :]) == 0
    seen.append((self.context_length, targets.shape[1], self.history_columns))
    return forecast(self, targets, features, queries)

  monkeypatch.setattr(_WeatherAR, "_forecast_windows", record)
  registry.register_backend(
    "ar-forecaster",
    _WeatherAR,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )
  try:
    yield seen
  finally:
    registry._REGISTRY.pop("ar-forecaster", None)


def _run(config: Path, *extra: str, folder: str = "run") -> Path:
  out = config.parent / folder
  argv = ["run", "--config", str(config), "--out", str(out), *extra]
  assert cli.main(argv) == 0
  return out


@pytest.mark.usefixtures("register_ar_forecaster")
def test_saturation_is_moved_at_loading(config: Path) -> None:
  """A humidity of exactly 100 % has no density on the probit scale.

  The series every regression and score reads must hold
  :data:`HUMIDITY_CAP` where the data holds 100, and nothing else may move:
  a backend left to meet the bound would fail or clamp it its own way.
  """
  cfg = load_config(config)
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  raw = np.concatenate([station.y_train, station.y_test])[
    :, station.column(MODELED[1])
  ]
  assert (raw == 100.0).any()
  series = daily_series(station, cfg, 6)
  humidity = series.y[:, 1][series.observed]
  assert humidity.max() == HUMIDITY_CAP
  assert (humidity == HUMIDITY_CAP).sum() == (raw == 100.0).sum()
  np.testing.assert_array_equal(
    np.sort(humidity[humidity < HUMIDITY_CAP]), np.sort(raw[raw < 100.0])
  )
  with pytest.raises(ValueError, match=r"\(0, 100\]"):
    cap_humidity(np.array([50.0, 100.5]), 0)
  with pytest.raises(ValueError, match=r"\(0, 100\]"):
    cap_humidity(np.array([0.0, np.nan]), 0)


def test_derived_crps_is_the_closed_form() -> None:
  """The CRPS of Td and w must be the fair CRPS of their draws.

  At RH = 100 the dew point is the air temperature, so with temperature
  draws at the 1000 quantiles of N(5, 2), the dew point's CRPS is within
  the quantization of N(5, 2)'s closed form,
  ``s (z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi))``. With two draws ``a``
  and ``b`` of the mixing ratio, its fair CRPS is exactly ``(|a - y| +
  |b - y|) / 2 - |a - b| / 2``. A CRPS read off half the draws, off the
  modeled variables only, or with each draw paired with itself, would miss
  one of them.
  """
  m = 1000
  temperature = stats.norm.ppf((np.arange(m) + 0.5) / m, loc=5.0, scale=2.0)
  modeled = np.column_stack([temperature, np.full(m, 100.0), np.full(m, 950.0)])
  draws = np.concatenate([modeled, derive(modeled, MODELED, DERIVED)], -1)
  observed = np.array([[6.0, 90.0, 950.0, 6.0, 6.0]])
  frame = score_draws(observed, draws[None], np.ones(5))
  z = (6.0 - 5.0) / 2.0
  closed = 2.0 * (
    z * (2 * stats.norm.cdf(z) - 1)
    + 2 * stats.norm.pdf(z)
    - 1 / math.sqrt(math.pi)
  )
  assert frame["crps_dew_point_temperature"][0] == pytest.approx(
    closed, abs=2e-3
  )

  pair = np.array([[10.0, 40.0, 900.0], [15.0, 70.0, 950.0]])
  two = np.concatenate([pair, derive(pair, MODELED, DERIVED)], -1)
  a, b = mixing_ratio(pair[:, 0], pair[:, 1], pair[:, 2])
  y = 6.0
  frame = score_draws(
    np.array([[12.0, 50.0, 920.0, 3.0, y]]), two[None], np.ones(5)
  )
  assert frame["crps_water_vapor_mixing_ratio"][0] == pytest.approx(
    (abs(a - y) + abs(b - y)) / 2 - abs(a - b) / 2, rel=1e-12
  )
  assert "crps_air_temperature" not in frame


def test_each_context_length_is_its_own_cell(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """``L`` is an axis: each value fits every regression at its own window.

  Each cell's forecasters must read windows up to its own ``L`` and no
  longer, and every table must carry both lengths over the same issues; a
  cell that reused the other's margins would agree with it.
  """
  cfg = load_config(config)
  out = _run(config)
  history = 3 if cfg.past_observations else 0
  assert {c[2] for c in calls} == {history}
  for length in (6, 8):
    assert max(c[1] for c in calls if c[0] == length) == length
    assert (out / "cells" / f"s000_L{length}" / "DONE").is_file()
  scores = pd.read_parquet(out / "log_scores.parquet")
  assert set(scores["context_length"]) == {6, 8}
  assert len(scores) == 2 * _N_TEST * len(ARMS)
  drawn = pd.read_parquet(out / "draw_scores.parquet")
  assert len(drawn) == 2 * _N_SCORED * len(SAMPLED)
  assert set(drawn["issue"]) == set(scores["issue"].sort_values().unique()[::2])
  wide = scores.pivot(
    index=["issue", "arm"], columns="context_length", values="joint_nll"
  )
  assert np.isfinite(wide.to_numpy()).all()
  assert not np.allclose(wide[6], wide[8])
  margins = pd.read_parquet(out / "margins.parquet")
  assert len(margins) == 2 * _N_TEST * len(MODELED)
  paired = pd.read_parquet(out / "summary_paired.parquet")
  assert set(paired["context_length"]) == {6, 8}
  log = paired["score"] == "joint_nll"
  assert set(paired.loc[log, "reference"]) == set(ARMS) - {"vine-mixture"}
  assert set(paired.loc[~log, "reference"]) == set(SAMPLED) - {"vine-mixture"}
  fixed = ~log & ~paired["added_after_l365"]
  assert set(paired.loc[fixed, "score"]) == set(DRAW_PAIRED)
  timing = pd.read_parquet(out / "timing.parquet")
  assert {"margin_fit", "copula_fit", "sample", "score"} <= set(timing["step"])
  assert (timing["seconds"] >= 0).all()


def test_a_run_resumes_only_under_its_signature(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """A resumed run must reuse finished cells and refuse changed settings.

  Rerunning with ``--resume`` must fit nothing and give the same tables; a
  new context length must run its cell alone; and a change to anything a
  cell computes must refuse the checkpoint rather than mix two designs.
  """
  out = _run(config, "--context-lengths", "6")
  first = pd.read_parquet(out / "log_scores.parquet")
  n = len(calls)
  _run(config, "--context-lengths", "6", "--resume")
  assert len(calls) == n
  pd.testing.assert_frame_equal(
    pd.read_parquet(out / "log_scores.parquet"), first
  )
  _run(config, "--resume")
  assert {c[0] for c in calls[n:]} == {8}
  config.write_text(config.read_text().replace("n_draws = 6", "n_draws = 8"))
  with pytest.raises(ValueError, match="signature"):
    _run(config, "--resume")


def test_mixtures_draws_and_scores_agree(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Every arm must be scored on the same cases from consistent arrays.

  A mixture's log density must be the log mean of its members', its first
  member must be the single arm, the draws must keep the derived variables
  consistent with the measured ones, and the log score must add the margins
  to the copula.
  """
  del calls
  out = _run(config, "--context-lengths", "8")
  cell = out / "cells" / "s000_L8"
  with np.load(cell / "logs.npz") as logs:
    test = np.isin(logs["issue"], logs["issue"][-_N_TEST:])
    for name in ("chain", "vine"):
      members = logs[f"{name}-mixture_members"]
      assert members.shape[0] == 3
      np.testing.assert_allclose(
        logs[f"{name}-mixture"][test],
        np.logaddexp.reduce(members[:, test], axis=0) - np.log(3),
      )
      np.testing.assert_array_equal(logs[name], members[0])
    vine = logs["vine"][test]
  with np.load(cell / "draws.npz") as data:
    assert tuple(data["variables"]) == MODELED + DERIVED
    assert set(data) - {"issue", "variables"} == set(SAMPLED)
    for arm in SAMPLED:
      draws = data[arm]
      assert draws.shape == (_N_SCORED, 6, 5)
      assert np.isfinite(draws).all()
      np.testing.assert_allclose(
        draws[..., 3:],
        derive(draws[..., :3], MODELED, DERIVED),
        atol=1e-4,
        rtol=1e-5,
      )
  scores = pd.read_parquet(out / "log_scores.parquet")
  margins = pd.read_parquet(out / "margins.parquet")
  logpdf = margins.groupby("issue")["logpdf"].sum().to_numpy()
  nll = scores.pivot(index="issue", columns="arm", values="joint_nll")
  np.testing.assert_allclose(nll["independence"], -logpdf)
  np.testing.assert_allclose(nll["vine"], -logpdf - vine)
  members = pd.read_parquet(out / "members.parquet")
  assert len(members) == 2 * 3 * _N_TEST


def test_unverified_values_do_not_move_a_forecast(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Neither today's truth nor a pending verification may move today's forecast.

  The observations of the last two issues are changed. The last issue's
  marginal quantiles and draws were issued before either was verified, so
  they must not move; its PITs must, being read at its own observation.
  """
  del calls
  first = _run(config, "--context-lengths", "8") / "cells" / "s000_L8"
  path = config.parent / "y.nc"
  with xr.open_dataset(path, engine="h5netcdf") as reader:
    y = reader.load()
  mask = (
    y["forecast_reference_time"].values >= np.datetime64("2021-01-02")
  ) & (y["t"].values == 24)
  y[MODELED[0]].values[mask] += 2.0
  y.to_netcdf(path, engine="h5netcdf")
  other = _run(config, "--context-lengths", "8", folder="again")
  other = other / "cells" / "s000_L8"
  with (
    np.load(first / "predictions.npz") as prev,
    np.load(other / "predictions.npz") as changed,
  ):
    assert (prev["pits"][-2:, 0] != changed["pits"][-2:, 0]).all()
    np.testing.assert_array_equal(
      prev["quantiles"][-1], changed["quantiles"][-1]
    )
  with (
    np.load(first / "draws.npz") as old,
    np.load(other / "draws.npz") as new,
  ):
    for arm in SAMPLED:
      np.testing.assert_array_equal(old[arm][-1, :, :3], new[arm][-1, :, :3])


@pytest.fixture
def fitted(
  config: Path, calls: list[tuple[int, int, int]]
) -> tuple[DailySeries, Margins, dict[str, RosenblattMixture]]:
  """One cell's margins and mixtures at ``k = 5``, more than the 3 vines."""
  del calls
  cfg = replace(load_config(config), k=5)
  series = load_series(cfg, Cell(0, 8))
  timer = StepTimer(torch.device("cpu"), {})
  margins = fit_margins(series, "cpu", timer)
  mixtures = fit_mixtures(series, copula_data(margins.pits), "cpu", timer)
  return series, margins, mixtures


def test_the_vine_mixture_holds_every_vine_once(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """At ``d = 3`` and ``k = 5`` the vine mixture must hold the 3 vines once.

  Five structures drawn without de-duplication repeat some of the three
  vines that exist, which weighs them by multiples of 1/5 and may leave one
  out; a draw then picking member 3 or 4 of a 3-member mixture would land on
  no member. Every draw must be a valid copula point.
  """
  series, _, mixtures = fitted
  vines = mixtures["vine-mixture"].members
  keys = {_structure_key(cast("RosenblattVinecop", v).structure) for v in vines}
  assert len(vines) == len(keys) == 3
  assert len(mixtures["chain-mixture"].members) == 5
  draws = simulate(series, mixtures, scored_issues(series), "cpu", _timer())
  for arm in SAMPLED:
    assert ((draws[arm] > 0) & (draws[arm] < 1)).all()


def test_the_vine_arms_score_the_products_of_the_pairs_averages(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """The vine arms' log densities must be the ones the finished cells hold.

  A finished cell stores, under the vine's name, the product of its pairs'
  averages at each issue. A run again that stored the vine's own
  ``fitted_logpdf``, its mixture over the orders, would pair the arm with
  another estimator. The chain's members have one density, their own.
  """
  _, _, mixtures = fitted
  logs, members = copula_logs(mixtures)
  vines = [
    cast("RosenblattVinecop", m) for m in mixtures["vine-mixture"].members
  ]
  averages = torch.stack([v.fitted_pair_average_logpdf() for v in vines])
  np.testing.assert_array_equal(members["vine-mixture"], averages.numpy())
  np.testing.assert_array_equal(logs["vine"], averages[0].numpy())
  np.testing.assert_array_equal(
    logs["vine-mixture"], mixture_log_density(averages).numpy()
  )
  own = np.stack([v.fitted_logpdf().numpy() for v in vines])
  assert np.nanmax(np.abs(own - members["vine-mixture"])) > 1e-4
  np.testing.assert_array_equal(
    logs["chain-mixture"], mixtures["chain-mixture"].fitted_logpdf().numpy()
  )


def _timer() -> StepTimer:
  return StepTimer(torch.device("cpu"), {})


def test_the_arms_draw_from_common_random_numbers(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Every sampled arm must invert the same uniforms, under one member choice.

  Arms drawn from independent uniforms differ by the draws' own noise as
  well as by their copulas, which a paired difference of draw scores then
  carries in full. With each member's inverse Rosenblatt transform replaced
  by one that writes its member's index into the first column and passes
  the rest through, each mixture's draws must hold the member the shared
  choice picks among its own members, and the other columns the independence
  arm's draws. A day's numbers must depend on the base seed, the station and
  the day only: not on ``L``, nor on the other days drawn.
  """
  series, _, mixtures = fitted
  for mixture in mixtures.values():
    size = len(mixture.members)
    for j, member in enumerate(mixture.members):

      def tagged(
        w: torch.Tensor,
        /,
        *,
        x: torch.Tensor | None = None,
        j: int = j,
        size: int = size,
      ) -> torch.Tensor:
        del x
        out = w.clone()
        out[:, 0] = (j + 0.5) / size
        return out

      monkeypatch.setattr(member, "inverse_rosenblatt", tagged)
  rows = scored_issues(series)
  assert len(rows) == _N_SCORED
  draws = simulate(series, mixtures, rows, "cpu", _timer())
  choices, levels = common_uniforms(series, rows)
  np.testing.assert_array_equal(draws["independence"], levels)
  for name in ("vine-mixture", "chain-mixture"):
    size = len(mixtures[name].members)
    np.testing.assert_array_equal(draws[name][..., 1:], levels[..., 1:])
    np.testing.assert_array_equal(
      draws[name][..., 0], (member_index(choices, size) + 0.5) / size
    )
  assert len(np.unique(member_index(choices, 3))) > 1

  other = load_series(series.cfg, Cell(0, 6))
  later_choices, later_levels = common_uniforms(other, scored_issues(other)[1:])
  np.testing.assert_array_equal(later_choices, choices[1:])
  np.testing.assert_array_equal(later_levels, levels[1:])


def test_orders_draws_pick_a_member_then_one_of_its_orders(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Under ``vine_draws = "orders"`` a vine draw must pick its order per draw.

  The orders sampler draws a member as before, then an order of that
  member's structure, uniform among its four and independent of the member
  choice and the levels. With each vine member's order transform replaced
  by one that writes its member's index into the first column and the
  order's into the second, the draws must hold the member the shared choice
  picks, the order :func:`order_choices` picks, and the shared levels in the
  last column; the chain mixture and the reference must draw exactly what
  they draw under the one-direction setting. A day's order choices must
  depend on the base seed, the station and the day only.
  """
  series, _, mixtures = fitted
  rows = scored_issues(series)
  onedir = simulate(series, mixtures, rows, "cpu", _timer())
  vines = mixtures["vine-mixture"].members
  size = len(vines)
  for j, member in enumerate(vines):

    def tagged(
      w: torch.Tensor,
      /,
      *,
      orders: torch.Tensor,
      x: torch.Tensor | None = None,
      j: int = j,
    ) -> torch.Tensor:
      del x
      out = w.clone()
      out[:, 0] = (j + 0.5) / size
      out[:, 1] = (orders.to(out.dtype) + 0.5) / 4
      return out

    monkeypatch.setattr(member, "order_inverse_rosenblatt", tagged)
  cfg = replace(series.cfg, vine_draws="orders")
  orders_series = load_series(cfg, Cell(0, 8))
  draws = simulate(orders_series, mixtures, rows, "cpu", _timer())
  choices, levels = common_uniforms(series, rows)
  picks = order_choices(orders_series, rows)
  vine = draws["vine-mixture"]
  np.testing.assert_array_equal(
    vine[..., 0], (member_index(choices, size) + 0.5) / size
  )
  np.testing.assert_array_equal(
    vine[..., 1], (member_index(picks, 4) + 0.5) / 4
  )
  np.testing.assert_array_equal(vine[..., 2], levels[..., 2])
  assert len(np.unique(member_index(picks, 4))) == 4
  for name in ("chain-mixture", "independence"):
    np.testing.assert_array_equal(draws[name], onedir[name])
  # The order choices are a stream of their own, not the member choices.
  assert not np.array_equal(picks, choices)

  other = load_series(cfg, Cell(0, 6))
  later = order_choices(other, scored_issues(other)[1:])
  np.testing.assert_array_equal(later, picks[1:])


def test_orders_draws_along_the_sampler_order_are_the_onedir_draws(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """A draw whose order is its member's own must be its one-direction draw.

  The orders sampler splits a block's draws by order, and each split must
  still forecast its own issue's row. Draws that land on order ``0`` invert
  the same levels as the one-direction sampler through the same pairs, so
  they must equal its draws up to rounding; a split that read another
  row's forecast would move them. Draws along the other orders must
  differ.
  """
  series, _, mixtures = fitted
  rows = scored_issues(series)
  onedir = simulate(series, mixtures, rows, "cpu", _timer())["vine-mixture"]
  orders_series = load_series(
    replace(series.cfg, vine_draws="orders"), Cell(0, 8)
  )
  draws = simulate(orders_series, mixtures, rows, "cpu", _timer())
  vine = draws["vine-mixture"]
  assert ((vine > 0) & (vine < 1)).all()
  own = member_index(order_choices(orders_series, rows), 4) == 0
  assert own.any() and (~own).any()
  # Equal up to the last place, which a cascade over fewer rows may round
  # differently; a forecast read at another row is far beyond that.
  np.testing.assert_allclose(vine[own], onedir[own], atol=1e-12, rtol=0.0)
  assert np.abs(vine[~own] - onedir[~own]).max(axis=-1).min() > 0


def test_the_vine_sampler_is_a_setting_of_the_signature(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """``vine_draws`` must be read, checked, and change only its runs' hash.

  A run of the orders sampler draws other scenarios, so resuming it under
  the one-direction setting must be refused, while naming the default
  must leave the signature as it is. An unknown sampler must be refused,
  and ``--vine-draws`` must be read off the command line.
  """
  del calls
  cfg = load_config(config)
  assert cfg.vine_draws == "onedir"
  config.write_text(config.read_text() + 'vine_draws = "orders"\n')
  orders = load_config(config)
  assert orders.vine_draws == "orders"
  assert signature(orders) != signature(cfg)
  assert signature(orders.with_vine_draws("onedir")) == signature(cfg)
  with pytest.raises(ValueError, match="vine_draws must be one of"):
    replace(cfg, vine_draws=cast("Literal['onedir', 'orders']", "both"))
  args = cli.build_parser().parse_args(
    ["run", "--config", str(config), "--out", "o", "--vine-draws", "onedir"]
  )
  assert args.vine_draws == "onedir"


def test_humidity_draws_stay_below_saturation(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """No draw may put the humidity outside ``(0, 100)`` or Td above T.

  A humidity margin on an unbounded scale draws above 100 % in its upper
  tail, and such a draw derives a dew point above the air temperature, a
  state the atmosphere does not reach, which the energy score and the dew
  point's CRPS then reward or punish as if it could. Every sampled arm's
  draws, the copula's own and the extreme levels ``1e-6`` and ``1 - 1e-6``,
  must keep the humidity strictly inside the interval and the dew point at
  most the temperature.
  """
  series, margins, mixtures = fitted
  rows = scored_issues(series)
  uniforms = simulate(series, mixtures, rows, "cpu", _timer())
  extremes = np.array([1e-6, 0.5, 1.0 - 1e-6])[None, :, None]
  uniforms["extremes"] = np.tile(extremes, (len(rows), 1, len(MODELED)))
  # Columns: temperature, humidity, pressure, then the dew point.
  temperature, humidity, dew = 0, 1, len(MODELED)
  for name, u in uniforms.items():
    draws = inverse_margins(series, margins, u, rows, "cpu")
    rh = draws[..., humidity]
    assert ((rh > 0.0) & (rh < 100.0)).all(), name
    assert (draws[..., dew] <= draws[..., temperature] + 1e-9).all(), name


def test_the_draws_come_from_the_margins_read_out(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """A draw's level must come back through its margin's own distribution.

  Draws read off a coarse table of quantiles, linear between levels and
  held at the end ones, come from another distribution than the read-out
  whose density the log score evaluates, with the tails cut at the table's
  first and last level. Every modeled draw, put through its margin's CDF at
  its issue, must return the uniform it was drawn at, tails included.
  """
  series, margins, _ = fitted
  rows = scored_issues(series)
  rng = np.random.default_rng(0)
  uniforms = rng.uniform(1e-4, 1.0 - 1e-4, size=(len(rows), 7, 3))
  uniforms[:, 0] = [1e-4, 0.5, 1.0 - 1e-4]
  draws = inverse_margins(series, margins, uniforms, rows, "cpu")
  x = torch.as_tensor(series.features())
  at = torch.as_tensor(rows).repeat_interleave(7)
  for j, (model, spec) in enumerate(zip(margins.models, MARGINS, strict=True)):
    y = torch.as_tensor(draws[..., j].reshape(-1) / spec.scale)
    with forecast_at(at):
      back = to_numpy(model.cdf(y, x=x[at])).reshape(len(rows), 7)
    np.testing.assert_allclose(back, uniforms[..., j], atol=1e-6)


@pytest.mark.parametrize("study_config", ["study_s3.toml", "study_s3b.toml"])
def test_a1_runs_the_estimator_s3_selects(study_config: str) -> None:
  """A1 must fit the estimator S3 selects its backend with, one window apart.

  A1's estimator drifted from S3's -- its feature transform, its read-out
  and its warm-up each changed on one side only -- and nothing noticed. Read
  from the shipped configurations, every setting of the estimator must
  agree: the copulas' controls (response and feature transforms, read-out,
  ``eps``), each regression's backend settings (``min_history``, the
  checkpoint and any test-time averaging a backend takes; TS-ICL's ``tta``
  is fixed in its adapter, so both read the same), the margins' read-out,
  the mixture size, and the margins' response transform. The differences
  allowed are the pending row, which A1's reporting delay holds out of every
  window and S3's series does not have, and relative humidity's margin,
  modeled on the probit of its fraction rather than S3's identity since it
  is bounded where S3's series are not.
  """
  root = Path(__file__).parents[2] / "configs"
  study = load_study(root / study_config)
  a1 = load_config(root / "application_a1.toml")
  assert a1.k == study.k_max
  assert a1.feature_transform == study.feature_transform
  for spec, name in zip(MARGINS, MODELED, strict=True):
    assert spec.eps == study.eps
    if name != MODELED[1]:
      assert spec.transform == study.margin_transform, name
  assert MARGINS[1].transform == "probit"
  assert MARGINS[1].transform != study.margin_transform
  cells = [c for c in study.cells() if c.setting == "forecasting"]
  assert cells
  for cell in cells:
    assert cell.context_length is not None
    cfg = a1.with_backend(cell.backend)
    s3 = study_runner.copula_controls(
      study, cell, cell.backend, torch.device("cpu")
    )
    mine = copula_controls(cfg, cell.context_length, "cpu")
    for name in (
      "backend",
      "transform",
      "feature_transform",
      "eps",
      "sinkhorn_iters",
    ):
      assert getattr(mine, name) == getattr(s3, name), name
    if cell.native_levels is None:
      assert mine.quantile_table_config == s3.quantile_table_config
      for spec in MARGINS:
        assert spec.quantile_table_config == native_table_config(None)
    theirs = dict(study_runner.regression_kwargs(study, cell, cell.backend))
    ours = cfg.backend_kwargs(cell.context_length)
    assert ours.pop("pending_rows") == 1
    assert theirs.pop("pending_rows", 0) == 0
    path = Path(str(theirs.pop("model_path"))).expanduser()
    assert Path(str(ours.pop("model_path"))) == path
    assert ours == theirs
  with pytest.raises(ValueError, match="feature_transform"):
    replace(a1, feature_transform="logit")


def test_the_backend_is_one_value(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """``--backend`` must replace the backend of every regression, and only one.

  A tabular backend reads exchangeable cases, not a series, so it must be
  refused before anything is fitted.
  """
  cfg = load_config(config)
  assert cfg.with_backend("tsicl").backend == "tsicl"
  with pytest.raises(ValueError, match="one-step forecaster"):
    replace(cfg, backend="tabpfn-quantiles")
  with pytest.raises(ValueError, match="one-step forecaster"):
    cli.main(["preflight", "--config", str(config), "--backend", "tabicl"])
  assert not calls


def test_a_short_warmup_is_refused_before_fitting(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Enough observations for a margin may still leave the second tree empty."""
  config.write_text(config.read_text().replace("2020-12-15", "2020-12-22"))
  with pytest.raises(ValueError, match="second-tree PITs"):
    cli.main(["preflight", "--config", str(config)])
  assert not calls


def test_an_added_recal_arm_is_the_arm_fitted_directly(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """The recal arm added to a finished cell must be the one a direct fit gives.

  Fitted from the stored PITs, it must equal
  :class:`RecalibratedIndependence` fitted on the copula data the mixtures
  saw, under their controls and covariates, and scored on the stored
  margins: an arm fitted on other inputs -- the raw PITs, the copula scores
  among its features, other controls -- or scored without the margins would
  differ. No margin may be fitted again, the five fitted arms' rows must not
  move, and the collected tables must carry the sixth arm into the paired
  summary.
  """
  out = _run(config, "--context-lengths", "8")
  cell = out / "cells" / "s000_L8"
  before = pd.read_parquet(cell / "log_scores.parquet")
  n = len(calls)
  _run(config, "--context-lengths", "8", "--add-arm", RECAL)
  # Three factors fitted once each; each margin's fit and quantiles are not.
  assert 0 < len(calls) - n < n
  cfg = load_config(config)
  series = load_series(cfg, Cell(0, 8))
  margins = fit_margins(series, "cpu", _timer())
  recal = RecalibratedIndependence(3, device="cpu").fit(
    torch.as_tensor(copula_data(margins.pits)),
    copula_controls(cfg, 8, "cpu"),
    x=torch.as_tensor(series.features()),
  )
  log = to_numpy(recal.fitted_logpdf())
  tests = np.flatnonzero(series.test)
  with np.load(cell / "logs.npz") as logs:
    np.testing.assert_allclose(logs[RECAL], log)
  added = pd.read_parquet(cell / "log_scores.parquet")
  pd.testing.assert_frame_equal(added.iloc[: len(before)], before)
  mine = added[added["arm"] == RECAL]
  np.testing.assert_allclose(
    mine["joint_nll"], joint_nll(log[tests], margins.logpdf[tests])
  )
  np.testing.assert_array_equal(mine["issue"], series.issue[tests])

  _run(config, "--context-lengths", "8", "--resume")
  scores = pd.read_parquet(out / "log_scores.parquet")
  assert set(scores["arm"]) == {*ARMS, RECAL}
  assert len(scores) == _N_TEST * (len(ARMS) + 1)
  paired = pd.read_parquet(out / "summary_paired.parquet")
  assert RECAL in set(paired.loc[paired["score"] == "joint_nll", "reference"])
  assert RECAL not in set(
    paired.loc[paired["score"] != "joint_nll", "reference"]
  )
  timing = pd.read_parquet(out / "timing.parquet")
  assert (timing["decomposition"] == RECAL).sum() == 1


def test_adding_an_arm_twice_fits_nothing(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """A cell that holds the recal arm must be left alone, its manifest too.

  An array task restarted over cells it finished would otherwise fit the arm
  again and write its rows twice, and a manifest rewritten by the add would
  change the signature a later ``--resume`` checks.
  """
  out = _run(config, "--context-lengths", "8")
  manifest = (out / "manifest.json").read_text()
  _run(config, "--context-lengths", "8", "--add-arm", RECAL)
  cell = out / "cells" / "s000_L8"
  scores = pd.read_parquet(cell / "log_scores.parquet")
  timing = pd.read_parquet(cell / "timing.parquet")
  n = len(calls)
  _run(config, "--context-lengths", "8", "--add-arm", RECAL)
  assert len(calls) == n
  pd.testing.assert_frame_equal(
    pd.read_parquet(cell / "log_scores.parquet"), scores
  )
  pd.testing.assert_frame_equal(
    pd.read_parquet(cell / "timing.parquet"), timing
  )
  assert (out / "manifest.json").read_text() == manifest


def test_an_arm_is_added_to_finished_cells_with_stored_pits(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """A finished cell without ``predictions.npz`` must be refused before fitting.

  Without the stored PITs the arm could only be fitted on margins fitted
  again, which on a GPU are not the margins the other arms were scored on;
  the refusal must come before any cell is fitted, so a run is not left
  with the arm in some cells and not others. An unfinished cell is the
  run's and is passed over, and a folder that is not a run is refused.
  """
  out = _run(config)
  (out / "cells" / "s000_L8" / "predictions.npz").unlink()
  n = len(calls)
  with pytest.raises(ValueError, match=r"predictions\.npz.*s000_L8"):
    _run(config, "--add-arm", RECAL)
  assert len(calls) == n
  assert not (
    pd.read_parquet(out / "cells" / "s000_L6" / "log_scores.parquet")["arm"]
    == RECAL
  ).any()
  (out / "cells" / "s000_L8" / "DONE").unlink()
  _run(config, "--add-arm", RECAL)
  assert len(calls) > n
  with pytest.raises(ValueError, match=r"manifest\.json"):
    _run(config, "--add-arm", RECAL, folder="elsewhere")


def _collect(
  config: Path, run: Path, *extra: str, folder: str = "selection"
) -> Path:
  out = config.parent / folder
  argv = ["collect", "--config", str(config), "--run", str(run)]
  assert cli.main([*argv, "--out", str(out), *extra]) == 0
  return out


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
  return {
    str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
    for p in folder.rglob("*")
    if p.is_file()
  }


def test_finished_cells_are_collected_into_another_folder(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """A run with one context length done must be summarized without touching it.

  The collect step of ``run`` needs every cell finished and writes into the
  run folder; a first read of A1 has one ``L`` done while the other still
  runs. The selection's finished cells must give the tables and the
  date-block summaries in a folder of their own, the unfinished cell
  listed and left out, and the run folder must not change by a byte.
  """
  del calls
  run = _run(config, "--context-lengths", "6")
  before = _snapshot(run)
  out = _collect(config, run, "--format", "parquet")
  assert _snapshot(run) == before
  selection = json.loads((out / "selection.json").read_text())
  assert selection["cells_read"] == ["s000_L6"]
  assert selection["cells_unfinished"] == ["s000_L8"]
  assert selection["recal"] == "absent"
  assert set(selection["arms"]) == set(ARMS)
  scores = pd.read_parquet(out / "log_scores.parquet")
  assert set(scores["context_length"]) == {6}
  cell = pd.read_parquet(run / "cells" / "s000_L6" / "log_scores.parquet")
  order = ["station", "context_length", "issue", "arm"]
  pd.testing.assert_frame_equal(
    scores.sort_values(order, ignore_index=True),
    cell.sort_values(order, ignore_index=True),
  )
  paired = pd.read_parquet(out / "summary_paired.parquet")
  assert set(paired.loc[paired["score"] == "joint_nll", "reference"]) == (
    set(ARMS) - {"vine-mixture"}
  )
  assert not (out / "summary_paired_recal.parquet").exists()
  with pytest.raises(ValueError, match="outside the run folder"):
    cli.main(
      ["collect", "--config", str(config), "--run", str(run)]
      + ["--out", str(run / "selection")]
    )


def test_a_collected_selection_pairs_with_recal_where_every_cell_holds_it(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Recal must enter a selection whole or not at all.

  Where every cell read holds it, the gains over it must be paired by case:
  each ``arm - recal``, and ``recal - independence``, per context length
  and per station. Where only some cells hold it, a paired summary would
  cover other cases for recal than for the other arms, so it must be left
  out of every table, with a warning, and the selection must say so.
  """
  del calls
  run = _run(config)
  _run(config, "--context-lengths", "6", "--add-arm", RECAL)
  out = _collect(config, run, "--context-lengths", "6")
  selection = json.loads((out / "selection.json").read_text())
  assert selection["recal"] == "included"
  assert selection["recal_cells"] == 1
  scores = pd.read_parquet(out / "log_scores.parquet")
  wide = scores.pivot(index="issue", columns="arm", values="joint_nll")
  paired = pd.read_parquet(out / "summary_paired_recal.parquet").set_index(
    ["minuend", "subtrahend"]
  )
  assert set(paired.index) == {
    *((arm, RECAL) for arm in ARMS if arm != "independence"),
    (RECAL, "independence"),
  }
  for row in paired.reset_index().to_dict("records"):
    diff = wide[str(row["minuend"])] - wide[str(row["subtrahend"])]
    assert row["mean"] == pytest.approx(diff.mean())
    assert row["low"] <= row["mean"] <= row["high"]
    assert row["n_cases"] == _N_TEST
  station = pd.read_parquet(out / "summary_station_recal.parquet")
  vine = station[station["minuend"] == "vine-mixture"]
  assert vine["diff"].to_numpy() == pytest.approx(
    [(wide["vine-mixture"] - wide[RECAL]).mean()]
  )

  out = _collect(config, run, folder="both")
  selection = json.loads((out / "selection.json").read_text())
  assert selection["recal"] == "left out"
  assert selection["recal_cells"] == 1
  scores = pd.read_parquet(out / "log_scores.parquet")
  assert set(scores["arm"]) == set(ARMS)
  assert set(scores["context_length"]) == {6, 8}
  assert not (out / "summary_paired_recal.parquet").exists()


def test_an_arm_added_to_csv_cells_is_collected(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """An arm added to a cell stored as CSV must write its issues as the cell does.

  A CSV table reads its issues back as text, and the arm's rows carry
  dates; written together, the arm's issues took a time of day the
  others lack, so its cases matched no margin and the collect refused.
  """
  del calls
  out = _run(config, "--context-lengths", "8", "--format", "csv")
  _run(config, "--context-lengths", "8", "--format", "csv", "--add-arm", RECAL)
  text = (out / "cells" / "s000_L8" / "log_scores.csv").read_text()
  assert "00:00:00" not in text
  _run(config, "--context-lengths", "8", "--format", "csv", "--resume")
  scores = pd.read_csv(out / "log_scores.csv")
  assert set(scores["arm"]) == {*ARMS, RECAL}
  assert scores.groupby("issue").size().eq(len(ARMS) + 1).all()
  paired = pd.read_csv(out / "summary_paired_recal.csv")
  assert len(paired) == len(ARMS)


def test_a_run_writes_the_pairs_and_tables_added_after_l365(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """The chain's pairs and the rescored tables must come with every run.

  Every row added after the L = 365 results must say so, whether its
  comparison was planned -- the chain mixture against independence and
  against its first member, whose intervals alone are new -- or its score
  is new, as the centered variogram score and the tables read from the
  stored draws; the vine mixture's rows, there before, must not. A
  rescored score that drifted from the stored one would mean the draws
  were matched to the wrong observations.
  """
  del calls
  out = _run(config, "--context-lengths", "6")
  paired = pd.read_parquet(out / "summary_paired.parquet")
  chain = paired[paired["primary"] == "chain-mixture"]
  against = chain[chain["reference"] == "independence"]
  assert set(chain["reference"]) == {"independence", "chain"}
  assert set(against["score"]) == {"joint_nll", *CHAIN_PAIRED, CENTERED}
  centered = paired[paired["score"] == CENTERED]
  assert centered["added_after_l365"].all()
  assert set(zip(centered["primary"], centered["reference"], strict=True)) == {
    ("vine-mixture", "chain-mixture"),
    ("vine-mixture", "independence"),
    ("chain-mixture", "independence"),
  }
  added = (paired["primary"] == "chain-mixture") | (paired["score"] == CENTERED)
  pd.testing.assert_series_equal(
    paired["added_after_l365"], added, check_names=False
  )
  for name in (
    "crps_margins",
    "same_margins",
    "checks",
    "variogram_pairs",
    "variogram_shares",
    "station_scores",
  ):
    table = pd.read_parquet(out / f"summary_added_after_l365_{name}.parquet")
    assert table["added_after_l365"].all()
  keys = ["station", "context_length", "issue", "arm"]
  rescored = pd.read_parquet(out / "rescored_draws.parquet")
  own = rescored[rescored["margins"] == "own"].merge(
    pd.read_parquet(out / "draw_scores.parquet"),
    on=keys,
    suffixes=("", "_stored"),
  )
  assert len(own) == _N_SCORED * len(SAMPLED)
  for column in ("energy", "variogram"):
    np.testing.assert_allclose(
      own[column], own[f"{column}_stored"], rtol=1e-5, atol=1e-6
    )
  assert rescored["added_after_l365"].all()
  counts = pd.read_parquet(out / "summary_case_counts.parquet")
  assert counts["added_after_l365"].all()
  overall = counts[counts["part"] == "overall"].iloc[0]
  assert (overall["test_days"], overall["scored_days"]) == (_N_TEST, _N_SCORED)


@pytest.mark.usefixtures("register_ar_forecaster")
def test_case_counts_read_saturation_from_the_published_data(
  config: Path,
) -> None:
  """Saturated days must be counted on the data, not on the capped series.

  The series moves every humidity of 100 to the cap, so counting 100 there
  finds none. The training, test and scored days must be the rows the
  scores use, and test days before row 2L, in the chain's warm-up, must
  be counted without being dropped.
  """
  cfg = load_config(config)
  station = load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  series = daily_series(station, cfg, 6)
  tests = np.flatnonzero(series.test)
  # The synthetic station starts 17 days before its first test day.
  assert tests[0] == 17
  counts = case_counts(cfg, [Cell(0, 6), Cell(0, 10)])
  rows = counts[counts["part"] == "station"].set_index("context_length")
  capped = series.y[:, MODELED.index(MODELED[1])] == HUMIDITY_CAP
  parts = {
    "training": np.flatnonzero(series.training_rows()),
    "test": tests,
    "scored": scored_issues(series),
  }
  for name, at in parts.items():
    assert rows.loc[6, f"{name}_days"] == len(at)
    assert rows.loc[6, f"{name}_rh100"] == capped[at].sum()
  assert sum(rows.loc[6, f"{n}_rh100"] for n in parts) > 0
  assert rows.loc[6, "test_days"] == _N_TEST
  assert rows.loc[6, "scored_days"] == _N_SCORED
  assert rows.loc[6, "test_chain_warmup"] == 0
  assert rows.loc[10, "test_chain_warmup"] == _N_TEST
  assert rows.loc[10, "scored_chain_warmup"] == _N_SCORED
  overall = counts[counts["part"] == "overall"].set_index("context_length")
  assert overall.loc[6, "stations"] == 1
  assert overall.loc[6, "scored_dates"] == _N_SCORED
  assert overall.loc[10, "test_chain_warmup_stations"] == 1
  assert overall.loc[6, "training_days_min"] == len(parts["training"])


def test_a1_margins_keep_their_pit_bins_beside_the_applications(
  config: Path, calls: list[tuple[int, int, int]], tmp_path: Path
) -> None:
  """The summary's margin table and the application's must both reach A1.

  The application writes a ``summary_margins`` of its own, without the PIT
  histogram, and passed through under the same name it replaced the
  summary's table, so ``a1_margins.csv`` lost its ten bins. Both must be
  written, the bins counting every test day of each variable.
  """
  del calls
  out = _run(config, "--context-lengths", "6")
  summary = tmp_path / "a1"
  assert summary_cli.main(["a1", "--in", str(out), "--out", str(summary)]) == 0
  margins = pd.read_csv(summary / "a1_margins.csv")
  bins = [f"pit_bin_{i}" for i in range(10)]
  assert set(bins) <= set(margins.columns)
  assert set(margins["variable"]) == set(MODELED)
  assert (margins[bins].sum(axis=1) == _N_TEST).all()
  application = pd.read_csv(summary / "a1_margins_application.csv")
  assert {"mean_pit", "ks"} <= set(application.columns)
  assert set(application["variable"]) == set(MODELED)
  np.testing.assert_allclose(
    application.sort_values("variable")["crps"],
    margins.sort_values("variable")["crps"],
  )


def test_the_members_table_counts_each_stations_structures(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Each station's members must be counted from its cell, as it was fitted.

  A1's vine mixture keeps distinct structures only, so a station may hold
  fewer than k; read from the configuration instead, every station would
  show k. At d = 3 and k = 3 the cell holds the three vines and three
  chain orders, and the table must say so, marked as added after L = 365.
  """
  del calls
  out = _run(config, "--context-lengths", "6")
  members = pd.read_parquet(out / "members.parquet")
  table = pd.read_parquet(out / "summary_added_after_l365_members.parquet")
  assert table["added_after_l365"].all()
  assert (table["k"] == 3).all()
  station = table[table["part"] == "station"].iloc[0]
  for decomposition in ("vine", "chain"):
    held = members.loc[members["decomposition"] == decomposition, "member"]
    assert station[f"{decomposition}_members"] == held.nunique() == 3
  overall = table[table["part"] == "overall"].iloc[0]
  assert overall["stations"] == 1
  assert overall["vine_members_possible"] == 3
  assert overall["vine_members_below_possible"] == 0


def test_a_station_with_fewer_structures_than_k_is_counted() -> None:
  """A station whose vine mixture holds two structures at k = 3 must show 2.

  The overall row must count it below k and give the least and most
  members; counting rows rather than distinct members would multiply each
  count by the test days.
  """
  rows = [
    {
      "station": station,
      "context_length": 365,
      "issue": issue,
      "decomposition": decomposition,
      "member": member,
    }
    for station, vines in ((5, 2), (7, 3))
    for issue in range(4)
    for decomposition, count in (("vine", vines), ("chain", 3))
    for member in range(count)
  ]
  table = summarize_members(pd.DataFrame(rows), 3, 3)
  stations = table[table["part"] == "station"].set_index("station")
  assert stations.loc[5, "vine_members"] == 2
  assert stations.loc[7, "vine_members"] == 3
  assert set(stations["chain_members"]) == {3}
  overall = table[table["part"] == "overall"].iloc[0]
  assert (overall["vine_members_min"], overall["vine_members_max"]) == (2, 3)
  assert overall["vine_members_below_possible"] == 1
  assert overall["chain_members_below_possible"] == 0
  assert table["added_after_l365"].all()


def _member_rows(counts: dict[int, tuple[int, int]]) -> pd.DataFrame:
  """``members`` rows: per station, its vine structures and chain orders."""
  return pd.DataFrame(
    [
      {
        "station": station,
        "context_length": 730,
        "issue": issue,
        "decomposition": decomposition,
        "member": member,
      }
      for station, (vines, chains) in counts.items()
      for issue in range(2)
      for decomposition, count in (("vine", vines), ("chain", chains))
      for member in range(count)
    ]
  )


def test_members_are_counted_against_what_a_station_can_hold() -> None:
  """At d = 3 and k = 5, a vine mixture holding 3 structures is full.

  Only three regular vines exist on three variables, while there are six
  chain orders, so A1's vine mixture holds at most 3 members and its chain
  mixture 5. Compared with k, every station would count as short of
  structures, and the stations whose draws missed a vine would not stand
  out.
  """
  table = summarize_members(_member_rows({3: (2, 5), 4: (3, 5)}), 5, 3)
  overall = table[table["part"] == "overall"].iloc[0]
  assert overall["vine_members_possible"] == 3
  assert overall["chain_members_possible"] == 5
  assert overall["vine_members_below_possible"] == 1
  assert overall["chain_members_below_possible"] == 0


def test_the_a1_check_lists_the_stations_short_of_structures(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """check.py must list the stations below the structures a station can hold.

  Compared with k = 5 at d = 3, it would list every station, since no
  vine mixture there can hold more than 3 structures.
  """
  table = summarize_members(_member_rows({3: (2, 5), 4: (3, 5)}), 5, 3)
  table.to_csv(tmp_path / "summary_added_after_l365_members.csv", index=False)
  script = Path(__file__).parents[2] / "scripts/paper/a1_additions/check.py"
  members = runpy.run_path(str(script))["_members"]
  members([tmp_path])
  printed = capsys.readouterr().out
  assert "1 below 3 (k = 5)" in printed
  assert "below 3: s003: 2" in printed


def _day(day: int) -> str:
  """Test day ``day`` of :func:`_log_rows`, as a CSV cell writes it."""
  return f"2021-01-{day + 1:02d}"


def _log_rows(
  saturated: dict[int, set[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Log scores of five arms at two stations, and their test days' humidity.

  Each arm's score is a fixed offset plus noise, and a saturated day adds
  10 to the vine mixture alone, so a pair that kept it would move.
  """
  rng = np.random.default_rng(11)
  arms = {
    "vine-mixture": 0.0,
    "chain-mixture": 0.1,
    "chain": 0.3,
    "independence": 0.5,
    RECAL: 0.4,
  }
  rows, days = [], []
  for station in (0, 1):
    for day in range(6):
      issue = _day(day)
      wet = day in saturated[station]
      days.append(
        {
          "station": station,
          "context_length": 365,
          "issue": np.datetime64(issue),
          "relative_humidity": 100.0 if wet else 80.0,
          "saturated": wet,
        }
      )
      for arm, shift in arms.items():
        value = 1.0 + shift + 0.1 * rng.standard_normal()
        if wet and arm == "vine-mixture":
          value += 10.0
        rows.append(
          {
            "station": station,
            "context_length": 365,
            # A CSV cell reads its issues back as text.
            "issue": issue,
            "arm": arm,
            "joint_nll": value,
          }
        )
  return pd.DataFrame(rows), pd.DataFrame(days)


def test_the_log_score_without_saturated_days_pairs_the_rest() -> None:
  """The RH < 100 rows must repeat the main log-score rows on the other days.

  Each pair of ``summary_paired`` and ``summary_paired_recal`` on the log
  score must come back, its mean the equal-station mean over the days
  left, so a saturated day's score never enters; and a test issue with no
  humidity must be refused rather than dropped or kept unread.
  """
  saturated = {0: {1}, 1: {2, 4}}
  log_scores, humidity = _log_rows(saturated)
  table = summarize_unsaturated(log_scores, humidity)[UNSATURATED]
  assert table["added_after_l365"].all()
  assert set(table["n_cases"]) == {9}
  assert set(table["n_cases_all"]) == {12}
  paired = table[table["mirrors"] == "paired"]
  assert set(zip(paired["primary"], paired["reference"], strict=True)) == {
    *(("vine-mixture", arm) for arm in ("chain-mixture", "chain")),
    ("vine-mixture", "independence"),
    ("vine-mixture", RECAL),
    ("chain-mixture", "independence"),
    ("chain-mixture", "chain"),
  }
  recal = table[table["mirrors"] == "paired_recal"]
  assert set(zip(recal["primary"], recal["reference"], strict=True)) == {
    *((arm, RECAL) for arm in ("vine-mixture", "chain-mixture", "chain")),
    (RECAL, "independence"),
  }
  wide = log_scores.pivot_table(
    index=["station", "issue"], columns="arm", values="joint_nll"
  )
  wet_days = {(s, _day(d)) for s, days in saturated.items() for d in days}
  wet = np.array([key in wet_days for key in wide.index])
  for row in table.to_dict("records"):
    diff = (wide[row["primary"]] - wide[row["reference"]])[~wet]
    expected = diff.groupby(level="station").mean().mean()
    assert row["primary_minus_reference"] == pytest.approx(expected)
    assert row["low"] <= row["primary_minus_reference"] <= row["high"]
  assert (table["primary_minus_reference"].abs() < 1.0).all()
  with pytest.raises(ValueError, match="humidity must hold every test issue"):
    summarize_unsaturated(log_scores, humidity.iloc[1:])


def _saturate_january_2(config: Path) -> None:
  """Saturate the humidity verified on 2 January, at every lead.

  The synthetic test days are none saturated.
  """
  path = config.parent / "y.nc"
  with xr.open_dataset(path, engine="h5netcdf") as reader:
    y = reader.load()
  valid = y["forecast_reference_time"].values + y["t"].values.astype(
    "timedelta64[h]"
  )
  day = valid.astype("datetime64[D]") == np.datetime64("2021-01-02")
  y[MODELED[1]].values[day] = 100.0
  y.to_netcdf(path, engine="h5netcdf")


def test_the_run_reads_saturated_test_days_as_the_case_counts_do(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """The days left out of the RH < 100 log score are the saturated ones.

  They must be the test days ``summary_case_counts`` counts at RH = 100,
  read from the published data, and a run stored as CSV, whose issues
  come back as text, must match them to its log scores rather than refuse
  or match none.
  """
  del calls
  _saturate_january_2(config)
  out = _run(config, "--format", "csv")
  cfg = load_config(config)
  cells = [Cell(0, 6), Cell(0, 8)]
  humidity = humidity_on_test_days(cfg, cells)
  counts = case_counts(cfg, cells)
  overall = counts[counts["part"] == "overall"].set_index("context_length")
  wet = humidity.groupby("context_length")["saturated"].sum()
  assert wet.to_dict() == overall["test_rh100"].to_dict() == {6: 1, 8: 1}
  assert (humidity["relative_humidity"] <= 100.0).all()
  table = pd.read_csv(out / f"{UNSATURATED}.csv")
  assert table["added_after_l365"].all()
  assert set(table["context_length"]) == {6, 8}
  left_out = (table["n_cases_all"] - table["n_cases"]).groupby(
    table["context_length"]
  )
  assert left_out.max().to_dict() == wet.to_dict()
  assert (table["n_cases_all"] == _N_TEST).all()


def test_the_chain_mixture_is_paired_with_its_first_member(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """The chain mixture must be set against its first order, as the vine is.

  Without the interval, what the mixture adds over one chain had a point
  estimate for the vine alone; the row must be the case-paired difference
  of the two arms' log scores, at every context length.
  """
  del calls
  out = _run(config)
  scores = pd.read_parquet(out / "log_scores.parquet")
  paired = pd.read_parquet(out / "summary_paired.parquet")
  rows = paired[
    (paired["primary"] == "chain-mixture") & (paired["reference"] == "chain")
  ].set_index("context_length")
  assert set(rows.index) == {6, 8}
  assert set(rows["score"]) == {"joint_nll"}
  for length in (6, 8):
    wide = scores[scores["context_length"] == length].pivot(
      index="issue", columns="arm", values="joint_nll"
    )
    diff = wide["chain-mixture"] - wide["chain"]
    assert rows.loc[length, "primary_minus_reference"] == pytest.approx(
      diff.mean()
    )
    assert rows.loc[length, "n_cases"] == _N_TEST


def test_the_centered_variogram_score_has_levels_in_both_tables(
  config: Path, calls: list[tuple[int, int, int]], tmp_path: Path
) -> None:
  """The centered score must come with its levels, not its differences alone.

  Table A1-a and ``summary_scores`` average the cells' draw scores, which
  hold only the uncentered variogram score, so the main table would have
  had centered differences and no centered level. Both must hold it for
  the three drawn arms, from the stored draws, marked as added after the
  results at L = 365.
  """
  del calls
  out = _run(config, "--context-lengths", "6")
  rescored = pd.read_parquet(out / "rescored_draws.parquet")
  own = rescored[rescored["margins"] == "own"]
  expected = own.groupby("arm")[CENTERED].mean()
  scores = pd.read_parquet(out / "summary_scores.parquet").set_index("arm")
  assert (scores["added_after_l365_scores"] == CENTERED).all()
  for arm in ARMS:
    if arm in SAMPLED:
      assert scores.loc[arm, CENTERED] == pytest.approx(expected[arm])
    else:
      assert np.isnan(scores.loc[arm, CENTERED])
  summary = tmp_path / "a1"
  assert summary_cli.main(["a1", "--in", str(out), "--out", str(summary)]) == 0
  # The run's context lengths are not the main table's, so every entry is
  # in the supplement.
  table = pd.read_csv(summary / "table_a1a_supplement.csv")
  # A blank entry, an arm or score added after L = 365, holds no value.
  table = table[table["units"] > 0]
  centered = table[table["score"] == CENTERED].set_index("arm")
  assert set(centered.index) == set(SAMPLED)
  assert centered["added_after_l365"].all()
  assert not table.loc[table["score"] != CENTERED, "added_after_l365"].any()
  for arm in SAMPLED:
    assert centered.loc[arm, "mean"] == pytest.approx(expected[arm])
  assert centered.loc["vine-mixture", "diff_mean"] == pytest.approx(0.0)


def test_no_a1_table_reads_the_averaged_vine_as_the_vine(
  config: Path, calls: list[tuple[int, int, int]], tmp_path: Path
) -> None:
  """One row is one density: ``vine-mixture`` and ``vine`` are the
  one-direction vines, the density the draws follow. Summarized without the
  one-direction pass, the cells' and the run's own tables hold the averaged
  vine's log score under the vine's name; read as they are, every table
  pairing with the vine mixture would rank the averaged density. The
  averaged log scores must come under ``*-averaged`` everywhere, the vine's
  own log score blank and marked not computed, and the vine mixture's draw
  scores kept."""
  del calls
  out = _run(config)
  stored = pd.read_parquet(out / "log_scores.parquet")
  averaged = stored.groupby(["context_length", "arm"])["joint_nll"].mean()
  summary = tmp_path / "a1"
  assert summary_cli.main(["a1", "--in", str(out), "--out", str(summary)]) == 0
  vines = {"vine-mixture", "vine"}
  # The supplement repeats the main table's rows, so it holds every entry.
  table = pd.read_csv(summary / "table_a1a_supplement.csv")
  logs = table[table["score"] == "joint_nll"]
  vine = logs[logs["arm"].isin(vines)]
  assert len(vine) == 2 * 3  # both arms at L = 6, 8 and the main L
  assert vine["mean"].isna().all()
  assert set(vine["note"]) == {"not computed"}
  for (length, arm), mean in averaged.items():
    if arm in vines:
      row = logs[
        (logs["arm"] == f"{arm}-averaged") & (logs["context_length"] == length)
      ]
      assert row["mean"].to_numpy() == pytest.approx([mean])
      assert not row["ranked"].astype(bool).any()
  drawn = table[(table["arm"] == "vine-mixture") & (table["score"] == "energy")]
  assert drawn["mean"].notna().sum() == 2
  paired = pd.read_csv(summary / "a1_paired.csv")
  nll = paired[paired["score"] == "joint_nll"]
  assert not (set(nll["primary"]) | set(nll["reference"])) & vines
  assert "vine-mixture-averaged" in set(nll["primary"])
  assert "vine-mixture" in set(
    paired.loc[paired["score"] == "energy", "primary"]
  )
  scores = pd.read_csv(summary / "a1_scores.csv")
  assert scores.loc[scores["arm"].isin(vines), "joint_nll"].isna().all()
  figure = pd.read_csv(summary / "figure_a1b.csv")
  assert figure["vine-mixture"].isna().all()


def _ready(config: Path, run: Path) -> int:
  return cli.main(["ready", "--config", str(config), "--run", str(run)])


def _complete(config: Path, run: Path, folder: str) -> Path:
  out = config.parent / folder
  argv = ["collect", "--config", str(config), "--run", str(run)]
  status = cli.main([*argv, "--out", str(out), "--require-complete"])
  assert status == 1
  return out


def test_a_summary_with_an_unfinished_cell_is_refused(
  config: Path,
  calls: list[tuple[int, int, int]],
  capsys: pytest.CaptureFixture[str],
) -> None:
  """A run with a cell still pending must be refused before any score.

  ``collect`` leaves an unfinished cell out and carries on, so a final
  summary started too early would be computed on part of the stations
  and read as complete. The check and the complete collect must both
  refuse, the check giving its counts per context length.
  """
  del calls
  run = _run(config, "--context-lengths", "6")
  _run(config, "--context-lengths", "6", "--add-arm", RECAL)
  capsys.readouterr()
  assert _ready(config, run) == 1
  printed = capsys.readouterr()
  assert "L = 6: 1 of 1 cells finished, 1 of them holding recal" in (
    printed.out
  )
  assert "L = 8: 0 of 1 cells finished" in printed.out
  assert "got 1 of 2 cells ready" in printed.err
  out = _complete(config, run, "partial")
  assert not out.exists()


def test_a_summary_with_recal_missing_in_one_cell_is_refused(
  config: Path,
  calls: list[tuple[int, int, int]],
  capsys: pytest.CaptureFixture[str],
) -> None:
  """A run whose recal arm is in some cells only must be refused.

  ``collect`` drops recal from every cell with a warning when one lacks
  it, so the summary would lose the recal comparison without failing.
  Both the check and the complete collect must refuse; once every cell
  holds it, the check must pass.
  """
  del calls
  run = _run(config)
  _run(config, "--context-lengths", "6", "--add-arm", RECAL)
  capsys.readouterr()
  assert _ready(config, run) == 1
  printed = capsys.readouterr()
  assert "L = 8: 1 of 1 cells finished, 0 of them holding recal" in (
    printed.out
  )
  out = _complete(config, run, "no-recal")
  assert not out.exists()
  _run(config, "--context-lengths", "8", "--add-arm", RECAL)
  assert _ready(config, run) == 0


# The constant copulas, added to finished cells from their stored arrays.


def _constant(config: Path, run: Path, *extra: str) -> Path:
  out = config.parent / "constant"
  argv = ["constant", "--config", str(config), "--run", str(run)]
  assert cli.main([*argv, "--out", str(out), *extra]) == 0
  return out


def test_the_rebuilt_read_out_is_the_margins_quantile_function(
  fitted: tuple[DailySeries, Margins, dict[str, RosenblattMixture]],
) -> None:
  """The table rebuilt from the stored quantiles must invert as the margin.

  The constant copulas' draws go through it in place of the fitted margins,
  which the cells did not keep; a table that interpolated the stored
  levels, or smoothed or floored the stored knots again, would give the
  constant arms other margins than the arms they are compared with, tails
  first.
  """
  series, margins, _ = fitted
  rows = scored_issues(series)
  tests = np.flatnonzero(series.test)
  rng = np.random.default_rng(5)
  uniforms = rng.uniform(1e-7, 1.0 - 1e-7, size=(len(rows), 9, 3))
  uniforms[:, 0] = [1e-7, 0.5, 1.0 - 1e-7]
  uniforms[:, 1] = [0.03, 0.1, 0.9]
  knots = app_constant.knot_levels(series.cfg, series.context_length)
  rebuilt = app_constant.margin_quantiles(
    margins.quantiles[np.searchsorted(tests, rows)], knots
  )
  expected = inverse_margins(series, margins, uniforms, rows, "cpu")[..., :3]
  np.testing.assert_allclose(rebuilt.icdf(uniforms), expected, rtol=1e-9)


def test_a_stored_knot_beyond_the_margins_clip_is_rebuilt_where_it_is() -> None:
  """A stored knot between the margin's ``eps`` and 1 must not be moved.

  The margin clips at ``eps`` before it smooths and floors its knots, so a
  floored knot may lie closer to an end than ``eps``: A1's station 94 at
  ``L = 365`` stores relative humidity 99.99990% at the 0.9 knot. A rebuild
  that clipped the stored knots at ``eps`` again would move that knot and
  every quantile interpolated from it, and the check against the stored
  quantiles would refuse the cell.
  """
  knots = np.arange(1, 10) / 10.0
  levels = torch.as_tensor(knots, dtype=torch.float64)
  probit = stats.norm.ppf(knots)
  by_variable = [
    10.0 + 3.0 * probit,
    100.0
    * np.array(
      [0.85, 0.95, 0.98, 0.994, 0.998, 0.9994, 0.99987, 0.99998, 0.99999904]
    ),
    950.0 + 5.0 * probit,
  ]
  assert by_variable[1][-1] / MARGINS[1].scale > 1.0 - MARGINS[1].eps
  stored = np.empty((1, len(LEVELS), len(MARGINS)))
  for j, (spec, values) in enumerate(zip(MARGINS, by_variable, strict=True)):
    transform = resolve_transform(spec.transform)
    table = QuantileTable(
      transform.forward(torch.as_tensor(values[None, :] / spec.scale)),
      limit=spec.quantile_table_config.normal_limit,
      levels=levels,
      transform=transform,
      eps=spec.eps,
      smoothing=0.0,
      min_slope=0.0,
    )
    stored[0, :, j] = (
      table.icdf(torch.as_tensor(LEVELS[None, :])).numpy()[0] * spec.scale
    )
  rebuilt = app_constant.margin_quantiles(stored, knots)
  grid = np.broadcast_to(LEVELS[None, :, None], stored.shape)
  np.testing.assert_allclose(
    rebuilt.icdf(grid),
    stored,
    rtol=0.0,
    atol=app_constant.QUANTILE_TOLERANCE,
  )


def test_the_read_out_check_reads_no_score_and_names_a_failing_cell(
  config: Path,
  calls: list[tuple[int, int, int]],
  capsys: pytest.CaptureFixture[str],
) -> None:
  """``constant --check-only`` must catch a broken read-out before any score.

  The final job runs it first, so that a cell the constant stage would
  refuse stops the job before anything is written, and before any score
  is read: the run folder must not change, nothing may be printed but the
  counts and the gaps, and a cell whose stored quantiles no longer match
  their knots must be named and fail the job.
  """
  del calls
  run = _run(config)
  before = _snapshot(run)
  argv = ["constant", "--config", str(config), "--run", str(run)]
  assert cli.main([*argv, "--check-only"]) == 0
  printed = capsys.readouterr().out
  assert "L = 6: 1 of 1 cells pass" in printed
  assert "L = 8: 1 of 1 cells pass" in printed
  assert "joint_nll" not in printed
  assert _snapshot(run) == before
  assert not (config.parent / "constant").exists()
  path = run / "cells" / "s000_L8" / "predictions.npz"
  with np.load(path) as stored:
    arrays = dict(stored)
  arrays["quantiles"][0, len(LEVELS) // 2, 0] += 0.01
  np.savez(path, **arrays)
  assert cli.main([*argv, "--check-only"]) == 1
  printed = capsys.readouterr()
  assert "L = 8: 0 of 1 cells pass" in printed.out
  assert "s000_L8" in printed.err
  assert cli.main(argv) == 2


def test_the_constant_copulas_training_days_are_not_the_case_counts(
  config: Path,
  calls: list[tuple[int, int, int]],
  tmp_path: Path,
  capsys: pytest.CaptureFixture[str],
) -> None:
  """The constant copulas' training count must not read as the case counts'.

  They are fitted to the training days with pseudo-observations, fewer than
  the training days the case counts report, since a station's first days
  have no forecast and so no PIT. Under one name, either number could be
  cited for the other, as the paper's days per station.
  """
  del calls
  run = _run(config)
  out = _constant(config, run, "--require-complete")
  cfg = load_config(config)
  checks = pd.read_parquet(out / "constant_checks.parquet")
  summary = pd.read_parquet(
    out / "summary_added_after_l365_constant_checks.parquet"
  )
  assert "training_days" not in {*checks.columns, *summary.columns}
  counts = case_counts(cfg, [Cell(0, 6), Cell(0, 8)])
  training = counts[counts["part"] == "station"].set_index("context_length")
  for row in checks.to_dict("records"):
    length = int(row["context_length"])
    series = load_series(cfg, Cell(0, length))
    with np.load(run / "cells" / f"s000_L{length}" / "predictions.npz") as a:
      finite = np.isfinite(a["pits"]).all(axis=1)
    rows = series.training_rows()
    with_pits = int((rows & finite).sum())
    assert row["training_days_with_pseudo_obs"] == with_pits
    assert with_pits < training.loc[length, "training_days"] == rows.sum()
  fitted = summary.set_index("context_length")["training_days_with_pseudo_obs"]
  per_cell = checks.groupby("context_length")["training_days_with_pseudo_obs"]
  assert fitted.to_dict() == per_cell.sum().to_dict()
  counts.to_csv(tmp_path / "summary_case_counts.csv", index=False)
  script = Path(__file__).parents[2] / "scripts/paper/a1_additions/check.py"
  runpy.run_path(str(script))["_counts"]([tmp_path, out])
  printed = capsys.readouterr().out
  for length in (6, 8):
    missing = int(training.loc[length, "training_days"] - fitted[length])
    assert f"L={length} training_days (training days)" in printed
    assert f"L={length} training_days_with_pseudo_obs" in printed
    assert f"{missing:,} ({missing:g} per station)" in printed


def test_the_constant_copulas_are_added_to_finished_cells(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """The constant arms must be scored as the others, outside the run folder.

  Their log score is the copula at the stored PITs plus the stored margins'
  log densities; their tables carry the criterion, ``L`` and the mark of a
  table added after the L = 365 results, and the run folder must not
  change by a byte.
  """
  del calls
  run = _run(config)
  before = _snapshot(run)
  out = _constant(config, run, "--require-complete", "--criterion", "bic")
  assert _snapshot(run) == before
  record = json.loads((out / "constant.json").read_text())
  assert record["criterion"] == "bic"
  checks = pd.read_parquet(out / "constant_checks.parquet")
  assert len(checks) == 2
  assert (checks["quantile_max_rel_diff"] <= 1e-9).all()
  assert (checks["independence_draw_max_excess"] <= 0.0).all()
  broken = [
    f"{count}_{arm}"
    for count in ("floor", "nonfinite_train", "floor_train")
    for arm in ("constant-vine", "constant-tll-vine")
  ]
  assert (checks[broken] == 0).all().all()
  pairs = pd.read_parquet(out / "constant_pairs.parquet")
  assert set(pairs["arm"]) == {"constant-vine", "constant-tll-vine"}
  assert set(pairs["context_length"]) == {6, 8}
  parametric = pd.read_csv(out / "constant_pairs_parametric.csv")
  assert list(parametric.columns) == ["family", "rotation", "p1", "p2", "p3"]
  logs = pd.read_parquet(out / "constant_log_scores.parquet")
  names = {"constant-vine", "constant-gaussian", "constant-tll-vine"}
  assert set(logs["arm"]) == names
  assert len(logs) == 2 * _N_TEST * len(names)
  for length, group in logs.groupby("context_length"):
    with np.load(run / "cells" / f"s000_L{length}" / "predictions.npz") as a:
      margin = a["logpdf"][a["test"]].sum(axis=1)
    for _, arm in group.groupby("arm"):
      np.testing.assert_allclose(
        arm["joint_nll"], -(arm["copula_logpdf"].to_numpy() + margin)
      )
  draws = pd.read_parquet(out / "constant_draw_scores.parquet")
  sampled = {"constant-vine", "constant-gaussian", *SAMPLED}
  for margins in ("own", "independence"):
    rows = draws[draws["margins"] == margins]
    assert set(rows["arm"]) == sampled
    assert rows.groupby("arm").size().eq(2 * _N_SCORED).all()
  paired = pd.read_parquet(
    out / "summary_added_after_l365_constant_paired.parquet"
  )
  assert paired["added_after_l365"].all()
  assert set(paired["context_length"]) == {6, 8}
  main = paired[paired["subtrahend"] == "chain-mixture"]
  assert set(main["minuend"]) == names
  assert {"joint_nll", "energy", CENTERED} <= set(main["score"])
  for name in ("station_scores", "checks"):
    table = pd.read_parquet(
      out / f"summary_added_after_l365_constant_{name}.parquet"
    )
    assert table["added_after_l365"].all()


def test_the_constant_draws_come_from_the_common_random_numbers(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """A constant arm's draws must be the shared uniforms through its sampler.

  Draws from fresh random numbers, or from the uniforms of another day,
  would compare the constant copula with the other arms on other scenarios,
  and the paired differences would carry the sampling noise the shared
  numbers remove.
  """
  del calls
  run = _run(config, "--context-lengths", "8")
  cfg = load_config(config)
  cell = Cell(0, 8)
  series = load_series(cfg, cell)
  knots = app_constant.knot_levels(cfg, 8)
  done = app_constant.constant_cell(
    cfg, cell, run / "cells" / cell.key, "parquet", criterion="bic", knots=knots
  )
  with np.load(run / "cells" / cell.key / "predictions.npz") as stored:
    pits, quantiles = stored["pits"], stored["quantiles"]
  rows = scored_issues(series)
  tests = np.flatnonzero(series.test)
  train = copula_data(pits)[series.training_rows()]
  _, levels = common_uniforms(series, rows)
  n, m, d = levels.shape
  copula = GaussianCopula.from_data(train)
  uniforms = copula.inverse_rosenblatt(levels.reshape(-1, d)).reshape(n, m, d)
  measured = app_constant.margin_quantiles(
    quantiles[np.searchsorted(tests, rows)], knots
  ).icdf(uniforms)
  full = np.concatenate([measured, derive(measured, MODELED, DERIVED)], -1)
  scale = np.nanstd(series.y[series.training_rows()], axis=0)
  expected = score_draws(series.y[rows], full, scale)
  got = done.draw_scores[
    (done.draw_scores["arm"] == "constant-gaussian")
    & (done.draw_scores["margins"] == "own")
  ]
  for column in ("energy", "variogram", crps_column(DERIVED[0])):
    np.testing.assert_allclose(got[column], expected[column], rtol=1e-12)
  again = app_constant.constant_cell(
    cfg, cell, run / "cells" / cell.key, "parquet", criterion="bic", knots=knots
  )
  pd.testing.assert_frame_equal(again.draw_scores, done.draw_scores)


@pytest.mark.parametrize("broken", ["quantiles", "independence"])
def test_a_failed_check_stops_the_constant_stage(
  config: Path, calls: list[tuple[int, int, int]], broken: str
) -> None:
  """A rebuilt read-out that misses a stored value must refuse the cell.

  Either check failing means the constant arms' margins are not the cell's,
  and their draw scores would be compared with the other arms' on other
  margins; nothing may be scored.
  """
  del calls
  run = _run(config, "--context-lengths", "8")
  cfg = load_config(config)
  cell = Cell(0, 8)
  folder = run / "cells" / cell.key
  if broken == "quantiles":
    with np.load(folder / "predictions.npz") as stored:
      arrays = dict(stored)
    arrays["quantiles"][0, 50, 0] += 0.5
    np.savez(folder / "predictions.npz", **arrays)
    match = "stored quantiles"
  else:
    with np.load(folder / "draws.npz") as stored:
      arrays = dict(stored)
    arrays[INDEPENDENCE_ARM][0, 0, 1] += 1.0
    np.savez(folder / "draws.npz", **arrays)
    match = "stored draws"
  knots = app_constant.knot_levels(cfg, 8)
  with pytest.raises(ValueError, match=match):
    app_constant.constant_cell(
      cfg, cell, folder, "parquet", criterion="bic", knots=knots
    )


def test_wrong_knots_fail_the_check_against_the_stored_quantiles(
  config: Path, calls: list[tuple[int, int, int]]
) -> None:
  """Knot levels given by hand must be refused when they are not the read-out's.

  ``--knots`` stands in for the backend's own levels where its package is
  missing; a wrong list would rebuild other margins, and only the check
  against the stored quantiles stands between it and the scores.
  """
  del calls
  run = _run(config, "--context-lengths", "8")
  out = config.parent / "constant"
  argv = ["constant", "--config", str(config), "--run", str(run)]
  with pytest.raises(ValueError, match="stored quantiles"):
    cli.main([*argv, "--out", str(out), "--knots", "0.1", "0.5", "0.9"])
  assert not out.exists()


def test_a_cells_samplers_are_the_constant_stages_copulas(
  config: Path,
  calls: list[tuple[int, int, int]],
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The samplers of a cell must be fitted as the constant stage fits them.

  The figure of Kendall's tau draws the constant copulas from its cell's
  folder alone; fitted on other rows, or on other structures, its constant
  panel would show copulas other than the ones the tables score.
  """
  del calls
  run = _run(config, "--context-lengths", "8")
  cfg = load_config(config)
  cell = Cell(0, 8)
  folder = run / "cells" / cell.key
  with pytest.raises(ValueError, match=app_constant.CONFIG_VARIABLE):
    app_constant.constant_samplers_at(folder)
  monkeypatch.setenv(app_constant.CONFIG_VARIABLE, str(config))
  samplers = app_constant.constant_samplers_at(folder)
  series = load_series(cfg, cell)
  with np.load(folder / "predictions.npz") as stored:
    train = copula_data(stored["pits"])[series.training_rows()]
  vine = samplers["constant-vine"].copulas
  np.testing.assert_allclose(
    vine.gaussian.correlation, GaussianCopula.from_data(train).correlation
  )
  structures = app_constant.vine_structures(cfg, cell, train)
  assert [str(m.structure.matrix.tolist()) for m in vine.members] == [
    str(s.matrix.tolist()) for s in structures
  ]
  assert samplers["constant-gaussian"].n_uniforms == 3
