"""The confirmation run: later test days with the stored run's fits."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import registry
from npcc.core.margin import MarginOptions
from npcc.experiments.application import cli, confirmation, seal
from npcc.experiments.application import corrected as app_corrected
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import knot_levels
from npcc.experiments.application.data import (
  CaseSelection,
  load_station,
  write_synthetic,
)
from npcc.experiments.application.forecast import fit_margins
from npcc.experiments.application.runner import application_cells, load_series
from npcc.experiments.application.scores import Bootstrap, date_block_counts
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  VINE_ARM,
  CorrectedSettings,
)
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.tau_figure import panel_a1_corrected
from tests.conftest import (
  TABPFN_TARGET,
  FakeTabPFNRegressor,
  LinearGaussianBackend,
)

from .test_application import _WeatherAR

if TYPE_CHECKING:
  from collections.abc import Iterator

  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.series import DailySeries

ROOT = Path(__file__).resolve().parents[2]
S1_CONFIG = ROOT / "configs" / "study_s1.toml"
CPU = torch.device("cpu")
pytestmark = pytest.mark.usefixtures(
  "register_linear_gaussian_backend", "ar_backend"
)

_CONFIG = """[application]
backend = "ar-forecaster"
data_dir = "{root}"
stations = [0]
verify = false
train = [2020-10-01, 2020-12-31]
{periods}
context_lengths = [8]
feature_transform = "identity"
min_history = 3
past_observations = false
k = 3
device = "cpu"
batch_size = 16
n_draws = 6
draw_stride = 2
save_draws = true
"""
#: The stored run's test period.
_STORED = "test = [2021-01-01, 2021-01-20]"
#: A confirmation inside it: the first ten days as history, the rest tested.
_CONFIRM = "history = [2021-01-01, 2021-01-10]\ntest = [2021-01-11, 2021-01-20]"
#: The same test days with nothing loaded between the periods.
_NO_HISTORY = "test = [2021-01-11, 2021-01-20]"
#: A confirmation on sealed days.
_SEALED = "history = [2021-01-01, 2021-12-31]\ntest = [2022-01-01, 2022-01-20]"


def _register_ar() -> None:
  registry.register_backend(
    "ar-forecaster",
    _WeatherAR,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )


@pytest.fixture
def ar_backend() -> Iterator[None]:
  """Register the margins' learner."""
  _register_ar()
  try:
    yield
  finally:
    registry._REGISTRY.pop("ar-forecaster", None)


def _config(root: Path, name: str, periods: str) -> Path:
  path = root / f"{name}.toml"
  path.write_text(_CONFIG.format(root=root, periods=periods))
  return path


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """A finished one-cell run on 20 test days, and its data folder."""
  root = tmp_path_factory.mktemp("confirm")
  write_synthetic(
    root,
    n_stations=1,
    start=dt.date(2020, 10, 1),
    end=dt.date(2022, 1, 31),
    measured=True,
  )
  config = _config(root, "stored", _STORED)
  had = "ar-forecaster" in registry._REGISTRY
  _register_ar()
  try:
    argv = ["run", "--config", str(config), "--out", str(root / "run")]
    assert cli.main(argv) == 0
  finally:
    if not had:
      registry._REGISTRY.pop("ar-forecaster", None)
  return root


@pytest.fixture(scope="module")
def confirmed(stored: Path) -> Path:
  """The confirmation margins of the stored cell, on its last ten days."""
  config = _config(stored, "confirm", _CONFIRM)
  had = "ar-forecaster" in registry._REGISTRY
  _register_ar()
  try:
    argv = [
      "margins",
      "--config",
      str(config),
      "--stored",
      str(stored / "run"),
      "--device",
      "cpu",
      "--out",
      str(stored / "margins"),
    ]
    assert confirmation.main(argv) == 0
  finally:
    if not had:
      registry._REGISTRY.pop("ar-forecaster", None)
  return stored


def _series(
  root: Path, name: str, periods: str
) -> tuple[ApplicationConfig, DailySeries]:
  cfg = load_config(_config(root, name, periods))
  return cfg, load_series(cfg, application_cells(cfg)[0])


def test_history_rows_never_enter_a_training_sample(stored: Path) -> None:
  """A history day must be in no training sample, and the sample unchanged.

  History days lie before the test period and are observed, so a training
  mask of "observed and before the first test issue" would take them in,
  and every fit of the confirmation run would differ from the stored one.
  """
  _, before = _series(stored, "stored", _STORED)
  _, after = _series(stored, "confirm", _CONFIRM)
  n = len(before.issue)
  assert np.array_equal(after.issue[:n], before.issue)
  history = (after.issue >= np.datetime64("2021-01-01")) & ~after.test
  assert after.observed[history].sum() > 0
  assert not (after.training_rows() & history).any()
  assert np.array_equal(after.training_rows()[:n], before.training_rows())
  assert not after.training_rows()[n:].any()


def test_a_test_days_window_holds_the_history(stored: Path) -> None:
  """A test day's margin must read the history days in its window.

  Without the history loaded, the days between the periods are gaps: the
  first test days' windows hold no observation and are refused, and the
  others read fewer observations than the stored run did at the same day.
  With it, each test day's margin is the stored run's at that day.
  """
  _, full = _series(stored, "stored", _STORED)
  _, conf = _series(stored, "confirm", _CONFIRM)
  timer = StepTimer(CPU, {})
  ref = fit_margins(full, "cpu", timer)
  got = fit_margins(conf, "cpu", timer, test_only=True)
  rows = np.flatnonzero(conf.test)
  stored_rows = np.searchsorted(full.issue, conf.issue[rows])
  np.testing.assert_allclose(got.pits[rows], ref.pits[stored_rows], rtol=1e-12)
  np.testing.assert_allclose(
    got.logpdf[rows], ref.logpdf[stored_rows], rtol=1e-12
  )
  with pytest.raises(ValueError, match="verified marginal PITs"):
    _series(stored, "bare", _NO_HISTORY)


def test_test_only_margins_read_the_test_rows_alone(stored: Path) -> None:
  """Test-only margins must equal the full ones at the test rows, NaN else.

  The confirmation run reuses the stored training PITs; a test-only read
  that gave other values at the test rows, or left a training row filled,
  would mix two different margins.
  """
  _, series = _series(stored, "stored", _STORED)
  timer = StepTimer(CPU, {})
  full = fit_margins(series, "cpu", timer)
  part = fit_margins(series, "cpu", timer, test_only=True)
  tests = series.test
  np.testing.assert_allclose(part.pits[tests], full.pits[tests], rtol=1e-12)
  np.testing.assert_allclose(part.quantiles, full.quantiles, rtol=1e-12)
  assert np.isnan(part.pits[~tests]).all()


def test_a_value_after_the_cutoff_does_not_move_a_forecast(
  stored: Path,
) -> None:
  """A day's forecast must not read the observation still pending at issue.

  With a 24-hour lead and a one-hour reporting lag, the previous day's
  observation is not verified when the forecast is issued; a planted value
  there must leave the forecast unchanged, as in the stored run.
  """
  cfg, series = _series(stored, "confirm", _CONFIRM)
  assert cfg.pending_rows == 1
  first = int(np.flatnonzero(series.test)[0])
  y = series.y.copy()
  y[first - 1, :3] = y[first - 1, :3] + 50.0
  planted = dataclasses.replace(series, y=y)
  timer = StepTimer(CPU, {})
  a = fit_margins(series, "cpu", timer, test_only=True)
  b = fit_margins(planted, "cpu", timer, test_only=True)
  np.testing.assert_array_equal(a.pits[first], b.pits[first])
  np.testing.assert_array_equal(a.quantiles[0], b.quantiles[0])
  assert not np.allclose(a.pits[first + 1], b.pits[first + 1])


def _corrected(config: Path, cell_dir: Path) -> app_corrected.A1Cell:
  cfg = load_config(config)
  cell = application_cells(cfg)[0]
  controls = app_corrected.learner_controls(
    cfg, cell, "linear-gaussian", CPU, S1_CONFIG
  )
  settings = CorrectedSettings(
    controls=controls,
    correct=True,
    arms=(CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN),
  )
  return app_corrected.a1_cell(
    cfg,
    cell,
    cell_dir,
    settings=settings,
    device=CPU,
    knots=knot_levels(cfg, cell.context_length),
  )


def test_the_fits_are_the_stored_runs_row_for_row(confirmed: Path) -> None:
  """Every fit must be the stored run's: training rows, folds, V, members.

  The confirmation run reads its training PITs from the stored cell; any
  change of training sample, fold, seed, order or structure would make
  its fits other than those behind the present results.
  """
  key = "s000_L8"
  old = _corrected(confirmed / "stored.toml", confirmed / "run" / "cells" / key)
  new = _corrected(
    confirmed / "confirm.toml", confirmed / "margins" / "cells" / key
  )
  n = len(old.fit.data.fitted_rows)
  assert np.array_equal(new.fit.data.fitted_rows[:n], old.fit.data.fitted_rows)
  assert not new.fit.data.fitted_rows[n:].any()
  np.testing.assert_array_equal(new.fit.v_train, old.fit.v_train)
  assert new.checks["folds"] == old.checks["folds"]
  assert new.checks["structures"] == old.checks["structures"]
  described = ["arm", "member", "described"]
  assert (
    new.members[described]
    .drop_duplicates()
    .reset_index(drop=True)
    .equals(old.members[described].drop_duplicates().reset_index(drop=True))
  )
  # The shared test days score alike: the same fits at the same margins.
  days = new.log_scores["issue"].unique()
  a = old.log_scores[old.log_scores["issue"].isin(days)]
  b = new.log_scores
  np.testing.assert_allclose(
    b.sort_values(["arm", "issue"])["joint_nll"].to_numpy(),
    a.sort_values(["arm", "issue"])["joint_nll"].to_numpy(),
    rtol=1e-10,
  )


def test_the_confirmation_cell_has_the_stored_layout(confirmed: Path) -> None:
  """The margins cell must hold what the corrected stage reads, and no more.

  The corrected stage reads ``predictions.npz`` and the independence draws;
  a training row left empty, or a history row given a PIT, would change the
  training sample it builds.
  """
  cell = confirmed / "margins" / "cells" / "s000_L8"
  check = json.loads((cell / "check.json").read_text())
  assert check["first_test_issue"].startswith("2021-01-11")
  with (
    np.load(cell / "predictions.npz") as p,
    np.load(confirmed / "run" / "cells" / "s000_L8" / "predictions.npz") as q,
  ):
    n = len(q["issue"])
    copied = np.isfinite(p["pits"][:n]).all(1) & ~p["test"][:n]
    assert copied.sum() > 50
    np.testing.assert_array_equal(p["pits"][:n][copied], q["pits"][copied])
    history = ~p["test"] & (p["issue"] >= np.datetime64("2021-01-01"))
    assert np.isnan(p["pits"][history]).all()
  with np.load(cell / "draws.npz") as d:
    assert set(d.files) == {"issue", "variables", "independence"}


def test_every_entry_point_refuses_a_sealed_day_without_the_go(
  corrected_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No step may read a 2022 value, or make a number of one, before the go.

  The confirmation days stay unseen until the reading plan is committed and
  the run approved: loading the data, the margins, the corrected stage
  (fits, draws and scores), the constant copulas, the collect step and the
  tau figure must each refuse them without the go variable, and loading
  accepts them once it is set. Reading only which values are present needs
  no go, so setup check (b) runs before it.
  """
  stored = corrected_run
  monkeypatch.delenv(seal.GO_VARIABLE, raising=False)
  config = _config(stored, "sealed", _SEALED)
  cfg = load_config(config)
  cell = application_cells(cfg)[0]
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    load_station(cfg.data_dir, 0, cfg.selection, sha256=None)
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    load_series(cfg, cell)
  argv = ["margins", "--config", str(config), "--stored", str(stored / "run")]
  with pytest.raises(SystemExit):
    confirmation.main([*argv, "--device", "cpu", "--out", str(stored / "s1")])
  assert not (stored / "s1").exists()
  corrected_argv = [
    "run",
    "--config",
    str(config),
    "--run",
    str(stored / "run"),
    "--learner",
    "linear-gaussian",
    "--s1-config",
    str(S1_CONFIG),
    "--device",
    "cpu",
    "--out",
    str(stored / "s2"),
  ]
  with pytest.raises(SystemExit):
    app_corrected.main(corrected_argv)
  assert not (stored / "s2").exists()
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    _corrected(config, stored / "run" / "cells" / cell.key)
  with pytest.raises((ValueError, SystemExit)):
    cli.main(
      ["constant", "--config", str(config), "--out", str(stored / "run")]
    )
  cells = stored / "s3" / "cells" / cell.key
  cells.mkdir(parents=True)
  frame = pd.DataFrame({"issue": ["2022-01-03"], "station": [0]})
  for name in app_corrected.TABLES:
    frame.to_csv(cells / f"{name}.csv", index=False)
  (cells / "check.json").write_text("{}")
  (cells / "DONE").write_text("")
  with pytest.raises(SystemExit):
    app_corrected.main(
      ["collect", "--config", str(config), "--out", str(stored / "s3")]
    )
  np.savez(
    cells / "draws.npz",
    test_issue=np.array(["2022-01-03"], dtype="datetime64[ns]"),
    v_test=np.full((1, 3), 0.5),
  )
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    panel_a1_corrected([cells], context_length=8)
  check = confirmation.main(
    [
      "check-training",
      "--config",
      str(config),
      "--stored",
      str(stored / "run"),
      "--corrected",
      str(stored / "corrected"),
    ]
  )
  assert check == 0
  monkeypatch.setenv(seal.GO_VARIABLE, "yes")
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    load_series(cfg, cell)
  monkeypatch.setenv(seal.GO_VARIABLE, seal.GO_VALUE)
  series = load_series(cfg, cell)
  assert series.issue[series.test][0] >= np.datetime64("2022-01-01")


@pytest.fixture(scope="module")
def corrected_run(confirmed: Path) -> Path:
  """The stored run's corrected stage, whose training days are the list."""
  had = "ar-forecaster" in registry._REGISTRY
  _register_ar()
  linear = "linear-gaussian" not in registry._REGISTRY
  if linear:
    registry.register_backend("linear-gaussian", _linear_gaussian)
  try:
    argv = [
      "run",
      "--config",
      str(confirmed / "stored.toml"),
      "--run",
      str(confirmed / "run"),
      "--learner",
      "linear-gaussian",
      "--s1-config",
      str(S1_CONFIG),
      "--noz",
      "--device",
      "cpu",
      "--out",
      str(confirmed / "corrected"),
    ]
    assert app_corrected.main(argv) == 0
  finally:
    if not had:
      registry._REGISTRY.pop("ar-forecaster", None)
    if linear:
      registry._REGISTRY.pop("linear-gaussian", None)
  return confirmed


def _linear_gaussian(**kwargs: object) -> LinearGaussianBackend:
  margin = {
    k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
  }
  return LinearGaussianBackend(**cast("MarginOptions", margin))


def test_setup_check_b_compares_training_days_and_orders(
  corrected_run: Path,
) -> None:
  """Check (b) must pass on the stored days and fail on any other.

  It compares the training days a configuration gives, read from the
  presence of values alone, and the chain's orders with the stored
  corrected run's; a training period ending earlier must be caught.
  """
  stored = corrected_run
  argv = [
    "check-training",
    "--stored",
    str(stored / "run"),
    "--corrected",
    str(stored / "corrected"),
  ]
  table = stored / "check_b.csv"
  config = str(stored / "confirm.toml")
  assert (
    confirmation.main([*argv, "--config", config, "--out", str(table)]) == 0
  )
  assert pd.read_csv(table)[["same_days", "same_orders"]].all().all()
  shifted = stored / "shifted.toml"
  shifted.write_text(
    (stored / "confirm.toml")
    .read_text()
    .replace(
      "train = [2020-10-01, 2020-12-31]", "train = [2020-10-01, 2020-12-20]"
    )
  )
  assert confirmation.main([*argv, "--config", str(shifted)]) == 1


def test_a_cell_off_the_training_list_is_refused(corrected_run: Path) -> None:
  """The corrected stage must refuse a cell whose training days differ.

  The plan fixes the training days by list, from the stored cells; a cell
  whose own days differ by a single day must not be fitted.
  """
  stored = corrected_run
  key = "s000_L8"
  with np.load(stored / "corrected" / "cells" / key / "draws.npz") as d:
    days = d["train_issue"]
  cfg = load_config(stored / "confirm.toml")
  cell = application_cells(cfg)[0]
  controls = app_corrected.learner_controls(
    cfg, cell, "linear-gaussian", CPU, S1_CONFIG
  )
  settings = CorrectedSettings(controls=controls, correct=True, arms=(CHAIN,))
  knots = knot_levels(cfg, cell.context_length)
  source = stored / "margins" / "cells" / key

  def fit(train: np.ndarray) -> None:
    app_corrected.a1_cell(
      cfg,
      cell,
      source,
      settings=settings,
      device=CPU,
      knots=knots,
      train_issue=train,
    )

  fit(days)
  with pytest.raises(ValueError, match="given training days"):
    fit(days[1:])


def test_drawing_every_day_keeps_each_scored_days_draws(
  confirmed: Path,
) -> None:
  """A day scored at a stride must get the same draws at stride one.

  The plan draws on every test day; its seeds depend on the station and the
  date only, so every seventh day must keep the draws it had at a stride of
  seven. Arms left out of the draws keep their log scores.
  """
  daily = _config(confirmed, "daily", _CONFIRM).read_text()
  daily = daily.replace("draw_stride = 2", "draw_stride = 1")
  path = confirmed / "daily.toml"
  path.write_text(daily)
  out = confirmed / "daily-margins"
  argv = ["margins", "--config", str(path), "--stored", str(confirmed / "run")]
  argv += ["--device", "cpu", "--check-every", "2", "--out", str(out)]
  assert confirmation.main(argv) == 0
  key = "s000_L8"
  arms = (CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN)
  cfg = load_config(path)
  cell = application_cells(cfg)[0]
  controls = app_corrected.learner_controls(
    cfg, cell, "linear-gaussian", CPU, S1_CONFIG
  )
  settings = CorrectedSettings(controls=controls, correct=True, arms=arms)
  every = app_corrected.a1_cell(
    cfg,
    cell,
    out / "cells" / key,
    settings=settings,
    device=CPU,
    knots=knot_levels(cfg, cell.context_length),
    no_draws=("vine-onedir",),
  )
  strided = _corrected(
    confirmed / "confirm.toml", confirmed / "margins" / "cells" / key
  )
  assert "vine-onedir" not in every.copula_draws
  assert "vine-onedir" in set(every.log_scores["arm"])
  days = every.draw_scores["issue"].drop_duplicates().to_numpy()
  at = np.searchsorted(days, strided.draw_scores["issue"].unique())
  assert 0 < len(at) < len(days)
  # The same numbers through batches of another size: equal to rounding.
  for arm in ("chain", "vine-orders", "constant-vine", "independence"):
    np.testing.assert_allclose(
      every.copula_draws[arm][at],
      strided.copula_draws[arm],
      rtol=1e-12,
      atol=1e-14,
    )
    np.testing.assert_allclose(
      every.draws[arm][at], strided.draws[arm], rtol=1e-12, atol=1e-12
    )


def _recorded(
  config: Path,
  cell_dir: Path,
  draw_groups: int,
  monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[int, np.ndarray]], app_corrected.A1Cell]:
  """A cell on a TabPFN stand-in, with every prediction call it makes.

  A call is the regressor's number, in the order they were fitted, and the
  rows it was given. The stand-in's quantiles move with its features, so
  that a draw reaches the next variable's call.
  """
  calls: list[tuple[int, np.ndarray]] = []
  fitted: list[object] = []

  class Recording(FakeTabPFNRegressor):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FakeTabPFNRegressor:
      self.number = len(fitted)
      fitted.append(self)
      return super().fit(X, y)

    def predict(
      self,
      X: np.ndarray,
      *,
      output_type: str = "mean",
      quantiles: list[float] | None = None,
    ) -> object:
      rows = torch.as_tensor(X).numpy().astype(np.float64)
      calls.append((self.number, rows))
      base = super().predict(X, output_type=output_type, quantiles=quantiles)
      return np.asarray(base) + 0.2 * np.tanh(rows).mean(axis=1)

  monkeypatch.setattr(TABPFN_TARGET, Recording)
  cfg = load_config(config)
  cell = application_cells(cfg)[0]
  controls = app_corrected.learner_controls(
    cfg, cell, "tabpfn-quantiles", CPU, S1_CONFIG
  )
  settings = CorrectedSettings(
    # Below a member's draws, so that the calls are split into chunks too.
    controls=dataclasses.replace(controls, batch_size=8),
    correct=True,
    arms=(CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN),
  )
  result = app_corrected.a1_cell(
    cfg,
    cell,
    cell_dir,
    settings=settings,
    device=CPU,
    knots=knot_levels(cfg, cell.context_length),
    no_draws=("vine-onedir",),
    draw_groups=draw_groups,
  )
  return calls, result


@pytest.mark.parametrize("groups", [2, 7])
def test_the_first_draw_group_makes_the_strided_runs_calls(
  stored: Path, groups: int, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Drawing on every day must begin with the strided run's every call.

  TabPFN's answer for a row depends, in its last digits, on the rows of its
  call, and a chain's or a vine's draws carry that from variable to
  variable. The confirmation run's draws agree with the stored ones only if
  its first group makes the same calls: the same regressors, in the same
  order, on the same rows in the same chunks. Every day drawn in one group
  makes others.
  """
  text = _config(stored, f"calls-{groups}", _CONFIRM).read_text()
  paths = {}
  for stride in (1, groups):
    paths[stride] = stored / f"calls-{groups}-stride-{stride}.toml"
    paths[stride].write_text(
      text.replace("draw_stride = 2", f"draw_stride = {stride}")
    )
  out = stored / f"calls-{groups}-margins"
  argv = ["margins", "--config", str(paths[1]), "--stored", str(stored / "run")]
  # Independence draws on the first day alone, which every stride scores.
  argv += ["--device", "cpu", "--check-every", "14", "--out", str(out)]
  assert confirmation.main(argv) == 0
  cell_dir = out / "cells" / "s000_L8"

  want, strided = _recorded(paths[groups], cell_dir, 1, monkeypatch)
  calls, grouped = _recorded(paths[1], cell_dir, groups, monkeypatch)
  assert len(calls) > len(want)
  first = calls[: len(want)]
  assert [(r, x.shape) for r, x in first] == [(r, x.shape) for r, x in want]
  for (_, rows), (_, expected) in zip(first, want, strict=True):
    np.testing.assert_array_equal(rows, expected)
  whole, _ = _recorded(paths[1], cell_dir, 1, monkeypatch)
  assert [x.shape for _, x in whole[: len(want)]] != [x.shape for _, x in want]

  days = grouped.draw_scores["issue"].drop_duplicates().to_numpy()
  assert len(days) == 10
  at = np.searchsorted(days, strided.draw_scores["issue"].unique())
  for arm, draws in strided.copula_draws.items():
    np.testing.assert_array_equal(grouped.copula_draws[arm][at], draws)
    np.testing.assert_array_equal(grouped.draws[arm][at], strided.draws[arm])
    assert np.isfinite(grouped.draws[arm]).all()


def test_a_missing_day_moves_no_other_day_to_another_draw_group(
  stored: Path,
) -> None:
  """Draw groups must count days by the calendar, as the scored days are.

  Counted by position, every day after a missing one would join the group
  before its own, and the first group would not be the stored run's days.
  """
  path = _config(stored, "gap", _CONFIRM)
  path.write_text(
    path.read_text().replace("draw_stride = 2", "draw_stride = 1")
  )
  cfg = load_config(path)
  series = load_series(cfg, application_cells(cfg)[0])
  scored = np.flatnonzero(series.test)
  assert len(scored) == 10
  whole = app_corrected._grouped_days(series, scored, 7)
  assert [scored[g].tolist() for g in whole] == [
    scored[k::7].tolist() for k in range(7)
  ]
  kept = np.delete(scored, 3)
  gapped = app_corrected._grouped_days(series, kept, 7)
  assert [kept[g].tolist() for g in gapped] == [
    [r for r in scored[k::7] if r != scored[3]]
    for k in range(7)
    if scored[k::7].tolist() != [scored[3]]
  ]


def test_a_second_block_length_keeps_the_estimates_and_first_intervals(
  confirmed: Path,
) -> None:
  """The table with 28-day blocks must give back a1_paired's intervals.

  Its first set uses the same pairs, seed, replicates and block rule as
  a1_paired; only the second set's block length differs. A change in the
  first set would mean another code path than the deciding one.
  """
  key = "s000_L8"
  result = _corrected(
    confirmed / "stored.toml", confirmed / "run" / "cells" / key
  )
  logs = result.log_scores
  checks = pd.DataFrame(
    {"station": [0], "context_length": [8], "structures": [3]}
  )
  boot = Bootstrap(n_boot=200)
  paired = app_corrected.summarize(
    logs, result.draw_scores, checks, 3, boot=boot
  )["a1_paired"]
  paired = paired[paired["score"] == "joint_nll"].set_index(
    ["primary", "reference"]
  )
  blocks = app_corrected.blocks_table(logs, 4, boot).set_index(
    ["primary", "reference"]
  )
  assert set(blocks.index) == set(paired.index)
  for column, theirs in (
    ("primary_minus_reference", "primary_minus_reference"),
    ("low_rule", "low"),
    ("high_rule", "high"),
  ):
    np.testing.assert_array_equal(
      blocks.loc[paired.index, column].to_numpy(), paired[theirs].to_numpy()
    )
  assert (blocks["se_4"] > 0).all()
  assert set(blocks["note"]) == {"blocks of 4 days do not decide"}


def test_the_block_length_is_an_argument_with_the_rule_by_default() -> None:
  """The block length must default to the cube-root rule and be settable.

  The plan keeps the rule (6 days for 273 dates) and reports 28-day blocks
  beside it; a default that moved, or an argument that is ignored, would
  change which intervals decide.
  """
  rule = date_block_counts(273, n_boot=50, rng=np.random.default_rng(1))
  same = date_block_counts(
    273, n_boot=50, rng=np.random.default_rng(1), block=6
  )
  other = date_block_counts(
    273, n_boot=50, rng=np.random.default_rng(1), block=28
  )
  np.testing.assert_array_equal(rule, same)
  assert not np.array_equal(rule, other)
  assert (other.sum(axis=1) == 273).all()


def test_every_seventh_day_tables_read_the_strided_days(
  confirmed: Path,
) -> None:
  """The every-n-th-day tables must hold the days a strided run scores.

  The plan reports the draw scores on every seventh day, as in 2021, beside
  those on every day; a subset counted from another day would pair other
  days than the strided run did.
  """
  key = "s000_L8"
  result = _corrected(
    confirmed / "stored.toml", confirmed / "run" / "cells" / key
  )
  checks = pd.DataFrame(
    {"station": [0], "context_length": [8], "structures": [3]}
  )
  tables = app_corrected.summarize(
    result.log_scores,
    result.draw_scores,
    checks,
    3,
    boot=Bootstrap(n_boot=50),
    every=4,
  )
  assert {"a1_paired_every4", "a1_same_margins_every4"} <= set(tables)
  # The stored cell draws on every second day; every fourth keeps half.
  full = tables["a1_paired"]
  half = tables["a1_paired_every4"]
  row = ("energy", "vine-orders", "chain")
  n_full = full.set_index(["score", "primary", "reference"]).loc[row, "n_cases"]
  n_half = half.set_index(["score", "primary", "reference"]).loc[row, "n_cases"]
  assert n_half == -(-n_full // 2)


def test_history_must_lie_between_the_periods() -> None:
  """History overlapping a period must be refused, and absent by default.

  A history day inside the training period would be in a training sample
  and history, and one inside the test period scored and history; a
  configuration without history must keep the stored run's signature.
  """
  with pytest.raises(ValueError, match="history must lie between"):
    CaseSelection(
      train=(dt.date(2017, 1, 1), dt.date(2020, 12, 31)),
      test=(dt.date(2022, 1, 1), dt.date(2022, 9, 30)),
      history=(dt.date(2020, 12, 1), dt.date(2021, 12, 31)),
    )
  selection = CaseSelection(
    train=(dt.date(2017, 1, 1), dt.date(2020, 12, 31)),
    test=(dt.date(2022, 1, 1), dt.date(2022, 9, 30)),
    history=(dt.date(2021, 1, 1), dt.date(2021, 12, 31)),
  )
  assert selection.loaded_test == (dt.date(2021, 1, 1), dt.date(2022, 9, 30))


def test_a_configuration_without_history_keeps_its_echo(stored: Path) -> None:
  """The settings echo must not change for a configuration without history.

  The echo is the stored run's signature; a new key there would make the
  stored cells look computed under other settings.
  """
  cfg = load_config(_config(stored, "stored", _STORED))
  selection = cfg.echo()["selection"]
  assert isinstance(selection, dict)
  assert "history" not in selection


def test_other_seeds_keep_the_estimates_and_the_first_seeds_intervals(
  confirmed: Path,
) -> None:
  """The seeds table must give a1_paired's intervals at its own seed.

  The claims' intervals are also reported with seeds 1 and 2; the first
  seed's columns must be a1_paired's exactly, and the others must differ,
  or the table would not show what another seed gives.
  """
  key = "s000_L8"
  result = _corrected(
    confirmed / "stored.toml", confirmed / "run" / "cells" / key
  )
  checks = pd.DataFrame(
    {"station": [0], "context_length": [8], "structures": [3]}
  )
  boot = Bootstrap(n_boot=200)
  paired = app_corrected.summarize(
    result.log_scores, result.draw_scores, checks, 3, boot=boot
  )["a1_paired"]
  paired = paired[paired["score"] == "joint_nll"].set_index(
    ["primary", "reference"]
  )
  seeds = app_corrected.seeds_table(result.log_scores, [2026, 1, 2], boot)
  seeds = seeds.set_index(["primary", "reference"]).loc[paired.index]
  np.testing.assert_array_equal(
    seeds["low_seed2026"].to_numpy(), paired["low"].to_numpy()
  )
  np.testing.assert_array_equal(
    seeds["high_seed2026"].to_numpy(), paired["high"].to_numpy()
  )
  assert not np.array_equal(seeds["low_seed1"], seeds["low_seed2026"])


def test_every_nth_day_blocks_count_dates_not_days(confirmed: Path) -> None:
  """On every n-th day, a block of b days must hold b / n dates.

  The plan reports 28-day blocks in the every-seventh-day tables as 4
  dates; a block counted in dates of the strided series would otherwise
  span seven times as many days. The rule's columns stay those of the
  every-n-th-day table.
  """
  key = "s000_L8"
  result = _corrected(
    confirmed / "stored.toml", confirmed / "run" / "cells" / key
  )
  checks = pd.DataFrame(
    {"station": [0], "context_length": [8], "structures": [3]}
  )
  tables = app_corrected.summarize(
    result.log_scores,
    result.draw_scores,
    checks,
    3,
    boot=Bootstrap(n_boot=100),
    every=4,
    extra_block=8,
  )
  blocks = tables["a1_paired_every4_blocks8"]
  assert set(blocks["block_8"]) == {2}
  every = tables["a1_paired_every4"].set_index(
    ["score", "primary", "reference"]
  )
  mine = blocks.set_index(["score", "primary", "reference"]).loc[every.index]
  np.testing.assert_array_equal(mine["low_rule"], every["low"])
  assert set(blocks["note"]) == {"blocks of 8 days (2 dates) do not decide"}


def _collect_window(
  corrected_run: Path, name: str, window: tuple[str, str], *extra: str
) -> Path:
  """The stored cell's summary over a window of its test days."""
  root = corrected_run / name
  root.mkdir()
  (root / "cells").symlink_to(corrected_run / "corrected" / "cells")
  argv = ["collect", "--config", str(corrected_run / "stored.toml")]
  argv += ["--n-boot", "50", "--between", *window, "--out", str(root)]
  argv += ["--run", str(corrected_run / "run"), *extra]
  assert app_corrected.main(argv) == 0
  return root


def test_collect_reads_only_the_days_of_its_window(corrected_run: Path) -> None:
  """A window of dates must leave the other test days out of every table.

  January to September 2021 is reported beside 2022; a table that kept the
  other months would compare unequal periods.
  """
  root = _collect_window(
    corrected_run,
    "window",
    ("2021-01-01", "2021-01-10"),
    "--extra-seeds",
    "1",
    "2",
  )
  paired = pd.read_csv(root / "a1_paired.csv")
  cell = pd.read_csv(root / "cells" / "s000_L8" / "log_scores.csv")
  stacked = pd.read_csv(root / "log_scores.csv")
  logs = paired[paired["score"] == "joint_nll"]
  assert logs["n_cases"].max() == 10
  assert pd.to_datetime(cell["issue"]).max() > pd.Timestamp("2021-01-10")
  assert pd.to_datetime(stacked["issue"]).max() == pd.Timestamp("2021-01-10")
  seeds = pd.read_csv(root / "a1_paired_seeds.csv")
  assert {"low_seed2026", "low_seed1", "low_seed2"} <= set(seeds.columns)
  assert seeds["n_cases"].max() == 10


def test_the_pit_spread_of_a_window_holds_the_windows_days(
  corrected_run: Path,
) -> None:
  """``pit_spread`` must be over the window's test days, not the cell's all.

  A cell stores the spread over its whole test period. Read off that, the
  summary of January to September 2021 showed the full year's test spread
  beside tables of nine months. The training days are no part of a window.
  """
  keys = ["split", "variable", "source"]
  whole = pd.read_csv(
    corrected_run / "corrected" / "cells" / "s000_L8" / "corrected_pits.csv"
  ).set_index(keys)

  def spread(name: str, last: str) -> pd.Series:
    root = _collect_window(corrected_run, name, ("2021-01-01", last))
    table = pd.read_csv(root / "pit_spread.csv").set_index(keys)
    return cast("pd.Series", table["sd_mean"])

  every_day = spread("spread-all", "2021-01-20")
  assert set(every_day.index) == set(whole.index)
  np.testing.assert_allclose(
    every_day.to_numpy(),
    whole.loc[every_day.index, "sd"].to_numpy(),
    rtol=1e-12,
  )
  half = spread("spread-half", "2021-01-10")
  for split, same in (("train", True), ("test", False)):
    a, b = half.loc[split].to_numpy(), every_day.loc[split].to_numpy()
    assert (np.isclose(a, b, rtol=1e-12) == same).all(), split
  with np.load(
    corrected_run / "corrected" / "cells" / "s000_L8" / "draws.npz"
  ) as arrays:
    v = arrays["v_test"][arrays["test_issue"] < np.datetime64("2021-01-11")]
  assert len(v) == 10
  np.testing.assert_allclose(
    [half.loc["test", j, "corrected"] for j in range(3)],
    v.std(axis=0, ddof=1),
    rtol=1e-12,
  )


def test_a_window_needs_the_margins_run(corrected_run: Path) -> None:
  """``--between`` without ``--run`` must be refused, not half applied.

  The margins' own PITs of the window's days are in the margins' run alone;
  without it the uncorrected spread could only be the whole period's.
  """
  argv = ["collect", "--config", str(corrected_run / "stored.toml")]
  argv += ["--between", "2021-01-01", "2021-01-10"]
  argv += ["--out", str(corrected_run / "corrected")]
  before = sorted(p.name for p in (corrected_run / "corrected").iterdir())
  with pytest.raises(SystemExit):
    app_corrected.main(argv)
  after = sorted(p.name for p in (corrected_run / "corrected").iterdir())
  assert after == before


def test_a_later_window_keeps_the_strided_days(corrected_run: Path) -> None:
  """Every n-th day must count from the first test day, window or not.

  Counted from a window's own first day, the table would hold other days
  than a run at that stride scores, or none of a strided run's.
  """
  root = _collect_window(
    corrected_run,
    "late",
    ("2021-01-04", "2021-01-20"),
    "--every",
    "4",
  )
  table = pd.read_csv(root / "a1_paired_every4.csv")
  energy = table[table["score"] == "energy"]
  # Days 0, 4, ..., 16 of the test period, less day 0, before the window.
  assert energy["n_cases"].max() == 4
