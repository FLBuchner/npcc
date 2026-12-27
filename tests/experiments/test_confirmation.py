"""The confirmation run: later test days with the stored run's fits."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import registry
from npcc.experiments.application import cli, confirmation, seal
from npcc.experiments.application import corrected as app_corrected
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import knot_levels
from npcc.experiments.application.data import CaseSelection, write_synthetic
from npcc.experiments.application.forecast import fit_margins
from npcc.experiments.application.runner import application_cells, load_series
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  VINE_ARM,
  CorrectedSettings,
)
from npcc.experiments.study._timing import StepTimer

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


def test_a_sealed_day_is_refused_without_the_go(
  stored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No step may read a day from 2022 on before the go is given.

  The confirmation days must stay unseen until the reading plan is
  committed: loading a station, the margins command, the corrected stage
  and the collect step must each refuse them, and accept them once the go
  is set.
  """
  monkeypatch.delenv(seal.GO_VARIABLE, raising=False)
  config = _config(stored, "sealed", _SEALED)
  cfg = load_config(config)
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    load_series(cfg, application_cells(cfg)[0])
  argv = ["margins", "--config", str(config), "--stored", str(stored / "run")]
  with pytest.raises(SystemExit):
    confirmation.main([*argv, "--out", str(stored / "sealed")])
  assert not (stored / "sealed").exists()
  with pytest.raises(SystemExit):
    app_corrected.main(
      [
        "run",
        "--config",
        str(config),
        "--run",
        str(stored / "run"),
        "--s1-config",
        str(S1_CONFIG),
        "--out",
        str(stored / "sealed-corrected"),
      ]
    )
  assert not (stored / "sealed-corrected").exists()
  cells = stored / "sealed-collect" / "cells" / "s000_L8"
  cells.mkdir(parents=True)
  frame = pd.DataFrame({"issue": ["2022-01-03"], "station": [0]})
  for name in app_corrected.TABLES:
    frame.to_csv(cells / f"{name}.csv", index=False)
  (cells / "check.json").write_text("{}")
  (cells / "DONE").write_text("")
  with pytest.raises(SystemExit):
    app_corrected.main(
      [
        "collect",
        "--config",
        str(config),
        "--out",
        str(stored / "sealed-collect"),
      ]
    )
  monkeypatch.setenv(seal.GO_VARIABLE, "yes")
  with pytest.raises(ValueError, match=seal.GO_VARIABLE):
    load_series(cfg, application_cells(cfg)[0])
  monkeypatch.setenv(seal.GO_VARIABLE, seal.GO_VALUE)
  series = load_series(cfg, application_cells(cfg)[0])
  assert series.issue[series.test][0] >= np.datetime64("2022-01-01")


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
