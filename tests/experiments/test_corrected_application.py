"""A1's copula step on corrected PITs, from a finished run's stored arrays.

The run's margins are :class:`~tests.experiments.test_application._WeatherAR`
forecasters, whose quantile tables are closed form; the correction and the
tabular copulas are ``linear-gaussian`` regressions, and the chronological
branch is the run's own ``ar-forecaster``.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import registry
from npcc.experiments.application import cli
from npcc.experiments.application import corrected as app_corrected
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import (
  STORED_TOLERANCE,
  _readout,
  knot_levels,
)
from npcc.experiments.application.data import write_synthetic
from npcc.experiments.application.forecast import common_uniforms
from npcc.experiments.application.runner import application_cells
from npcc.experiments.application.scores import Bootstrap
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  ROUND_TRIP_TOLERANCE,
  VINE_ARM,
  CorrectedSettings,
)

from .test_application import _WeatherAR

if TYPE_CHECKING:
  from collections.abc import Iterator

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
test = [2021-01-01, 2021-01-06]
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
_N_TEST = 6
_N_SCORED = 3
#: The copula's PITs of the observations, stored beside the draws.
PIT_ARRAYS = ("v_train", "v_test", "train_issue", "test_issue", "pit_variables")


def _register_ar() -> None:
  registry.register_backend(
    "ar-forecaster",
    _WeatherAR,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """A finished one-cell A1 run: a quarter of training days, six test days."""
  root = tmp_path_factory.mktemp("a1")
  write_synthetic(
    root,
    n_stations=1,
    start=dt.date(2020, 10, 1),
    end=dt.date(2021, 1, 6),
    measured=True,
  )
  config = root / "application.toml"
  config.write_text(_CONFIG.format(root=root))
  had = "ar-forecaster" in registry._REGISTRY
  _register_ar()
  try:
    out = root / "run"
    argv = ["run", "--config", str(config), "--out", str(out)]
    assert cli.main(argv) == 0
  finally:
    if not had:
      registry._REGISTRY.pop("ar-forecaster", None)
  return config


@pytest.fixture
def ar_backend() -> Iterator[None]:
  """Register the margins' learner, which the cells and one branch name."""
  _register_ar()
  try:
    yield
  finally:
    registry._REGISTRY.pop("ar-forecaster", None)


def _cell(
  config: Path,
  learner: str,
  arms: tuple[str, ...] = (CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN),
) -> app_corrected.A1Cell:
  cfg = load_config(config)
  cell = application_cells(cfg)[0]
  controls = app_corrected.learner_controls(cfg, cell, learner, CPU, S1_CONFIG)
  settings = CorrectedSettings(
    controls=controls, correct=learner == "linear-gaussian", arms=arms
  )
  return app_corrected.a1_cell(
    cfg,
    cell,
    config.parent / "run" / "cells" / cell.key,
    settings=settings,
    device=CPU,
    knots=knot_levels(cfg, cell.context_length),
  )


def test_corrected_draws_go_back_through_the_correction_and_the_quantiles(
  finished: Path,
) -> None:
  """A draw must go copula -> correction's inverse -> margins' quantiles.

  An arm's ``V`` read through the margins' quantile function directly, or
  through the correction's forward map, would put the corrected arms' draws
  on margins the log score does not evaluate. The uncorrected independence
  copula's draws must be the run's own independence draws, which pins the
  last step to the run's quantile function.
  """
  result = _cell(finished, "linear-gaussian")
  cfg = load_config(finished)
  cell = application_cells(cfg)[0]
  cell_dir = finished.parent / "run" / "cells" / cell.key
  read = _readout(cfg, cell, cell_dir, knot_levels(cfg, cell.context_length))
  _, levels = common_uniforms(read.series, read.scored)
  correction = result.fit.correction
  assert correction is not None
  x = torch.as_tensor(read.series.features()[np.repeat(read.scored, 6)])
  for arm, v in result.copula_draws.items():
    pits = result.pit_draws[arm]
    np.testing.assert_allclose(result.draws[arm], read.margins.icdf(pits))
    if arm == app_corrected.UNCORRECTED:
      np.testing.assert_array_equal(v, levels)
      continue
    flat = pits.reshape(-1, 3)
    back = correction.rosenblatt(torch.as_tensor(flat), x=x).numpy()
    eps = result.fit.settings.controls.eps
    edge = ((flat <= eps * (1 + 1e-6)) | (flat >= 1 - eps * (1 + 1e-6))).any(1)
    kept = ~edge
    np.testing.assert_allclose(
      back[kept], v.reshape(-1, 3)[kept], atol=ROUND_TRIP_TOLERANCE
    )
    check = result.checks["round_trip"]
    assert isinstance(check, dict)
    assert check[arm]["round_trip_max_abs_diff"] <= ROUND_TRIP_TOLERANCE
    flat_v = v.reshape(-1, 3)
    inside = ((flat_v >= eps) & (flat_v <= 1 - eps)).all(1)
    assert check[arm]["round_trip_clamped"] == (edge & inside).sum()
    assert np.abs(pits - v).max() > 1e-3
  np.testing.assert_array_equal(result.copula_draws["independence"], levels)
  stored = read.draws["independence"][..., :3].astype(np.float64)
  gap = np.abs(result.draws[app_corrected.UNCORRECTED] - stored)
  assert (gap <= STORED_TOLERANCE * (1.0 + np.abs(stored))).all()


def test_the_log_score_adds_the_correction_to_the_margins_alone(
  finished: Path,
) -> None:
  """Every corrected arm's joint must hold the correction once.

  The joint density on corrected PITs is the margins' density times the
  correction's times the copula's at ``V``; the uncorrected independence
  copula carries the margins alone. A correction left out, or counted in
  the copula's column and again in the margins', moves every corrected arm
  against the uncorrected baseline by the correction's log density.
  """
  result = _cell(finished, "linear-gaussian")
  logs = result.log_scores
  cfg = load_config(finished)
  cell = application_cells(cfg)[0]
  with np.load(
    finished.parent / "run" / "cells" / cell.key / "predictions.npz"
  ) as stored:
    margin = stored["logpdf"][stored["test"]].sum(axis=1)
  correction = result.fit.correction_logs.sum(axis=0)
  plain = logs[logs["arm"] == app_corrected.UNCORRECTED]
  np.testing.assert_allclose(plain["joint_nll"], -margin)
  recal = logs[logs["arm"] == "independence"]
  np.testing.assert_allclose(recal["joint_nll"], -(margin + correction))
  np.testing.assert_allclose(recal["copula_logpdf"], correction)
  for _, arm in logs.groupby("arm"):
    np.testing.assert_allclose(
      arm["joint_nll"], -(arm["copula_logpdf"].to_numpy() + margin)
    )
  assert len(logs) == _N_TEST * logs["arm"].nunique()


def test_the_chronological_branch_is_the_runs_own_copula_step(
  finished: Path,
) -> None:
  """With the margins' learner as the copula learner, A1's arms come back.

  The same code serves both branches; on the stored PITs, uncorrected, with
  the run's own learner and controls, the chain and vine mixtures' log
  densities and draws must be the run's. A branch that refit on other rows,
  read another day's forecast, or drew from other numbers would not be the
  run it is compared with.
  """
  result = _cell(finished, "ar-forecaster", arms=(CHAIN, VINE_ARM))
  assert result.fit.correction is None
  cfg = load_config(finished)
  cell = application_cells(cfg)[0]
  cell_dir = finished.parent / "run" / "cells" / cell.key
  with np.load(cell_dir / "logs.npz") as stored:
    chain_run = stored["chain-mixture"]
    vine_run = stored["vine-mixture"]
  with np.load(cell_dir / "predictions.npz") as stored:
    tests = np.flatnonzero(stored["test"])
  logs = result.log_scores.set_index("arm")
  np.testing.assert_allclose(
    logs.loc[CHAIN, "copula_logpdf"], chain_run[tests], rtol=1e-10
  )
  np.testing.assert_allclose(
    logs.loc["vine-averaged", "copula_logpdf"], vine_run[tests], rtol=1e-10
  )
  with np.load(cell_dir / "draws.npz") as stored:
    for mine, theirs in (
      (CHAIN, "chain-mixture"),
      ("vine-onedir", "vine-mixture"),
    ):
      run = stored[theirs][..., :3].astype(np.float64)
      gap = np.abs(result.draws[mine] - run)
      assert (gap <= STORED_TOLERANCE * (1.0 + np.abs(run))).all()
  assert app_corrected.UNCORRECTED not in set(result.log_scores["arm"])


def test_the_a1_commands_run_and_collect_end_to_end(finished: Path) -> None:
  """``run`` then ``collect`` must write every arm, check and table.

  A1 is fitted on a GPU cluster from these two commands alone; an arm
  missing from a cell, a cell rewritten on a rerun, or a summary that does
  not pair every arm with the chain, the correction's two independence
  copulas with each other, or the same-margins and modeled CRPS rows with
  their references would only show after the run.
  """
  out = finished.parent / "corrected"
  argv = [
    "run",
    "--config",
    str(finished),
    "--run",
    str(finished.parent / "run"),
    "--learner",
    "linear-gaussian",
    "--s1-config",
    str(S1_CONFIG),
    "--noz",
    "--device",
    "cpu",
    "--out",
    str(out),
  ]
  assert app_corrected.main(argv) == 0
  cell = out / "cells" / "s000_L8"
  assert (cell / "DONE").exists()
  stamp = (cell / "log_scores.csv").stat().st_mtime_ns
  assert app_corrected.main(argv) == 0
  assert (cell / "log_scores.csv").stat().st_mtime_ns == stamp
  logs = pd.read_csv(cell / "log_scores.csv")
  fitted = {
    "chain",
    "chain-noz",
    "vine-averaged",
    "vine-onedir",
    "vine-orders",
    "constant-vine",
  }
  assert set(logs["arm"]) == {
    *fitted,
    *(f"{a}-first" for a in fitted),
    "constant-gaussian",
    "independence",
    "independence-uncorrected",
  }
  draws = pd.read_csv(cell / "draw_scores.csv")
  sampled = {
    "chain",
    "vine-onedir",
    "vine-orders",
    "constant-vine",
    "constant-gaussian",
    "independence",
    "independence-uncorrected",
  }
  for margins in ("own", "independence"):
    rows = draws[draws["margins"] == margins]
    assert set(rows["arm"]) == sampled
    assert rows.groupby("arm").size().eq(_N_SCORED).all()
  spread = pd.read_csv(cell / "corrected_pits.csv")
  assert len(spread) == 4 * 3
  check = json.loads((cell / "check.json").read_text())
  assert check["corrected"] is True
  assert check["folds"]["nested"] is True
  assert check["structures"] == 3
  with np.load(cell / "draws.npz") as stored:
    assert set(stored.files) == sampled | set(PIT_ARRAYS)
    assert stored["v_test"].shape == (_N_TEST, 3)
    assert stored["v_train"].shape == (len(stored["train_issue"]), 3)
    assert len(stored["test_issue"]) == _N_TEST
  collect = ["collect", "--config", str(finished), "--out", str(out)]
  assert app_corrected.main([*collect, "--extra-block", "4"]) == 0
  assert (out / "a1_paired_blocks4.csv").exists()
  paired = pd.read_csv(out / "a1_paired.csv")
  assert list(paired.columns) == [
    "context_length",
    "score",
    "primary",
    "reference",
    "n_cases",
    "primary_minus_reference",
    "low",
    "high",
    "added_after_l365",
    "source",
  ]
  chain = paired[paired["reference"] == "chain"]
  assert set(chain["primary"]) == set(logs["arm"]) - {"chain"}
  assert {"joint_nll", "energy", "variogram_centered"} <= set(chain["score"])
  table = pd.read_csv(out / "table_a1a.csv")
  assert set(table["arm"]) == set(logs["arm"])
  structures = pd.read_csv(out / "a1_structures.csv")
  assert structures["short_of_k"].tolist() == [0]
  members = pd.read_csv(out / "a1_members.csv")
  assert set(members["decomposition"]) == set(app_corrected.MEMBER_ARMS)
  assert (members["stations"] == 1).all()
  spread = pd.read_csv(out / "pit_spread.csv")
  assert set(spread["source"]) >= {"corrected"}
  assert (spread["stations"] == 1).all()
  noz = paired[paired["primary"] == "chain-noz"]
  assert {"constant-vine", "constant-gaussian"} <= set(noz["reference"])
  first = pd.read_csv(out / "a1_paired_first.csv")
  assert list(first.columns) == list(paired.columns)
  assert set(first["score"]) == {"joint_nll"}
  assert {("chain", "chain-first"), ("vine-orders", "vine-orders-first")} <= (
    set(zip(first["primary"], first["reference"], strict=True))
  )
  worth = paired[
    (paired["primary"] == "independence")
    & (paired["reference"] == "independence-uncorrected")
  ]
  assert {"joint_nll", "energy", "variogram_centered"} <= set(worth["score"])
  same = pd.read_csv(out / "a1_same_margins.csv")
  assert set(same["margins"]) == {"independence"}
  assert set(same[same["reference"] == "independence"]["primary"]) == (
    sampled - {"independence"}
  )
  assert {("vine-onedir", "chain"), ("vine-orders", "chain")} <= set(
    zip(same["primary"], same["reference"], strict=True)
  )
  crps = pd.read_csv(out / "a1_crps_margins.csv")
  assert set(crps["score"]) == {
    "crps_air_temperature",
    "crps_relative_humidity",
    "crps_surface_air_pressure",
  }
  assert set(crps["reference"]) == {"chain", "independence"}
  dry = pd.read_csv(out / "a1_paired_rh_lt100.csv")
  assert set(dry["score"]) == {"joint_nll"}
  assert (dry["n_cases"] <= dry["n_cases_all"]).all()
  stations = pd.read_csv(out / "a1_station_scores.csv")
  assert list(stations.columns) == [
    "score",
    "context_length",
    "station",
    "arm",
    "value",
  ]
  assert set(stations["arm"]) == set(app_corrected.STATION_ARMS) & set(
    logs["arm"]
  )
  assert {"joint_nll", "energy", "variogram_centered"} <= set(stations["score"])
  assert not stations["score"].str.startswith("violation_").any()
  noz = stations[stations["arm"] == "chain-noz"]
  assert set(noz["score"]) == {"joint_nll"}


def test_the_log_score_is_repeated_without_saturated_days() -> None:
  """The days of 100 % published humidity must leave the repeated log score.

  The rules repeat every log-score comparison without them, since the
  series moves a saturated humidity to a cap; a day left in, or a pair
  dropped on one side only, would make the check repeat the main table.
  """
  days = ["2021-01-01", "2021-01-02", "2021-01-03"]
  rows = [
    {
      "station": station,
      "context_length": 730,
      "issue": day,
      "arm": arm,
      "copula_logpdf": 0.0,
      "joint_nll": value + i + station,
    }
    for station in (0, 1)
    for i, day in enumerate(days)
    for arm, value in (("chain", 1.0), ("vine-orders", 1.5))
  ]
  humidity = pd.DataFrame(
    {
      "station": [0, 0, 0, 1, 1, 1],
      "context_length": 730,
      "issue": pd.to_datetime(days * 2),
      "saturated": [False, True, False, False, False, False],
    }
  )
  draws = pd.DataFrame(
    columns=["station", "context_length", "issue", "arm", "margins"]
  )
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [730, 730], "structures": [3, 3]}
  )
  tables = app_corrected.summarize(
    pd.DataFrame(rows), draws, checks, 3, humidity
  )
  dry = tables["a1_paired_rh_lt100"].set_index(["primary", "reference"])
  row = dry.loc[("vine-orders", "chain")]
  assert row["n_cases"] == 5
  assert row["n_cases_all"] == 6
  assert row["primary_minus_reference"] == pytest.approx(0.5)


def test_stations_short_of_k_structures_are_counted() -> None:
  """The summary must count the stations whose vine holds fewer than ``k``.

  At d = 3 only three vines exist, so a station's mixture can hold fewer
  members than ``k``; uncounted, a vine mixture of two would read as one
  of three in the table.
  """
  logs = pd.DataFrame(
    {
      "station": [0, 1],
      "context_length": [730, 730],
      "issue": ["2021-01-01", "2021-01-01"],
      "arm": ["chain", "chain"],
      "copula_logpdf": [0.0, 0.0],
      "joint_nll": [1.0, 2.0],
    }
  )
  draws = pd.DataFrame(columns=["station", "context_length", "issue", "arm"])
  draws["margins"] = []
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [730, 730], "structures": [3, 2]}
  )
  tables = app_corrected.summarize(logs, draws, checks, k=3)
  short = tables["a1_structures"]
  assert short["short_of_k"].tolist() == [1]
  assert short["stations"].tolist() == [2]


def test_storing_the_pits_changes_nothing_else_written(
  finished: Path, tmp_path: Path
) -> None:
  """The PITs added to ``draws.npz`` must leave every other number as it was.

  They were added after the cells' plan was fixed; a change to any table,
  draw or check beside them would make the run another one than the one
  planned. The command's cell (with the PITs) and a separate fit written
  without them must agree bit for bit, but for the wall-clock timing.
  """
  out = tmp_path / "with"
  argv = [
    "run",
    "--config",
    str(finished),
    "--run",
    str(finished.parent / "run"),
    "--learner",
    "linear-gaussian",
    "--s1-config",
    str(S1_CONFIG),
    "--device",
    "cpu",
    "--out",
    str(out),
  ]
  assert app_corrected.main(argv) == 0
  with_pits = out / "cells" / "s000_L8"
  without = tmp_path / "without"
  app_corrected.write_cell(
    without, _cell(finished, "linear-gaussian"), "csv", pits=False
  )
  for name in app_corrected.TABLES:
    if name == "timing":
      continue
    assert (with_pits / f"{name}.csv").read_bytes() == (
      without / f"{name}.csv"
    ).read_bytes(), name
  left = json.loads((with_pits / "check.json").read_text())
  right = json.loads((without / "check.json").read_text())
  left.pop("seconds")
  right.pop("seconds")
  assert left == right
  with (
    np.load(with_pits / "draws.npz") as a,
    np.load(without / "draws.npz") as b,
  ):
    assert set(a.files) - set(b.files) == set(PIT_ARRAYS)
    for key in b.files:
      np.testing.assert_array_equal(a[key], b[key])


def _scored_run() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Four stations' log scores, draw scores and members over twenty days."""
  rng = np.random.default_rng(3)
  arms = ("chain", "chain-first", "vine-orders", "independence")
  keys = pd.MultiIndex.from_product(
    [range(4), [730], pd.date_range("2021-01-01", periods=20), arms],
    names=["station", "context_length", "issue", "arm"],
  )
  logs = keys.to_frame(index=False)
  logs["copula_logpdf"] = 0.0
  logs["joint_nll"] = rng.normal(size=len(logs))
  drawn = logs.drop(columns=["copula_logpdf", "joint_nll"])
  draws = pd.concat(
    [drawn.assign(margins=m) for m in ("own", "independence")],
    ignore_index=True,
  )
  for score in ("energy", *app_corrected.MODELED_CRPS):
    draws[score] = rng.normal(size=len(draws))
  chain = cast("pd.DataFrame", drawn[drawn["arm"] == "chain"])
  members = chain.assign(member=0, described="1, 2, 3")
  members["copula_logpdf"] = rng.normal(size=len(members))
  return logs, draws, members


def test_the_bootstraps_settings_move_the_intervals_alone() -> None:
  """The replicates and seed must reach every interval and nothing else.

  A table left at the defaults would mix two bootstraps in one summary, and
  an estimate that moved with the seed would not be the estimate.
  """
  logs, draws, members = _scored_run()
  checks = pd.DataFrame(
    {"station": range(4), "context_length": 730, "structures": 3}
  )
  humidity = logs[["station", "context_length", "issue"]].drop_duplicates()
  humidity = humidity.assign(saturated=humidity["issue"].dt.day == 5)
  tables = {
    seed: app_corrected.summarize(
      logs,
      draws,
      checks,
      3,
      humidity,
      members=members,
      boot=Bootstrap(n_boot=200, seed=seed),
    )
    for seed in (2026, 1)
  }
  with_intervals = set()
  for name, first in tables[2026].items():
    second = tables[1][name]
    ends = [c for c in first.columns if c.endswith(("low", "high"))]
    pd.testing.assert_frame_equal(
      first.drop(columns=ends), second.drop(columns=ends)
    )
    if ends:
      with_intervals.add(name)
      moved = first[ends].notna().to_numpy() & (
        first[ends].to_numpy() != second[ends].to_numpy()
      )
      other = first.get("arm", pd.Series("", index=first.index)) != "chain"
      assert moved[other.to_numpy()].all(), name
  assert with_intervals == {
    "a1_paired",
    "table_a1a",
    "a1_paired_first",
    "a1_members",
    "a1_same_margins",
    "a1_crps_margins",
    "a1_paired_rh_lt100",
  }


def test_a_second_block_length_keeps_the_estimates_and_first_intervals() -> (
  None
):
  """The table of two block lengths must give back ``a1_paired``'s intervals.

  Its first set uses the pairs, seed, replicates and block rule of
  ``a1_paired``; only the second set's block length differs. A change in the
  first set would compare the longer blocks with another interval than the
  paper's.
  """
  logs, draws, _ = _scored_run()
  checks = pd.DataFrame(
    {"station": range(4), "context_length": 730, "structures": 3}
  )
  boot = Bootstrap(n_boot=200)
  keys = ["context_length", "primary", "reference"]
  paired = app_corrected.summarize(logs, draws, checks, 3, boot=boot)[
    "a1_paired"
  ]
  paired = paired[paired["score"] == "joint_nll"].set_index(keys)
  blocks = app_corrected.blocks_table(logs, 9, boot).set_index(keys)
  assert set(blocks.index) == set(paired.index)
  for column, theirs in (
    ("primary_minus_reference", "primary_minus_reference"),
    ("low_rule", "low"),
    ("high_rule", "high"),
  ):
    np.testing.assert_allclose(
      blocks.loc[paired.index, column].to_numpy(),
      paired[theirs].to_numpy(),
      rtol=1e-12,
    )
  assert set(blocks["rule_block"]) == {3}
  assert (blocks["low_9"] != blocks["low_rule"]).all()
  assert (blocks["se_9"] > 0).all()


def test_station_scores_average_each_station_over_its_own_days() -> None:
  """Each station's value must be its mean over its days, per arm and score.

  The station-level figure reads one number per station; averaging over
  stations, mixing ``L``, taking the same-margins rows, or keeping a
  member arm (``chain-first``) would put another quantity in its place.
  """
  days = ["2021-01-01", "2021-01-02"]
  logs = pd.DataFrame(
    [
      {
        "station": station,
        "context_length": length,
        "issue": day,
        "arm": arm,
        "copula_logpdf": 0.0,
        "joint_nll": 10.0 * station + length / 365 + i,
      }
      for station in (0, 1)
      for length in (365, 730)
      for i, day in enumerate(days)
      for arm in ("chain", "chain-first", "chain-noz")
    ]
  )
  draws = pd.DataFrame(
    [
      {
        "station": station,
        "context_length": 730,
        "issue": day,
        "arm": "chain",
        "margins": margins,
        "energy": station + i + (0.0 if margins == "own" else 100.0),
        "violation_freezing": 0.5,
      }
      for station in (0, 1)
      for i, day in enumerate(days)
      for margins in ("own", "independence")
    ]
  )
  out = app_corrected.station_scores(logs, draws).set_index(
    ["score", "context_length", "station", "arm"]
  )["value"]
  assert out[("joint_nll", 365, 1, "chain")] == pytest.approx(11.5)
  assert out[("joint_nll", 730, 0, "chain-noz")] == pytest.approx(2.5)
  assert out[("energy", 730, 1, "chain")] == pytest.approx(1.5)
  arms = set(out.index.get_level_values("arm"))
  assert arms == {"chain", "chain-noz"}
  assert set(out.index.get_level_values("score")) == {"joint_nll", "energy"}


def test_a_station_is_short_only_below_the_vines_it_can_hold() -> None:
  """A station must count as short only below ``min(k, 3)`` structures.

  Three variables admit three regular vines, so with A1's ``k = 5`` every
  station holds at most three; comparing with ``k`` counted all 131
  stations as short at both ``L`` and hid the few with two.
  """
  logs = pd.DataFrame(
    {
      "station": [0, 1, 2],
      "context_length": [730, 730, 730],
      "issue": ["2021-01-01"] * 3,
      "arm": ["chain"] * 3,
      "copula_logpdf": [0.0] * 3,
      "joint_nll": [1.0, 2.0, 3.0],
    }
  )
  draws = pd.DataFrame(
    columns=["station", "context_length", "issue", "arm", "margins"]
  )
  checks = pd.DataFrame(
    {
      "station": [0, 1, 2],
      "context_length": [730] * 3,
      "structures": [3, 2, 3],
    }
  )
  short = app_corrected.summarize(logs, draws, checks, k=5)["a1_structures"]
  assert short["short_of_k"].tolist() == [1]
  assert short["possible"].tolist() == [3]
  assert short["k"].tolist() == [5]


def test_each_mixture_is_paired_with_its_own_first_member() -> None:
  """The first-member table must pair each mixture with its own first member.

  Pairing a mixture with another arm's first member, or flipping the sign,
  would misstate what averaging over members adds to the log score.
  """
  rows = [
    {
      "station": station,
      "context_length": 365,
      "issue": day,
      "arm": arm,
      "copula_logpdf": 0.0,
      "joint_nll": value + station,
    }
    for station in (0, 1)
    for day in ("2021-01-01", "2021-01-02")
    for arm, value in (
      ("chain", 1.0),
      ("chain-first", 1.25),
      ("vine-orders", 2.0),
      ("vine-orders-first", 2.5),
      ("independence", 9.0),
    )
  ]
  draws = pd.DataFrame(
    columns=["station", "context_length", "issue", "arm", "margins"]
  )
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [365, 365], "structures": [3, 3]}
  )
  first = app_corrected.summarize(pd.DataFrame(rows), draws, checks, k=3)[
    "a1_paired_first"
  ].set_index(["primary", "reference"])
  assert set(first.index) == {
    ("chain", "chain-first"),
    ("vine-orders", "vine-orders-first"),
  }
  assert first.loc[
    ("chain", "chain-first"), "primary_minus_reference"
  ] == pytest.approx(-0.25)
  assert first.loc[
    ("vine-orders", "vine-orders-first"), "primary_minus_reference"
  ] == pytest.approx(-0.5)
  assert first.loc[("chain", "chain-first"), "n_cases"] == 4


def _logs(arms: dict[str, float]) -> pd.DataFrame:
  """Log-score rows of two stations and two days, ``value + station``."""
  return pd.DataFrame(
    [
      {
        "station": station,
        "context_length": 730,
        "issue": day,
        "arm": arm,
        "copula_logpdf": 0.0,
        "joint_nll": value + station,
      }
      for station in (0, 1)
      for day in ("2021-01-01", "2021-01-02")
      for arm, value in arms.items()
    ]
  )


def test_each_member_reads_the_correction_less_its_copula() -> None:
  """A member's log score must be corrected independence less its copula.

  ``members.csv`` holds the copula's log density alone, so reading it as a
  log score, or adding the correction twice, would misplace every member
  against its mixture; a chain's member must also keep its order's name.
  """
  logs = _logs({"independence": 6.0, "chain": 5.0})
  members = pd.DataFrame(
    [
      {
        "station": station,
        "context_length": 730,
        "issue": day,
        "arm": "chain",
        "member": member,
        "described": described,
        "copula_logpdf": density,
      }
      for station in (0, 1)
      for day in ("2021-01-01", "2021-01-02")
      for member, described, density in (
        (0, "[1, 2, 3]", 0.75),
        (1, "[2, 3, 1]", 1.5),
      )
    ]
  )
  table = app_corrected.members_table(logs, members).set_index("member")
  assert set(table.index) == {"[1, 2, 3]", "[2, 3, 1]"}
  # Station 0: independence 6, member 6 - 0.75; station 1 adds one.
  assert table.loc["[1, 2, 3]", "mean"] == pytest.approx(5.75)
  assert table.loc["[1, 2, 3]", "mixture_minus_member"] == pytest.approx(-0.25)
  assert table.loc["[2, 3, 1]", "mixture_minus_member"] == pytest.approx(0.5)
  assert (table["stations"] == 2).all()
  assert (table["decomposition"] == "chain").all()


def test_same_margins_pairs_the_chain_and_vine_with_each_constant() -> None:
  """The same-margins table must hold chain and vine-orders less constants.

  Section 4 reads the dependence alone against the constant copulas; a
  missing pair, or the opposite sign, would leave that comparison out or
  flip it.
  """
  arms = {
    "independence": 4.0,
    "chain": 1.0,
    "vine-orders": 1.5,
    "constant-vine": 2.0,
    "constant-gaussian": 3.0,
  }
  draws = pd.DataFrame(
    [
      {
        "station": station,
        "context_length": 730,
        "issue": day,
        "arm": arm,
        "margins": "independence",
        "energy": value + station,
      }
      for station in (0, 1)
      for day in ("2021-01-01", "2021-01-02")
      for arm, value in arms.items()
    ]
  )
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [730, 730], "structures": [3, 3]}
  )
  same = app_corrected.summarize(_logs({"chain": 1.0}), draws, checks, k=3)[
    "a1_same_margins"
  ].set_index(["primary", "reference"])
  for arm in ("chain", "vine-orders"):
    for constant in ("constant-vine", "constant-gaussian"):
      assert same.loc[(arm, constant), "primary_minus_reference"] == (
        pytest.approx(arms[arm] - arms[constant])
      )


def test_the_chain_without_z_is_paired_with_each_constant_copula() -> None:
  """``a1_paired`` must hold chain-noz less each constant copula.

  The chain without the covariates is the paper's comparison with the
  constant copulas on the log score; without these rows it is missing.
  """
  logs = _logs(
    {
      "chain": 1.0,
      "chain-noz": 1.25,
      "constant-vine": 1.5,
      "constant-gaussian": 2.0,
    }
  )
  draws = pd.DataFrame(
    columns=["station", "context_length", "issue", "arm", "margins"]
  )
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [730, 730], "structures": [3, 3]}
  )
  paired = app_corrected.summarize(logs, draws, checks, k=3)[
    "a1_paired"
  ].set_index(["primary", "reference"])
  row = paired.loc[("chain-noz", "constant-vine")]
  assert row["primary_minus_reference"] == pytest.approx(-0.25)
  row = paired.loc[("chain-noz", "constant-gaussian")]
  assert row["primary_minus_reference"] == pytest.approx(-0.75)


def test_pit_spread_counts_the_stations_of_each_entry() -> None:
  """The spread must give the SD's mean, least and largest over stations.

  Reading one station's SD for all, or mixing the training and test days,
  would misstate how far the correction brings the PITs to uniform.
  """
  spread = pd.DataFrame(
    {
      "station": [0, 1, 0, 1],
      "context_length": [730] * 4,
      "source": ["corrected", "corrected", "margins", "margins"],
      "split": ["test"] * 4,
      "variable": [0] * 4,
      "rows": [10] * 4,
      "mean": [0.5] * 4,
      "sd": [0.28, 0.30, 0.20, 0.26],
    }
  )
  logs = _logs({"chain": 1.0})
  draws = pd.DataFrame(
    columns=["station", "context_length", "issue", "arm", "margins"]
  )
  checks = pd.DataFrame(
    {"station": [0, 1], "context_length": [730, 730], "structures": [3, 3]}
  )
  table = app_corrected.summarize(logs, draws, checks, k=3, spread=spread)[
    "pit_spread"
  ].set_index("source")
  assert table.loc["corrected", "sd_mean"] == pytest.approx(0.29)
  assert table.loc["margins", "sd_min"] == pytest.approx(0.20)
  assert table.loc["margins", "sd_max"] == pytest.approx(0.26)
  assert (table["stations"] == 2).all()
