"""The study runner's forecasting setting: one fit per series, scored ahead.

Hermetic: the truth is :class:`tests.experiments._study_dgp.ARSeriesTruth`,
the margins are :class:`~tests.conftest.ARForecaster`, which forecasts that
truth's law exactly, and the copulas a forecaster of the standard normal,
which on the probit scale is the independence copula the truth has.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import (
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  forecast_at,
  mixture_log_density,
  registry,
)
from npcc.experiments._study import RunConfig
from npcc.experiments.dgps import sobol_test_points
from npcc.experiments.study import constant as study_constant
from npcc.experiments.study import runner
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study.config import (
  NATIVE_LEVEL_PRESETS,
  DgpSpec,
  ForecastingSpec,
  History,
  ReferenceArm,
  StudyConfig,
)
from tests.conftest import ARForecaster
from tests.experiments import _study_dgp

TRUTHS = runner.Truths(
  draw_dgp=_study_dgp.draw_dgp,
  test_points=sobol_test_points,
  draw_series=_study_dgp.draw_series,
)

N_TRAIN = 60
TEST_STEPS = 20


class NormalForecaster(ARForecaster):
  """Forecasts ``Normal(0, 1)`` whatever the history: independence."""

  phi = 0.0
  beta = 0.0


@pytest.fixture
def forecasters(register_ar_forecaster: None) -> Iterator[None]:
  """Register ``"normal-forecaster"`` beside ``"ar-forecaster"``."""
  registry.register_backend(
    "normal-forecaster",
    NormalForecaster,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )
  try:
    yield
  finally:
    registry._REGISTRY.pop("normal-forecaster", None)


def _config(**changes: Any) -> StudyConfig:
  base = StudyConfig(
    name="s3-unit",
    settings=("forecasting",),
    dims=(3,),
    ns=(N_TRAIN,),
    reps=1,
    backends=("ar-forecaster",),
    copula_backends=("normal-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    k_max=5,
    sample_draws=6,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=TEST_STEPS),
    device="cpu",
  )
  return replace(base, **changes)


def _fit(config: StudyConfig, **changes: Any) -> runner.FittedCell:
  cell = replace(config.cells()[0], **changes)
  return runner.fit_cell(cell, config, base_seed=1, device="cpu", truths=TRUTHS)


def _scores(fitted: runner.FittedCell, config: StudyConfig) -> pd.DataFrame:
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  return pd.DataFrame(rows[runner.TABLES.index("scores")])


@pytest.mark.usefixtures("forecasters")
@pytest.mark.parametrize("history", ["pit", "pit+original"])
def test_a_correctly_specified_forecaster_has_no_divergence(
  history: History,
) -> None:
  """Forecasting the truth's own law must score a divergence of zero.

  Every regression forecasts its step's exact one-step law, so the copula
  divergence of every arm and mixture size vanishes, and so does the joint
  one at every test step whose true transforms lie inside the forecasters'
  outermost levels, 0.01 and 0.99; beyond them, the read-out's exponential
  tails are not the normal's. A test step scored off a forecast that saw its
  response, one read off another step's forecast, or a truth evaluated at
  the wrong step would not vanish. With the original-scale past as a
  past-only covariate, the forecasters read the known covariate first all
  the same.
  """
  spec = ForecastingSpec(
    context_lengths=(8,), test_steps=TEST_STEPS, history=history
  )
  config = _config(forecasting=spec)
  fitted = _fit(config)
  rows, (_, pointwise) = runner.score_cell(fitted, config, base_seed=1)
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  assert set(scores["n_test"]) == {TEST_STEPS}
  assert set(scores["decomposition"]) == {"chain", "vine", "independence"}
  copula = scores[scores["metric"] == "copula_kl"]
  assert np.abs(copula["value"]).max() < 1e-8
  u = fitted.test.u_true
  inside = ((u > 0.01) & (u < 0.99)).all(dim=1).numpy()
  assert inside.sum() >= TEST_STEPS // 2
  ratios = pointwise["log_ratio"].to_numpy().reshape(-1, TEST_STEPS)
  assert np.abs(ratios[:, inside]).max() < 1e-5
  joint = scores[scores["metric"] == "kl"]
  assert np.abs(joint["value"]).max() < 0.02
  width = 1 + (3 if history == "pit+original" else 0)
  assert fitted.x.shape == (N_TRAIN + TEST_STEPS, width)


@pytest.mark.usefixtures("forecasters")
def test_a_misspecified_forecaster_has_a_positive_divergence() -> None:
  """A forecaster of the wrong law must score a clearly positive divergence.

  Without it, a zero in the test above could come from a score that never
  reads the estimate.
  """
  config = _config(dgps=(DgpSpec("ar", "ar", params={"phi": 0.0}),))
  scores = _scores(_fit(config), config)
  joint = scores[scores["metric"] == "kl"]
  assert (joint["value"] > 0.05).all()


@pytest.mark.usefixtures("forecasters")
def test_the_scores_are_the_prequential_densities_of_one_fit() -> None:
  """The joint score must be the arm's prequential test density.

  The margins' ``fitted_logpdf`` and the members' own give the one-step log
  density of each test step from the one fit; scoring members other than the
  mixture's, or rows other than the test steps, would differ from it. A vine
  member's is the product of its pairs' averages, which the finished cells
  store under the arm's name, not its mixture over the orders.
  """
  config = _config(
    dgps=(DgpSpec("ar", "ar", params={"phi": 0.3}),),
    copula_backends=("ar-forecaster",),
  )
  fitted = _fit(config)
  scores = _scores(fitted, config)
  assert fitted.test_rows is not None
  for arm in fitted.arms:
    if not arm.members:
      continue
    dist = RosenblattDist(RosenblattMixture(arm.members), fitted.margins)
    members = [
      m.fitted_pair_average_logpdf()
      if isinstance(m, RosenblattVinecop)
      else m.fitted_logpdf()
      for m in arm.members
    ]
    margins = [m.fitted_logpdf() for m in fitted.margins]
    joint = mixture_log_density(torch.stack(members)) + torch.stack(
      margins
    ).sum(dim=0)
    logs = joint[fitted.test_rows]
    own = dist.fitted_logpdf()[fitted.test_rows]
    same = torch.allclose(own, logs, rtol=1e-6)
    assert same == (arm.decomposition != "vine")
    want = float((fitted.test.true_logpdf - logs).mean())
    k = len(arm.members)
    row = scores[
      (scores["decomposition"] == arm.decomposition)
      & (scores["k"] == k)
      & (scores["metric"] == "kl")
    ]
    assert float(row["value"].iloc[0]) == pytest.approx(want, rel=1e-10)


@pytest.mark.usefixtures("forecasters")
def test_only_the_training_rows_choose_the_structures(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Vine structures must be chosen on the steps before the test part.

  A structure chosen with the test steps in view would have seen the
  responses it is scored on.
  """
  seen: list[torch.Tensor] = []

  def recording(original: Any) -> Any:
    def record(u: torch.Tensor, *args: Any) -> Any:
      seen.append(u)
      return original(u, *args)

    return record

  for name in ("select_structure", "weighted_random_structure"):
    monkeypatch.setattr(runner, name, recording(getattr(runner, name)))
  fitted = _fit(_config())
  assert len(seen) >= 3
  for u in seen:
    torch.testing.assert_close(u, fitted.u[:N_TRAIN], equal_nan=True)


@pytest.mark.usefixtures("forecasters")
def test_a_three_variable_vine_mixture_holds_three_members() -> None:
  """At ``d = 3`` the vine mixture must hold the three vines there are.

  Asked for five, it keeps every distinct one, and the members table must
  record three rather than pad the mixture with repeats, which would weigh
  some structures twice; the chain draws five of its six orders.
  """
  config = _config()
  fitted = _fit(config)
  held = {a.decomposition: len(a.members) for a in fitted.arms}
  assert held == {"chain": 5, "vine": 3, "independence": 0}
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  members = pd.DataFrame(rows[runner.TABLES.index("members")])
  assert (members["decomposition"] == "vine").sum() == 3
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  vine = scores[scores["decomposition"] == "vine"]
  assert sorted(set(vine["k"])) == [1, 2, 3]


@pytest.mark.usefixtures("forecasters")
def test_a_forecasting_cell_leaves_its_rows_and_timing() -> None:
  """A cell must leave its test steps, seeds and every timed step.

  A missing timing row undercounts S3's cost table; points without their
  series rows could not be paired across arms or with the truth.
  """
  config = _config()
  fitted = _fit(config)
  rows, (points, pointwise) = runner.score_cell(fitted, config, base_seed=1)
  assert list(points["row"]) == list(range(N_TRAIN, N_TRAIN + TEST_STEPS))
  held = sum(max(len(a.members), 1) for a in fitted.arms)
  assert len(pointwise) == held * TEST_STEPS
  cells = pd.DataFrame(rows[runner.TABLES.index("cells")])
  assert {"truth_seed", "series_seed", "torch_seed"} <= set(cells.columns)
  assert cells["context_length"].iloc[0] == 8
  assert cells["native_levels"].iloc[0] == "native"
  timing = pd.DataFrame(rows[runner.TABLES.index("timing")])
  labeled = timing.fillna({"decomposition": "-"})
  count = labeled.groupby(["step", "decomposition"]).size()
  assert count[("margin_fit", "-")] == 3
  for step in ("data", "truth_eval", "copula_data", "margin_eval", "score"):
    assert count[(step, "-")] == 1
  for arm in fitted.arms:
    if arm.members:
      for step in ("copula_fit", "copula_eval", "copula_eval_true"):
        assert count[(step, arm.decomposition)] == len(arm.members)
      assert count[("sample", arm.decomposition)] == 1


@pytest.mark.usefixtures("forecasters")
def test_a_study_named_for_another_faces_its_truths() -> None:
  """A study seeded by another's name must draw that study's series.

  S3b reruns S3's cells at other read-outs; paired with S3 only if each of
  its cells faces the same truth, series and members as S3's.
  """
  s3 = _config(name="s3")
  s3b = _config(name="s3b", seed_name="s3")
  other = _config(name="s3b")
  cell = s3.cells()[0]
  cell_b = replace(s3b.cells()[0], context_length=16)
  seeds = runner.cell_seeds(cell, s3, 1)
  paired = runner.cell_seeds(cell_b, s3b, 1)
  assert (seeds["truth"], seeds["series"]) == (
    paired["truth"],
    paired["series"],
  )
  assert runner.member_seed(cell, s3, 1, "vine") == runner.member_seed(
    cell_b, s3b, 1, "vine"
  )
  assert runner.cell_seeds(cell, other, 1)["series"] != seeds["series"]


@pytest.mark.usefixtures("forecasters")
def test_a_forecasting_study_runs_and_summarizes(tmp_path: Path) -> None:
  """A forecasting study must run, resume and pair its arms.

  Two context lengths are two arms of one series, paired against the
  reference at its own length; pairing against both would double-count.
  """
  spec = ForecastingSpec(context_lengths=(8, 12), test_steps=TEST_STEPS)
  config = _config(
    forecasting=spec,
    reps=2,
    sample_draws=0,
    reference=ReferenceArm(
      "ar-forecaster",
      "vine",
      copula_backend="normal-forecaster",
      context_length=12,
    ),
  )
  run = RunConfig(out=tmp_path, device="cpu", fmt="csv")
  tables, _ = runner.run_study(config, run, resume=True, truths=TRUTHS)
  again, _ = runner.run_study(config, run, resume=True, truths=TRUTHS)
  pd.testing.assert_frame_equal(tables["scores"], again["scores"])
  scores = tables["scores"]
  assert set(scores["context_length"]) == {8, 12}
  summary = runner.summarize_study(tables, config, out=tmp_path, fmt="csv")
  paired = summary["scores_summary"]
  ref = paired[
    (paired["decomposition"] == "vine")
    & (paired["context_length"] == 12)
    & (paired["k"] == 3)
  ]
  assert np.abs(ref["diff_mean"]).max() == pytest.approx(0.0, abs=1e-12)
  assert paired["diff_mean"].notna().all()
  assert not summary["timing_summary"].empty


@pytest.mark.usefixtures("forecasters")
def test_a_native_level_subset_reaches_every_regression() -> None:
  """Every margin, chain factor and pair direction must read the subset.

  S3b compares read-outs of the whole decomposition; a level left on the
  full grid would mix the two read-outs in one arm.
  """
  timesfm9 = NATIVE_LEVEL_PRESETS["timesfm9"]
  spec = ForecastingSpec(
    context_lengths=(8,), test_steps=TEST_STEPS, native_levels=(timesfm9,)
  )
  config = _config(forecasting=spec)
  fitted = _fit(config)
  assert fitted.cell.key.endswith("__timesfm9__r0")
  regressions: list[Any] = list(fitted.margins)
  for arm in fitted.arms:
    for member in arm.members:
      if isinstance(member, RosenblattChaincop):
        regressions += member.factors_
      else:
        for row in member.pair_copulas:
          for pair in row:
            regressions += [pair.v_given_ux_, pair.u_given_vx_]
  assert len(regressions) == 3 + 5 * 2 + 3 * 6
  for regression in regressions:
    assert regression.quantile_table_config.native_levels == timesfm9
  native = _fit(_config())
  assert not torch.equal(fitted.margin_logs, native.margin_logs)


def _arm(fitted: runner.FittedCell, label: str) -> runner.Arm:
  (arm,) = [a for a in fitted.arms if a.decomposition == label]
  return arm


@pytest.mark.usefixtures("forecasters")
def test_the_one_direction_output_is_read_off_the_series_fit() -> None:
  """A forecasting cell's ``vine-onedir`` must be its members' sampler density.

  At the margins' transforms it is each member's product of the sampler's
  directions, read off the prequential pass at the test steps, and at the
  true transforms the same product under each test step's own forecast.
  Asking for it must leave every other arm as a cell without it scores
  them, bit for bit, or the cells computed before it would no longer pair
  with the cells computed after.
  """
  plain_config = _config(copula_backends=("ar-forecaster",))
  config = replace(plain_config, outputs={"vine": ("onedir",)})
  fitted = _fit(config)
  plain = _fit(plain_config)
  labels = [a.decomposition for a in fitted.arms]
  assert labels == ["chain", "vine", "vine-onedir", "independence"]
  for arm, old in zip(
    [a for a in fitted.arms if a.decomposition != "vine-onedir"],
    plain.arms,
    strict=True,
  ):
    assert torch.equal(arm.member_logs, old.member_logs)
    assert torch.equal(arm.true_pit_logs, old.true_pit_logs)
  onedir = _arm(fitted, "vine-onedir")
  rows = fitted.test_rows
  assert rows is not None
  x_test = fitted.test.x
  for j, member in enumerate(onedir.members):
    vine = cast("RosenblattVinecop", member)
    _, _, sampled = vine.fitted_logpdf_by_direction()
    assert torch.equal(onedir.member_logs[j], sampled.sum(dim=0)[rows])
    with forecast_at(rows):
      _, _, at_truth = vine.logpdf_by_direction(fitted.test.u_true, x=x_test)
    assert torch.equal(onedir.true_pit_logs[j], at_truth.sum(dim=0))
  vine_logs = _arm(fitted, "vine").member_logs
  assert (onedir.member_logs - vine_logs).abs().max() > 1e-3
  scores = _scores(fitted, config)
  assert "vine-onedir" in set(scores["decomposition"])


@pytest.mark.usefixtures("forecasters")
def test_the_recal_arm_keeps_its_recalibrated_pits(tmp_path: Path) -> None:
  """``recal_pits.npz`` must hold ``V = F(U | Z)`` off the recal factors.

  The constant copulas on recalibrated PITs are fitted on the training
  rows' ``V`` and scored at the test rows', at the fitted and at the true
  transforms. Each must be the recal arm's own factor CDF: at the fitted
  transforms the value its prequential pass read, at the true ones the
  factor's forecast of that row. A ``V`` read off another regression, off a
  forecast that saw its row, or on the test rows alone would not match.
  """
  config = _config(decompositions=("chain", "vine", "recal"))
  cell = config.cells()[0]
  cell_dir = tmp_path / cell.key
  runner.compute_cell(
    cell, config, base_seed=1, device="cpu", cell_dir=cell_dir, truths=TRUTHS
  )
  stored = runner.read_recal_pits(cell_dir)
  assert stored is not None
  fitted = _fit(config)
  recal = cast("RecalibratedIndependence", _arm(fitted, "recal").members[0])
  data = runner.read_copula_data(cell_dir)
  assert data is not None
  u = torch.from_numpy(data["u"])
  forecast = torch.stack([f.fitted_cdf() for f in recal.factors_], dim=1)
  finite = forecast.isfinite().all(dim=1)
  rows = torch.nonzero(finite).flatten()
  np.testing.assert_array_equal(stored["rows"], rows.numpy())
  # Training rows too, every one past the warm-ups.
  assert int(rows[0]) < N_TRAIN
  assert finite[int(rows[0]) :].all()
  assert finite.sum() < u.isfinite().all(dim=1).sum()
  np.testing.assert_array_equal(
    stored["test_rows"], np.arange(N_TRAIN, N_TRAIN + TEST_STEPS)
  )
  truth = cast("Any", fitted.truth)
  law = truth.one_step_law(fitted.y, fitted.x[:, : truth.p])
  u_true = law.margin_cdf(fitted.y).clamp(1e-10, 1.0 - 1e-10)
  np.testing.assert_array_equal(stored["u_true"], u_true.numpy())
  torch.testing.assert_close(
    torch.from_numpy(stored["u_true"])[N_TRAIN:], fitted.test.u_true
  )
  assert str(stored["copula_backend"]) == "normal-forecaster"
  for j, factor in enumerate(recal.factors_):
    fitted_v = torch.from_numpy(stored["v_fitted"][:, j])
    torch.testing.assert_close(
      fitted_v[finite], factor.fitted_cdf()[finite], rtol=0.0, atol=0.0
    )
    with forecast_at(rows):
      want = factor.cdf(u_true[rows, j], x=fitted.x[rows])
    true_v = torch.from_numpy(stored["v_true"][:, j])
    torch.testing.assert_close(true_v[rows], want, rtol=0.0, atol=0.0)
    assert true_v[~finite].isnan().all()


@pytest.mark.usefixtures("forecasters")
def test_the_constant_stage_reads_the_recal_pits_the_runner_wrote(
  tmp_path: Path,
) -> None:
  """The constant copulas on ``V`` must read the runner's own file.

  The constant stage fits them on the training steps' ``V`` and scores them
  at the test steps', fitted and true. Reading other keys than the runner
  writes fails every S3 cell; taking the training rows past the first test
  step, or keeping a warm-up row, fits them on test points or on gaps.
  """
  config = _config(decompositions=("chain", "vine", "recal"))
  cell = config.cells()[0]
  cell_dir = tmp_path / cell.key
  runner.compute_cell(
    cell, config, base_seed=1, device="cpu", cell_dir=cell_dir, truths=TRUTHS
  )
  stored = runner.read_recal_pits(cell_dir)
  assert stored is not None
  read = study_constant.read_recal_pits(cell_dir / study_constant.RECAL_PITS)
  v = stored["v_fitted"][:N_TRAIN]
  np.testing.assert_array_equal(read.train, v[np.isfinite(v).all(axis=1)])
  assert 0 < len(read.train) < N_TRAIN
  test_rows = np.arange(N_TRAIN, N_TRAIN + TEST_STEPS)
  np.testing.assert_array_equal(read.test, stored["v_fitted"][test_rows])
  assert read.test_true is not None
  np.testing.assert_array_equal(read.test_true, stored["v_true"][test_rows])


@pytest.mark.usefixtures("forecasters")
def test_the_stored_copula_data_are_the_pits_the_copulas_got(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """``copula_data.npz`` must hold the very PITs every copula was fitted on.

  The constant copulas of S3 are fitted later on a cell's training PITs,
  read back from this file. PITs read again from the margins, or a copy
  that lost the warm-up rows' gaps, would hand them other data than the
  chain and the vine got.
  """
  seen: list[torch.Tensor] = []
  fit = runner.RosenblattVinecop.fit

  def recording(self: Any, u: Any, *args: Any, **kwargs: Any) -> Any:
    seen.append(torch.as_tensor(u).detach().cpu().clone())
    return fit(self, u, *args, **kwargs)

  monkeypatch.setattr(runner.RosenblattVinecop, "fit", recording)
  config = _config()
  cell = config.cells()[0]
  cell_dir = tmp_path / cell.key
  runner.compute_cell(
    cell, config, base_seed=1, device="cpu", cell_dir=cell_dir, truths=TRUTHS
  )
  data = runner.read_copula_data(cell_dir)
  assert data is not None
  stored = torch.from_numpy(data["u"])
  assert stored.shape == (N_TRAIN + TEST_STEPS, 3)
  assert stored[:N_TRAIN].isnan().any()
  assert len(seen) == 3
  for u in seen:
    torch.testing.assert_close(u, stored, rtol=0.0, atol=0.0, equal_nan=True)
