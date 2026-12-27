"""The copula step on corrected PITs, and its S3 command.

Every regression is a hermetic backend: ``linear-gaussian`` for the tabular
learner, ``ar-forecaster`` for the chronological one, and a memorizing
backend that gives itself away when it reads a row it was fitted on.
"""

from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import (
  FitControlsRosenblattVinecop,
  draw_orders,
  forecast_at,
  registry,
)
from npcc.core._crossfit import fold_assignment
from npcc.core.margin import MarginOptions
from npcc.experiments.constant import log_mean_exp, structure_json
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  NOZ_CHAIN,
  ROUND_TRIP_TOLERANCE,
  VINE_ARM,
  CopulaData,
  CorrectedFit,
  CorrectedSettings,
  fit_corrected,
  fold_nesting,
  tabular_controls,
)
from npcc.experiments.study._recal import RecalibratedIndependence
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import (
  DgpSpec,
  ForecastingSpec,
  StudyConfig,
)
from npcc.experiments.study.corrected import (
  RULE_COLUMNS,
  S3A_COLUMNS,
  TIMES_NOTE,
  TRUTH_COVARIATES,
  CorrectedCell,
  check_truth,
  covariate_truth,
  truth_scores,
)
from npcc.experiments.study.corrected import main as corrected_main
from npcc.experiments.study.corrected import tables as study_tables
from npcc.experiments.study.runner import (
  DGPS,
  _draw_structures,
  _series_design,
  cell_seeds,
  resolve_cells,
)
from npcc.experiments.summary.collect import collect

from ..conftest import LinearGaussianBackend

ROOT = Path(__file__).resolve().parents[2]
S1_CONFIG = ROOT / "configs" / "study_s1.toml"
CPU = torch.device("cpu")
pytestmark = pytest.mark.usefixtures("register_linear_gaussian_backend")


class MemorizingBackend(LinearGaussianBackend):
  """:class:`LinearGaussianBackend` that reads a row it was fitted on exactly.

  At a query whose features equal a fitted row's, it predicts that row's own
  response as the median, so the row's PIT is exactly one half; elsewhere it
  is the linear regression. A training value read in sample shows as 0.5.
  """

  _seen_rows: torch.Tensor
  _responses: torch.Tensor

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    super()._fit_model(x, z)
    self._seen_rows, self._responses = x.clone(), z.clone()

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    quantiles = super()._predict_quantiles(x, alphas)
    same = (x[:, None, :] == self._seen_rows[None, :, :]).all(dim=2)
    seen = same.any(dim=1)
    mean = quantiles.mean(dim=1, keepdim=True)
    own = self._responses[same.float().argmax(dim=1)].unsqueeze(1)
    return torch.where(seen[:, None], quantiles - mean + own, quantiles)


@pytest.fixture
def register_memorizing_backend() -> Any:
  """Register :class:`MemorizingBackend` as ``"memorizing"``."""

  def factory(**kwargs: object) -> MemorizingBackend:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return MemorizingBackend(**cast("MarginOptions", margin))

  registry.register_backend("memorizing", factory)
  try:
    yield
  finally:
    registry._REGISTRY.pop("memorizing", None)


def _controls(backend: str = "linear-gaussian") -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend=backend, transform="probit", device="cpu"
  )


def _data(
  d: int = 3, t: int = 260, n_test: int = 40, seed: int = 0
) -> CopulaData:
  """PITs that depend on each other and on ``Z``, a 10-day warm-up."""
  gen = np.random.default_rng(seed)
  x = gen.normal(size=(t, 2))
  z = gen.normal(size=(t, d)) + 0.8 * x[:, [0]]
  z[:, 1:] += 0.6 * z[:, [0]]
  u = torch.special.ndtr(torch.as_tensor(z / z.std(axis=0))).numpy()
  u[:10] = np.nan
  rows = np.arange(t - n_test, t)
  u_true = torch.special.ndtr(torch.as_tensor(gen.normal(size=(n_test, d))))
  return CopulaData(
    u=u,
    x=x,
    train=np.arange(t) < t - n_test,
    test=rows,
    u_true=u_true.numpy(),
  )


def _settings(d: int, **kwargs: Any) -> CorrectedSettings:
  orders = tuple(tuple(o) for o in draw_orders(d, list(range(5))))
  return CorrectedSettings(
    controls=kwargs.pop("controls", None) or _controls(),
    orders=orders,
    structure_seed=7,
    **kwargs,
  )


def _fit(d: int = 3, **kwargs: Any) -> CorrectedFit:
  data = kwargs.pop("data", None) or _data(d)
  return fit_corrected(
    data, _settings(d, **kwargs), device=CPU, timer=StepTimer(CPU, {})
  )


@pytest.mark.usefixtures("register_memorizing_backend")
def test_the_correction_is_read_out_of_fold() -> None:
  """No training row's corrected PIT may come from a fit that saw that row.

  The copulas are fitted on the correction's values at the training days.
  Read in sample, each would be the correction's answer at its own
  response, uniform by construction, and every copula would be fitted on
  PITs flatter than the test year's. The memorizing backend puts a row it
  was fitted on at exactly one half: in sample every value is, out of fold
  none is.
  """
  data = _data(3)
  fit = _fit(3, data=data, controls=_controls("memorizing"), arms=())
  assert not (np.abs(fit.v_train - 0.5) < 1e-9).any()
  rows = data.fitted_rows
  in_sample = RecalibratedIndependence(3, device=CPU)
  in_sample.fit(
    torch.as_tensor(data.u[rows]),
    replace(_controls("memorizing"), pit_folds=1),
    x=torch.as_tensor(data.x[rows]),
  )
  read = torch.stack([f.fitted_cdf() for f in in_sample.factors_], dim=1)
  np.testing.assert_allclose(read.numpy(), 0.5, atol=1e-9)


@pytest.mark.parametrize("n", [137, 200, 263])
def test_the_ten_folds_split_the_five(n: int) -> None:
  """Each of the vine's ten folds must lie inside one of the correction's five.

  The vine's h-functions are read over ten folds and the correction over
  five; nested, the chain rule is what the five-fold test certified and the
  vine is S1's folds10. Folds are dealt by position in one permutation, so
  nesting holds for any ``n`` on the same distinct rows in the same order,
  and fails when a duplicated row or another row order changes the
  permutation -- the two faults the check must catch.
  """
  gen = np.random.default_rng(n)
  rows = gen.normal(size=(n, 3))
  other = np.concatenate([rows[:, :2], gen.uniform(size=(n, 2))], axis=1)
  assert fold_nesting(rows, other, 5, 10)["nested"]
  duplicated = rows.copy()
  duplicated[5] = duplicated[3]
  broken = fold_nesting(duplicated, other, 5, 10)
  assert broken["outer_duplicates"] == 1 and not broken["nested"]
  # The vine's rows in another order: each day's fold is then dealt by its
  # new position, so read back by day the partition no longer nests.
  order = gen.permutation(n)
  dealt = fold_assignment(torch.as_tensor(other[order]), 10).numpy()
  by_day = np.empty(n, dtype=np.int64)
  by_day[order] = dealt
  outer = fold_assignment(torch.as_tensor(rows), 5).numpy()
  assert any(np.unique(outer[by_day == f]).size > 1 for f in range(10))


def test_the_fit_checks_the_nesting_on_its_own_rows() -> None:
  """A fit must record the fold check on the series' rows, and pass it.

  The nesting depends on the rows each regression is given, so it is
  checked on the cell's own correction and vine rows; a fit that skipped
  it could run the vine on another partition unnoticed.
  """
  fit = _fit(3, arms=(VINE_ARM,))
  folds = fit.info["folds"]
  assert folds == {
    "correction": 5,
    "hfunc": 10,
    "nested": True,
    "outer_duplicates": 0,
    "inner_duplicates": 0,
  }


@pytest.mark.parametrize("d", [3, 5])
def test_the_copula_kl_holds_no_correction(d: int) -> None:
  """At the true PITs, every arm's score must be its copula factor alone.

  The correction belongs to the margins: at the true PITs, the copula is
  read at the true PITs themselves, never through the correction, and
  without the correction's density, the constant copulas' alike. With a
  correction that moves the PITs, a score holding it would differ.
  """
  data = _data(d)
  fit = _fit(d, data=data)
  assert np.abs(fit.correction_logs).max() > 1e-2
  assert data.u_true is not None
  u_true = np.clip(data.u_true, 1e-6, 1 - 1e-6)
  chain_true = fit.arms[CHAIN].true
  vine_true = fit.arms[CONSTANT_VINE].true
  assert chain_true is not None and vine_true is not None
  z = torch.as_tensor(data.x[data.test])
  true_joint = np.zeros(len(data.test))
  true_copula = np.linspace(-0.5, 0.5, len(data.test))
  cell = CorrectedCell(
    _cell(d), fit, np.zeros((len(data.test), d)), (true_joint, true_copula)
  )
  read = {(a[0], a[1]): a for a in cell.arms()}
  with torch.inference_mode():
    for j, member in enumerate(fit.members[CHAIN]):
      at = member.logpdf(torch.as_tensor(u_true), x=z).numpy()
      np.testing.assert_allclose(chain_true[j], at, atol=1e-12)
    corrected = fit.correction
    assert corrected is not None
    v_true = corrected.rosenblatt(torch.as_tensor(u_true), x=z).numpy()
    chain = fit.members[CHAIN][0].logpdf(torch.as_tensor(v_true), x=z)
  assert np.abs(chain_true[0] - chain.numpy()).max() > 1e-3
  constant = fit.constant
  assert constant is not None
  np.testing.assert_allclose(vine_true, constant.member_logpdf(u_true))
  for (decomposition, _), (_, _, _, copula) in read.items():
    assert copula is not None
    if decomposition in ("recal", "independence"):
      np.testing.assert_allclose(copula, -true_copula[None])
  copula = read[("constant", "recal-gaussian")][3]
  assert copula is not None
  np.testing.assert_allclose(
    copula[0], constant.gaussian.logpdf(u_true) - true_copula
  )


def _cell(d: int) -> Any:
  (cell,) = resolve_cells(_config(d), 317)
  return cell


def _config(d: int) -> StudyConfig:
  return StudyConfig(
    name="s3-corrected-unit",
    settings=("forecasting",),
    dims=(d,),
    ns=(160,),
    reps=1,
    backends=("timesfm",),
    dgps=(DgpSpec("seasonal", "seasonal"),),
    forecasting=ForecastingSpec(context_lengths=(365,), test_steps=30),
    device="cpu",
  )


@pytest.mark.parametrize("d", [3, 5])
def test_the_vines_share_structures_selected_on_v(d: int) -> None:
  """The vine and the constant vine must hold the same structures, from ``V``.

  The two vines are compared as estimators on one set of structures, so a
  constant vine on other structures would confound the copula with the
  graph; and the structures are selected and drawn on the corrected
  training PITs, Dissmann's first, at the cell's vine seed.
  """
  fit = _fit(d)
  constant = fit.constant
  assert constant is not None
  vines = fit.members["vine-folds10"]
  assert len(vines) == len(constant.members) == len(fit.structures)
  for vine, member, structure in zip(
    vines, constant.members, fit.structures, strict=True
  ):
    expected = np.asarray(structure.matrix)
    np.testing.assert_array_equal(np.asarray(vine.matrix), expected)
    np.testing.assert_array_equal(np.asarray(member.structure.matrix), expected)
  drawn = _draw_structures(
    torch.as_tensor(fit.v_train), 5, 7, StepTimer(CPU, {}), "x", "vine"
  )
  assert [structure_json(s) for s in drawn] == [
    structure_json(s) for s in fit.structures
  ]
  assert fit.arms[CONSTANT_VINE].described == [
    structure_json(s) for s in fit.structures
  ]


@pytest.mark.parametrize("d", [3, 5])
def test_every_k_is_read_from_the_stored_members(d: int) -> None:
  """Each arm's mixture of its first ``k`` members must be scored, every ``k``.

  A single order, a single structure and ``K = 1`` to ``5`` are all read
  after the run from one fit, so every member's log densities must be
  stored and ``scores`` must hold each ``k``'s mixture, the log-mean-exp of
  the first ``k`` members' log ratios.
  """
  data = _data(d)
  fit = _fit(d, data=data)
  n = len(data.test)
  cell = CorrectedCell(
    _cell(d),
    fit,
    np.zeros((n, d)),
    (np.zeros(n), np.zeros(n)),
  )
  scores = pd.DataFrame(cell.score_rows())
  pointwise = cell.pointwise()
  structures = len(fit.structures)
  expected = {
    CHAIN: 5,
    NOZ_CHAIN: 5,
    "vine-folds10": structures,
    "vine-folds10-onedir": structures,
    "vine-folds10-orders": structures,
  }
  for arm, k in expected.items():
    mine = scores[(scores["decomposition"] == arm) & (scores["metric"] == "kl")]
    assert sorted(mine["k"]) == list(range(1, k + 1))
    rows = pointwise[pointwise["decomposition"] == arm]
    ratios = rows.pivot(
      index="member", columns="test_index", values="log_ratio"
    )
    for kk in range(1, k + 1):
      value = float(-log_mean_exp(ratios.to_numpy()[:kk]).mean())
      got = mine[mine["k"] == kk]["value"].iloc[0]
      assert got == pytest.approx(value, rel=1e-12)
  if d == 5:
    assert structures == 5


def test_draws_go_back_through_the_correction() -> None:
  """A draw of ``V`` must map to PITs whose correction gives it back.

  A1's draws go from the copula to the margins' PITs through the
  correction's inverse given ``Z``; an inverse read at another day's
  covariates, or the forward map, would put the draws on the wrong margins.
  """
  data = _data(3)
  fit = _fit(3, data=data, arms=(CHAIN, VINE_ARM, CONSTANT_GAUSSIAN))
  gen = np.random.default_rng(1)
  rows = np.repeat(data.test[:4], 25)
  levels = gen.uniform(0.01, 0.99, size=(len(rows), 3))
  members = gen.integers(0, 5, size=len(rows))
  for arm in (CHAIN, "vine-folds10-onedir", CONSTANT_GAUSSIAN, "independence"):
    v = fit.sample(arm, members % 3 if "vine" in arm else members, levels, rows)
    u, check = fit.invert_correction(v, rows)
    assert check["round_trip_max_abs_diff"] <= ROUND_TRIP_TOLERANCE
    assert np.abs(u - v).max() > 1e-3
    corrected = fit.correction
    assert corrected is not None
    back = corrected.rosenblatt(
      torch.as_tensor(u), x=torch.as_tensor(data.x[rows])
    ).numpy()
    np.testing.assert_allclose(back, v, atol=ROUND_TRIP_TOLERANCE)
  orders = gen.random(len(rows))
  v = fit.sample("vine-folds10-orders", members % 3, levels, rows, orders)
  assert ((v > 0) & (v < 1)).all()
  with pytest.raises(ValueError, match="has no sampler|to be drawn from"):
    fit.sample("vine-folds10", members % 3, levels, rows)


def test_a_probit_configuration_still_gives_identity_features(
  tmp_path: Path,
) -> None:
  """The copula step's features must be untransformed whatever a config says.

  S3's and A1's configurations name ``probit`` copula features for their
  time series learners; TabPFN-3's regressions in the chain and the vine
  take S1's, untransformed. Reading the setting from a probit file would
  change every factor and break the reproduction of the tested version.
  """
  text = S1_CONFIG.read_text().replace(
    "[study]\n", '[study]\nfeature_transform = "probit"\n', 1
  )
  path = tmp_path / "probit.toml"
  path.write_text(text)
  controls = tabular_controls(path, "linear-gaussian", CPU)
  assert controls.feature_transform == "identity"
  assert tabular_controls(S1_CONFIG, "linear-gaussian", CPU) == controls


@pytest.mark.usefixtures("register_ar_forecaster")
def test_a_chronological_learner_reads_its_own_pits_prequentially() -> None:
  """With a time series learner, the step must fit the stored PITs as A1 did.

  The branch that keeps TimesFM as the copula learner runs the same code:
  no correction, the whole series fitted, each test day read off its own
  one-step forecast -- the prequential density the fit made. A correction
  or a chain without ``Z`` asked of such a learner must be refused.
  """
  data = _data(3, t=200, n_test=20)
  controls = FitControlsRosenblattVinecop(
    backend="ar-forecaster",
    transform="probit",
    device="cpu",
    backend_kwargs={"context_length": 64},
  )
  fit = _fit(
    3,
    data=data,
    controls=controls,
    correct=False,
    arms=(CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN),
  )
  assert fit.correction is None
  np.testing.assert_array_equal(fit.correction_logs, 0.0)
  test = torch.as_tensor(data.test)
  for j, member in enumerate(fit.members[CHAIN]):
    chain = member.fitted_logpdf()[test].detach().numpy()
    np.testing.assert_allclose(fit.arms[CHAIN].fitted[j], chain, atol=1e-10)
  with pytest.raises(ValueError, match="correct must be False"):
    _settings(3, controls=controls)
  with pytest.raises(ValueError, match="window columns"):
    _settings(3, controls=controls, correct=False, arms=(NOZ_CHAIN,))
  rows = np.repeat(data.test[:2], 5)
  levels = np.full((len(rows), 3), 0.3)
  with forecast_at(torch.as_tensor(rows)):
    expected = fit.members[CHAIN][0].inverse_rosenblatt(
      torch.as_tensor(levels), x=torch.as_tensor(data.x[rows])
    )
  got = fit.sample(CHAIN, np.zeros(len(rows), int), levels, rows)
  np.testing.assert_allclose(got, expected.numpy())


PILOT_SCRIPT = ROOT / "scripts/paper/pilot_s3_tabular/pilot.py"


@pytest.mark.usefixtures("register_linear_gaussian_backend")
def test_the_chain_reproduces_the_pilots_version_d() -> None:
  """The chain and the constant vine must give the pilot's (d) factors.

  The run's numbers are those of the tested version only if the chain on
  corrected PITs is the pilot's ``d-tabpfn-raw`` -- same correction, folds,
  rows, orders and S1's controls unchanged -- and the constant vine on
  corrected PITs its ``constant-recal-vine-tabpfn`` on the same structures.
  A different row set, fold, clamp or feature transform would move them;
  the pilot's other controls name ``probit`` features, which must reach
  neither the chain nor the correction.
  """
  pilot: dict[str, Any] = runpy.run_path(str(PILOT_SCRIPT))
  d, t, n_test = 3, 260, 40
  data = _data(d, t=t, n_test=n_test)
  fit = _fit(d, data=data)
  rows = data.test
  u_true = data.u_true
  assert u_true is not None
  structures = [structure_json(s) for s in fit.structures]
  stored = pilot["Stored"](
    u=data.u,
    x=data.x,
    u_test=data.u[rows],
    margin_logs=np.zeros((n_test, d)),
    test_rows=rows,
    rng_cpu=torch.get_rng_state().numpy(),
    rng_cuda=np.zeros(0, np.uint8),
    v_fitted=data.u.copy(),
    v_true=data.u.copy(),
    u_true=np.concatenate([np.full((t - n_test, d), 0.5), u_true]),
    recal_test_rows=rows,
    points=pd.DataFrame({"test_index": np.arange(n_test)}),
    recal_fitted=np.zeros(n_test),
    recal_true=np.zeros(n_test),
    orders=[list(o) for o in draw_orders(d, list(range(5)))],
    structures=structures,
  )
  raw = replace(_controls(), pit_folds=5)
  assert raw.feature_transform == "identity"
  probit = replace(raw, feature_transform="probit")
  fitted, recal, _ = pilot["run_cell"](
    stored, data.x, probit, CPU, raw, ("d-tabpfn", "d-tabpfn-raw")
  )
  version = fitted["pilot-d-tabpfn-raw"]
  factors = fit.arms[CHAIN].factors_fitted
  assert factors is not None
  np.testing.assert_array_equal(factors, version.fitted)
  assert not np.array_equal(factors, fitted["pilot-d-tabpfn"].fitted)
  np.testing.assert_array_equal(fit.correction_logs, recal["fitted"])
  constant = fitted["constant-recal-vine-tabpfn"].fitted[:, 0, :]
  np.testing.assert_allclose(fit.arms[CONSTANT_VINE].fitted, constant)


def _stored_cell(d: int, root: Path) -> Any:
  """A stored S3 cell on the real seasonal design, its PITs synthetic."""
  config = _config(d)
  (cell,) = resolve_cells(config, 317)
  seeds = cell_seeds(cell, config, 317)
  _, _, x, rows, test = _series_design(
    cell, config, seeds, StepTimer(CPU, {}), DGPS
  )
  t = x.shape[0]
  gen = np.random.default_rng(d)
  z = gen.normal(size=(t, d)) + 0.5 * x.numpy()[:, [0]]
  z[:, 1:] += 0.5 * z[:, [0]]
  u = torch.special.ndtr(torch.as_tensor(z / z.std(axis=0))).numpy()
  u[:12] = np.nan
  dest = root / "cells" / cell.key
  dest.mkdir(parents=True)
  np.savez(
    dest / "copula_data.npz",
    u=u,
    x=x.numpy(),
    u_test=u[rows.numpy()],
    margin_logs=np.full((len(rows), d), -0.1),
    test_rows=rows.numpy(),
    rng_cpu=torch.get_rng_state().numpy(),
    rng_cuda=np.zeros(0, np.uint8),
  )
  points = pd.DataFrame(
    {
      "test_index": np.arange(len(rows)),
      "margin_logpdf": np.full(len(rows), -0.1 * d),
      "true_logpdf": test.true_logpdf.numpy(),
      "true_copula_logpdf": test.true_copula_logpdf.numpy(),
    }
  )
  points.to_csv(dest / "points.csv", index=False)
  return config, cell


@pytest.mark.usefixtures("register_linear_gaussian_backend")
@pytest.mark.parametrize("d", [3, 5])
def test_the_s3_command_writes_cells_the_summary_reads(
  d: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """One S3 cell, end to end: the command's tables, read by ``npcc-summary``.

  The command must refit nothing it reads, write every arm with its
  members, check its design against the stored cell, and leave tables that
  ``npcc-summary s3`` collects as S3's own cells. A table the summary cannot
  read would surface only after the real run.
  """
  stored = tmp_path / "stored"
  config, cell = _stored_cell(d, stored)
  config_path = tmp_path / "s3.toml"
  monkeypatch.setattr(
    "npcc.experiments.study.corrected.load_study", lambda _: config
  )
  out = tmp_path / "out"
  status = corrected_main(
    [
      "run",
      "--stored",
      str(stored),
      "--points",
      str(stored),
      "--config",
      str(config_path),
      "--s1-config",
      str(S1_CONFIG),
      "--base-seed",
      "317",
      "--d",
      str(d),
      "--reps",
      "0",
      "--copula-backend",
      "linear-gaussian",
      "--device",
      "cpu",
      "--out",
      str(out),
    ]
  )
  assert status == 0
  dest = out / "cells" / cell.key
  assert (dest / "DONE").exists()
  scores = pd.read_csv(dest / "scores.csv")
  arms = set(
    zip(scores["decomposition"], scores["copula_backend"], strict=True)
  )
  assert arms == {
    ("chain", "linear-gaussian"),
    ("chain-noz", "linear-gaussian"),
    ("vine-folds10", "linear-gaussian"),
    ("vine-folds10-onedir", "linear-gaussian"),
    ("vine-folds10-orders", "linear-gaussian"),
    ("constant", "recal-vine"),
    ("constant", "recal-gaussian"),
    ("recal", "linear-gaussian"),
    ("independence", "none"),
  }
  assert set(scores["metric"]) == {"kl", "copula_kl"}
  spread = pd.read_csv(dest / "corrected_pits.csv")
  assert len(spread) == 4 * d
  check = json.loads((dest / "check.json").read_text())
  assert check["folds"]["nested"]
  factors = pd.read_csv(dest / "factors.csv")
  assert set(factors["arm"]) == {CHAIN, NOZ_CHAIN}
  # Run again: a finished cell is left as it is.
  before = (dest / "scores.csv").stat().st_mtime_ns
  corrected_main(
    [
      "run",
      "--stored",
      str(stored),
      "--config",
      str(config_path),
      "--s1-config",
      str(S1_CONFIG),
      "--base-seed",
      "317",
      "--d",
      str(d),
      "--reps",
      "0",
      "--copula-backend",
      "linear-gaussian",
      "--device",
      "cpu",
      "--out",
      str(out),
    ]
  )
  assert (dest / "scores.csv").stat().st_mtime_ns == before
  collected = collect([out], fmt="csv", arms=["vine-folds10"])
  assert cell.key in set(collected.tables["scores"]["cell"])
  times = tmp_path / "a1_backend.csv"
  pd.DataFrame({"backend": ["timesfm"], "minutes_per_cell": [1.0]}).to_csv(
    times, index=False
  )
  assert (
    corrected_main(["table", "--out", str(out), "--times", str(times)]) == 0
  )
  s3a = pd.read_csv(out / "table_s3a.csv")
  assert list(s3a.columns) == list(S3A_COLUMNS)
  assert set(s3a["arm"]) == set(TABLE_ARMS)
  paired = pd.read_csv(out / "table_s3a_constant.csv")
  assert {"vine-orders - chain", "constant-vine - vine-orders"} <= set(
    paired["quantity"]
  )
  for name in (
    "table_s3a_pooled",
    "table_s3a_constant_pooled",
    "a1_backend_onedir",
    "a1_backend_orders",
  ):
    assert (out / f"{name}.csv").exists()
  spread = pd.read_csv(out / "pit_spread.csv")
  assert {"d", "backend", "context_length", "series", "sd_mean"} <= set(
    spread.columns
  )


#: The arms of the S3 tables on corrected PITs.
TABLE_ARMS = (
  "chain",
  "chain-noz",
  "vine-averaged",
  "vine-onedir",
  "vine-orders",
  "constant-vine",
  "constant-gaussian",
  "independence",
  "independence-uncorrected",
)


def test_the_s3_tables_pair_within_a_series_with_the_new_sign() -> None:
  """Each quantity must be the arm less its reference, within one series.

  The paper reads ``vine-orders - chain``, positive where the chain is the
  closer to the truth; the opposite sign, or a pairing across series or
  ``L``, would flip or blur every comparison. The gain over the corrected
  independence copula must be independence less the arm, and the
  uncorrected independence copula must keep a name of its own.
  """
  rows = []
  values = {"chain": 1.0, "vine-folds10-orders": 3.0, "recal": 6.0}
  for rep in (0, 1):
    for length in (365, 730):
      for decomposition, value in values.items():
        rows.append(
          {
            "cell": f"c{rep}{length}",
            "setting": "forecasting",
            "dgp": "seasonal",
            "d": 3,
            "n": 1460,
            "rep": rep,
            "backend": "timesfm",
            "context_length": length,
            "native_levels": "native",
            "decomposition": decomposition,
            "copula_backend": "tabpfn-quantiles",
            "k": 1,
            "metric": "kl",
            "value": value + rep + length / 1000,
          }
        )
      rows.append(
        {**rows[-1], "decomposition": "independence", "value": 9.0 + rep}
      )
  out = study_tables(pd.DataFrame(rows))
  s3a = out["table_s3a"].set_index(["context_length", "arm"])
  assert s3a.loc[(365, "vine-orders"), "gain_mean"] == pytest.approx(6.0 - 3.0)
  assert s3a.loc[(365, "independence-uncorrected"), "mean"] == 9.5
  paired = out["table_s3a_constant"].set_index(["context_length", "quantity"])
  entry = paired.loc[(730, "vine-orders - chain")]
  assert entry["mean"] == pytest.approx(2.0)
  assert entry["se"] == pytest.approx(0.0)
  assert entry["units"] == 2
  pooled = out["table_s3a_constant_pooled"].set_index("quantity")
  assert pooled.loc["chain - vine-orders", "mean"] == pytest.approx(-2.0)
  assert pooled.loc["chain - vine-orders", "units"] == 2
  # The correction's worth: corrected less uncorrected independence, per
  # series 6 + rep + L / 1000 - (9 + rep), pooled over L.
  worth = pooled.loc["independence - independence-uncorrected"]
  assert worth["mean"] == pytest.approx(-3.0 + 0.5475)
  assert worth["units"] == 2
  levels = out["table_s3a_pooled"].set_index("arm")
  # Each series averages its two L: rep 0 gives 1.5475, rep 1 2.5475.
  assert levels.loc["chain", "mean"] == pytest.approx(2.0475)


@pytest.mark.parametrize("d", [3, 5])
def test_the_truth_arm_reads_the_series_copula_given_the_covariates(
  d: int,
) -> None:
  """The truth arm must score ``log c(u | x) - log c(u | past)`` at true PITs.

  It is drawn again from the cell's seeds, so it must give the run's own
  copula given the past, and its covariate copula must mix the regimes at
  the stationary law at each test day. Its ``copula_kl`` is the negated
  mean log ratio, as every arm's; the opposite sign would read the truth as
  worse than the estimators it bounds.
  """
  config = _config(d)
  cell = _cell(d)
  frame = covariate_truth(config, cell, 317)
  seeds = cell_seeds(cell, config, 317)
  truth, _, _, rows, test = _series_design(
    cell, config, seeds, StepTimer(CPU, {}), DGPS
  )
  np.testing.assert_array_equal(frame["row"], rows.numpy())
  np.testing.assert_allclose(
    frame["true_copula_logpdf"], test.true_copula_logpdf.numpy()
  )
  u = test.u_true.numpy()
  days = rows.numpy()
  series = cast("Any", truth)
  comp = np.column_stack(
    [
      series.innovation_logpdf(u, days, k) + np.log(series.stationary[k])
      for k in (0, 1)
    ]
  )
  given = np.logaddexp(comp[:, 0], comp[:, 1])
  np.testing.assert_allclose(frame["covariate_copula_logpdf"], given)
  scores = truth_scores(frame)
  assert len(scores) == 1
  row = scores.iloc[0]
  assert row["decomposition"] == TRUTH_COVARIATES
  assert row["metric"] == "copula_kl"
  gap = test.true_copula_logpdf.numpy() - given
  assert row["value"] == pytest.approx(gap.mean())
  assert row["se"] == pytest.approx(gap.std(ddof=1) / np.sqrt(len(gap)))


def test_the_truth_is_checked_against_the_stored_points_alone() -> None:
  """A drawn truth that differs from the run's must be refused.

  A configuration or base seed other than the run's draws another series,
  whose truth arm would be compared with estimators fitted on a different
  one. Only the truth's columns are compared, so a table holding nothing
  else is enough.
  """
  frame = covariate_truth(_config(3), _cell(3), 317)
  columns = ["test_index", "true_copula_logpdf", "u_true_0", "u_true_1"]
  points = frame[[*columns, "u_true_2"]].sample(frac=1.0, random_state=0)
  gaps = check_truth(frame, points)
  assert gaps["true_copula_logpdf"] == 0.0
  shifted = points.assign(u_true_1=points["u_true_1"] + 1e-6)
  with pytest.raises(ValueError, match="must match the stored points"):
    check_truth(frame, shifted)
  # The first S3 run stored no true PITs: the log density alone is checked.
  first_run = points[["test_index", "true_copula_logpdf"]]
  assert set(check_truth(frame, first_run)) == {"true_copula_logpdf"}
  moved = first_run.assign(
    true_copula_logpdf=first_run["true_copula_logpdf"] + 1e-3
  )
  with pytest.raises(ValueError, match="must match the stored points"):
    check_truth(frame, moved)


def test_the_truth_command_writes_each_series_once(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The command must give one row per series, checked where points exist.

  The truth depends on the series alone: two cells of one series (two
  backends here) must give one row, not a duplicate that would double its
  weight in the mean. Where ``--points`` holds a cell of the series, the
  check is recorded.
  """
  config = replace(_config(3), backends=("timesfm", "tsicl"), reps=2)
  monkeypatch.setattr(
    "npcc.experiments.study.corrected.load_study", lambda _: config
  )
  cells = resolve_cells(config, 317)
  assert len(cells) == 4
  first = covariate_truth(config, cells[0], 317)
  dest = tmp_path / "points" / "cells" / cells[0].key
  dest.mkdir(parents=True)
  first.to_csv(dest / "points.csv", index=False)
  out = tmp_path / "truth"
  status = corrected_main(
    [
      "truth-covariates",
      "--config",
      str(tmp_path / "s3.toml"),
      "--base-seed",
      "317",
      "--d",
      "3",
      "--reps",
      "0-1",
      "--points",
      str(tmp_path / "points"),
      "--out",
      str(out),
    ]
  )
  assert status == 0
  scores = pd.read_csv(out / "truth_covariates.csv")
  assert sorted(scores["rep"]) == [0, 1]
  record = json.loads((out / "truth_covariates.json").read_text())
  assert list(record["checks"]) == [f"d3-r{cells[0].rep}"]
  summary = pd.read_csv(out / "truth_covariates_summary.csv")
  assert summary["units"].tolist() == [2]
  assert summary["mean"].iloc[0] == pytest.approx(scores["value"].mean())


def test_the_truth_arm_joins_every_entry_of_its_series() -> None:
  """The truth arm must stand in every ``copula_kl`` entry of its series.

  It depends on the series alone, so each ``L`` and backend of the series
  reads the same value, and ``kl`` never holds it: the truth given the
  covariates has no margins of its own. ``X - truth-covariates`` must be
  the arm less the truth within a series, and a series the truth lacks
  must be refused rather than averaged over fewer series.
  """
  rows = []
  for rep in (0, 1):
    for length in (365, 730):
      for metric in ("kl", "copula_kl"):
        for decomposition, value in (("chain", 1.0), ("recal", 4.0)):
          rows.append(
            {
              "cell": f"c{rep}{length}",
              "setting": "forecasting",
              "dgp": "seasonal",
              "d": 3,
              "n": 1460,
              "rep": rep,
              "backend": "timesfm",
              "context_length": length,
              "native_levels": "native",
              "decomposition": decomposition,
              "copula_backend": "tabpfn-quantiles",
              "k": 1,
              "metric": metric,
              "value": value + rep,
            }
          )
  truth = pd.DataFrame(
    {
      "setting": "forecasting",
      "dgp": "seasonal",
      "d": 3,
      "n": 1460,
      "rep": [0, 1],
      "decomposition": TRUTH_COVARIATES,
      "copula_backend": "none",
      "k": 1,
      "metric": "copula_kl",
      "n_test": 365,
      "value": [0.25, 0.75],
      "se": 0.01,
    }
  )
  out = study_tables(pd.DataFrame(rows), truth=truth)
  s3a = out["table_s3a"].set_index(["context_length", "arm", "metric"])
  entry = s3a.loc[(365, TRUTH_COVARIATES, "copula_kl")]
  assert entry["mean"] == pytest.approx(0.5)
  assert entry["units"] == 2
  assert (TRUTH_COVARIATES, "kl") not in {(a, m) for _, a, m in s3a.index}
  paired = out["table_s3a_constant"].set_index(
    ["context_length", "metric", "quantity"]
  )
  chain = paired.loc[(730, "copula_kl", f"chain - {TRUTH_COVARIATES}")]
  # Per series 1 + rep - truth: 0.75 and 1.25.
  assert chain["mean"] == pytest.approx(1.0)
  assert chain["units"] == 2
  assert not chain["below_2se"]
  with pytest.raises(ValueError, match="every series"):
    study_tables(pd.DataFrame(rows), truth=truth[truth["rep"] == 0])


def _rule_scores(reps: range = range(3, 13)) -> pd.DataFrame:
  """S3 rows at d = 3 for the learner rule, with a constant arm to ignore.

  Per series, the joint KL is ``timesfm`` 1 with ``vine-orders`` and 2
  with ``vine-onedir`` (its onedir vine reads 3), ``tsicl`` 1.1 give or
  take 0.5 by replicate, and ``timestral`` 2; every value also adds
  ``L / 1000``.
  """
  base = {
    "timesfm": {"chain": 1.0, "orders": 1.0, "onedir": 3.0},
    "tsicl": {"chain": 1.1, "orders": 1.1, "onedir": 1.1},
    "timestral": {"chain": 2.0, "orders": 2.0, "onedir": 2.0},
  }
  rows = []
  for backend, arms in base.items():
    for rep in reps:
      swing = (0.5 if rep % 2 else -0.5) if backend == "tsicl" else 0.0
      for length in (365, 730):
        common = {
          "cell": f"{backend}{rep}{length}",
          "setting": "forecasting",
          "dgp": "seasonal",
          "d": 3,
          "n": 1460,
          "rep": rep,
          "backend": backend,
          "context_length": length,
          "native_levels": "native",
          "copula_backend": "tabpfn-quantiles",
          "k": 5,
          "metric": "kl",
        }
        shift = swing + length / 1000
        rows.append(
          {**common, "decomposition": "chain", "value": arms["chain"] + shift}
        )
        for output in ("orders", "onedir"):
          rows.append(
            {
              **common,
              "decomposition": f"vine-folds10-{output}",
              "value": arms[output] + shift,
            }
          )
        rows.append(
          {
            **common,
            "decomposition": "constant",
            "copula_backend": "recal-vine",
            "value": -100.0,
          }
        )
  return pd.DataFrame(rows)


#: The first version's times, as its ``a1_backend.csv`` holds them.
RULE_TIMES_CSV = pd.DataFrame(
  {
    "backend": ["timesfm", "timestral", "tsicl"],
    "seconds_per_row": [2.2, 0.9, 1.3],
    "cells_365": [4, 4, 8],
    "minutes_per_cell_365": [50.0, 20.0, 28.0],
    "cells_730": [5, 4, 3],
    "minutes_per_cell_730": [86.0, 36.0, 54.0],
    "minutes_per_cell": [68.0, 28.0, 41.0],
    "device": ["NVIDIA GeForce RTX 3080"] * 3,
  }
)


def test_the_learner_rule_reads_the_chain_and_one_vine_with_old_times() -> None:
  """The rule must average the chain and the named vine, and copy the times.

  The verdict is the fastest learner within one paired SE of the best, so
  reading another arm (here a constant vine far below the rest), pairing
  across series, or losing the first version's times would change the
  learner it names. Each vine must give its own file: here the best is
  TimesFM with ``vine-orders`` and TS-ICL with ``vine-onedir``.
  """
  out = study_tables(_rule_scores(), times=RULE_TIMES_CSV)
  orders = out["a1_backend_orders"].set_index("backend")
  assert list(out["a1_backend_orders"].columns) == list(RULE_COLUMNS)
  assert orders.loc["timesfm", "kl_mean"] == pytest.approx(1.5475)
  assert orders.loc["timesfm", "diff_mean"] == pytest.approx(0.0)
  assert orders.loc["tsicl", "diff_mean"] == pytest.approx(0.1)
  # The swing of +-0.5 by replicate, paired over the ten series.
  assert orders.loc["tsicl", "diff_se"] == pytest.approx(
    0.5 * np.sqrt(10 / 9) / np.sqrt(10)
  )
  assert orders.loc["tsicl", "units"] == 20
  assert list(orders["within_one_se"]) == [True, False, True]
  assert orders.loc["tsicl", "minutes_per_cell"] == 41.0
  assert orders["chosen"].tolist() == [False, False, True]
  assert set(orders["verdict"]) == {
    "tsicl: the fastest per cell on the NVIDIA GeForce RTX 3080 within one"
    " paired SE of the best, timesfm"
  }
  assert set(orders["note"]) == {TIMES_NOTE}
  assert set(orders["vine"]) == {"vine-orders"}
  onedir = out["a1_backend_onedir"].set_index("backend")
  assert onedir.loc["timesfm", "kl_mean"] == pytest.approx(2.5475)
  assert onedir.loc["tsicl", "diff_mean"] == pytest.approx(0.0)
  assert set(onedir["verdict"]) == {
    "tsicl: the fastest per cell on the NVIDIA GeForce RTX 3080 within one"
    " paired SE of the best, tsicl"
  }


def test_the_learner_rule_waits_for_every_unit_and_the_times() -> None:
  """The verdict must wait for all 60 units and for the times.

  A rule read on nine series, or without the first version's times to
  order the learners by speed, would name a learner the full table may
  not; the table must say why it is withheld instead.
  """
  short = study_tables(_rule_scores(range(3, 12)), times=RULE_TIMES_CSV)
  rule = short["a1_backend_orders"]
  assert rule["chosen"].isna().all()
  assert set(rule["verdict"]) == {
    "verdict withheld: 54 of 60 backend x L x rep units"
  }
  untimed = study_tables(_rule_scores())["a1_backend_orders"]
  assert untimed["chosen"].isna().all()
  assert set(untimed["verdict"]) == {"verdict withheld: no times"}
  assert untimed["minutes_per_cell"].isna().all()
