"""The study runner: one fit of the margins per cell, every arm on it.

Hermetic: the truth is :mod:`tests.experiments._study_dgp`'s Gaussian law,
the margins are fitted by a counting linear-Gaussian backend and the copulas
by the plain one.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
import torch

from npcc.core import (
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  mixture_log_density,
  registry,
)
from npcc.core.margin import MarginOptions
from npcc.experiments._study import RunConfig
from npcc.experiments.dgps import sobol_test_points
from npcc.experiments.study import cli, runner
from npcc.experiments.study.config import Cell, DgpSpec, StudyConfig
from tests.conftest import LinearGaussianBackend
from tests.experiments import _study_dgp

TRUTHS = runner.Truths(
  draw_dgp=_study_dgp.draw_dgp, test_points=sobol_test_points
)


class CountingMargin(LinearGaussianBackend):
  """A linear-Gaussian margin that records every fit of a margin."""

  fits: ClassVar[list[int]] = []

  def fit(self, *args: Any, **kwargs: Any) -> CountingMargin:
    CountingMargin.fits.append(id(self))
    return cast("CountingMargin", super().fit(*args, **kwargs))


@pytest.fixture
def backends(register_linear_gaussian_backend: None) -> Iterator[list[int]]:
  """Register ``"margin-gaussian"``, whose fits are counted, for a test."""

  def factory(**kwargs: object) -> CountingMargin:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return CountingMargin(**cast("MarginOptions", margin))

  registry.register_backend("margin-gaussian", factory)
  CountingMargin.fits = []
  try:
    yield CountingMargin.fits
  finally:
    registry._REGISTRY.pop("margin-gaussian", None)


def _config(**changes: Any) -> StudyConfig:
  base = StudyConfig(
    name="unit",
    settings=("unconditional", "iid"),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("margin-gaussian",),
    copula_backends=("linear-gaussian",),
    dgps=(
      DgpSpec("gauss", "gauss", unconditional_params={"fixed_x": {"x1": 0.5}}),
    ),
    k_max=3,
    test_points=32,
    test_prefixes=(8, 16),
    sample_draws=12,
    references=("tll",),
    noise_feature_seed=0,
    device="cpu",
  )
  return replace(base, **changes)


def _cell(config: StudyConfig, setting: str = "iid", **changes: Any) -> Cell:
  return next(
    replace(c, **changes) for c in config.cells() if c.setting == setting
  )


def _fit(config: StudyConfig, cell: Cell) -> runner.FittedCell:
  return runner.fit_cell(cell, config, base_seed=1, device="cpu", truths=TRUTHS)


def test_the_margins_are_fitted_once_per_cell(backends: list[int]) -> None:
  """Every copula arm must reuse the cell's margins, never refit them.

  A margin refitted per copula estimator multiplies the cost by the number
  of arms and lets two arms' joint scores differ by their margins as well
  as their copulas, which the comparison rests on not happening.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  runner.score_cell(fitted, config, base_seed=1)
  assert len(backends) == 3
  assert sorted(backends) == sorted(id(m) for m in fitted.margins)
  arms = {(a.decomposition, a.copula_backend) for a in fitted.arms}
  assert arms == {
    ("chain", "linear-gaussian"),
    ("vine", "linear-gaussian"),
    ("independence", "none"),
  }


def test_every_copula_is_fitted_on_the_same_transforms(
  backends: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
  """Each member must be fitted on the cell's one out-of-fold tensor.

  A member fitted on transforms recomputed -- in sample, or from margins
  fitted again -- would make the chain and the vine estimate different
  copulas of different data.
  """
  seen: list[torch.Tensor] = []
  for cls in (RosenblattChaincop, RosenblattVinecop):
    original = cls.fit

    def record(
      self: Any, u: torch.Tensor, *args: Any, _fit: Any = original, **kw: Any
    ) -> Any:
      seen.append(u)
      return _fit(self, u, *args, **kw)

    monkeypatch.setattr(cls, "fit", record)
  config = _config()
  cell = _cell(config)
  fitted = _fit(config, cell)
  assert len(seen) == sum(len(a.members) for a in fitted.arms)
  for u in seen:
    assert u is fitted.u
  x = fitted.x
  again = RosenblattDist.fitted_copula_data(fitted.margins, fitted.y, x=x)
  torch.testing.assert_close(fitted.u, again, rtol=0, atol=0)


def test_member_logs_reproduce_every_smaller_mixture(
  backends: list[int],
) -> None:
  """The stored members must give each mixture of their first ``k``.

  The curve over ``k`` is recomputed from the stored members; members
  stored in another order, or the margins left out, would give a curve no
  fitted mixture has. A vine arm's members are the products of their pairs'
  averages, the number every finished cell stores under its name; the vine's
  own ``logpdf`` under that name would mix two estimators in one table.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  y_test = fitted.test.y
  x_test = fitted.test.x
  for arm in fitted.arms:
    if not arm.members:
      continue
    for k in range(1, len(arm.members) + 1):
      dist = RosenblattDist(RosenblattMixture(arm.members[:k]), fitted.margins)
      u = dist.copula_layout(y_test, x=x_test)
      members = [
        m.pair_average_logpdf(u, x=x_test)
        if isinstance(m, RosenblattVinecop)
        else m.logpdf(u, x=x_test)
        for m in arm.members[:k]
      ]
      margins = torch.stack(
        [m.logpdf(y_test[:, j], x=x_test) for j, m in enumerate(fitted.margins)]
      ).sum(dim=0)
      want = mixture_log_density(torch.stack(members)) + margins
      if arm.decomposition == "vine":
        own = dist.logpdf(y_test, x=x_test)
        assert (own - want).abs().max() > 1e-4
      got = mixture_log_density(arm.member_logs[:k]) + fitted.margin_logs.sum(1)
      torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)
      row = scores[
        (scores["decomposition"] == arm.decomposition)
        & (scores["k"] == k)
        & (scores["metric"] == "kl")
        & (scores["n_test"] == config.test_points)
      ]
      kl = float((fitted.test.true_logpdf - want).mean())
      assert float(row["value"].iloc[0]) == pytest.approx(kl, rel=1e-10)


@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_the_members_are_those_the_mixture_draws(
  backends: list[int], decomposition: str
) -> None:
  """The runner's members must be the ones RosenblattMixture would draw.

  The runner draws them itself, to fit and time each; members drawn
  otherwise -- a repeated structure, another seed -- would make the study's
  mixture another estimator than the library's.
  """
  config = _config(dims=(4,), k_max=4)
  cell = _cell(config)
  fitted = _fit(config, cell)
  (arm,) = [a for a in fitted.arms if a.decomposition == decomposition]
  mixture = RosenblattMixture(
    d=cell.d,
    decomposition=cast("Any", decomposition),
    k=config.k_max,
    seed=runner.member_seed(cell, config, 1, decomposition),
    device="cpu",
  ).fit(
    fitted.u,
    runner.copula_controls(config, cell, "linear-gaussian", fitted.device),
    x=fitted.x,
  )

  def describe(member: Any) -> object:
    if isinstance(member, RosenblattChaincop):
      return member.order
    return np.asarray(member.matrix).tolist()

  assert [describe(m) for m in arm.members] == [
    describe(m) for m in mixture.members
  ]


def test_the_scores_are_means_of_the_stored_log_ratios(
  backends: list[int],
) -> None:
  """Each score must be the mean of the pointwise log ratios it stores.

  The test design's size is picked from the scores on the nested first
  points; a score computed on other points than the stored prefix, or with
  the sign flipped, would pick it from numbers no analysis can reproduce.
  The independence copula's copula KL is the true copula's mean
  log-density, which pins the sign.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  rows, (points, pointwise) = runner.score_cell(fitted, config, base_seed=1)
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  assert sorted(set(scores["n_test"])) == [8, 16, 32]
  assert len(points) == 32
  first = pointwise[pointwise["member"] == 0]
  for decomposition, frame in first.groupby("decomposition"):
    ratios = frame.sort_values("test_index")
    for size in (8, 16, 32):
      row = scores[
        (scores["decomposition"] == decomposition)
        & (scores["k"] == 1)
        & (scores["n_test"] == size)
      ].set_index("metric")
      head = ratios.iloc[:size]
      assert row.loc["kl", "value"] == pytest.approx(-head["log_ratio"].mean())
      assert row.loc["copula_kl", "value"] == pytest.approx(
        -head["copula_log_ratio"].mean()
      )
  independent = scores[
    (scores["decomposition"] == "independence")
    & (scores["metric"] == "copula_kl")
    & (scores["n_test"] == 32)
  ]
  assert float(independent["value"].iloc[0]) == pytest.approx(
    float(fitted.test.true_copula_logpdf.mean())
  )


def test_the_points_keep_each_margins_divergence_and_transform(
  backends: list[int],
) -> None:
  """Each variable's margin must be scorable on its own after the cell.

  The scores hold the margins' divergence only summed over the variables
  (the independence arm's joint less copula divergence); the per-variable
  divergence and the test transforms' spread need each margin's fitted and
  true log-density, and its transform, at every test point. Columns that
  did not add up to the summed ones would report another divergence.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  _, (points, _) = runner.score_cell(fitted, config, base_seed=1)
  d = fitted.cell.d
  fitted_sum = sum(points[f"margin_logpdf_{j}"] for j in range(d))
  true_sum = sum(points[f"true_margin_logpdf_{j}"] for j in range(d))
  assert np.allclose(fitted_sum, points["margin_logpdf"])
  assert np.allclose(
    true_sum, points["true_logpdf"] - points["true_copula_logpdf"]
  )
  u = np.column_stack([points[f"u_{j}"] for j in range(d)])
  assert np.allclose(u, fitted.u_test.numpy())


def test_every_step_has_a_timing_row(backends: list[int]) -> None:
  """Each step of a cell must leave one timed row, labeled to its arm.

  A missing row, or one without its member or variable, makes the cost
  table silently undercount the step.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  timing = pd.DataFrame(rows[runner.TABLES.index("timing")])
  assert np.isfinite(timing["seconds"]).all() and (timing["seconds"] >= 0).all()
  labeled = timing.fillna({"decomposition": "-"})
  count = labeled.groupby(["step", "decomposition"]).size()
  for step in ("data", "test_points", "truth_eval", "copula_data", "score"):
    assert count[(step, "-")] == 1
  assert count[("margin_fit", "-")] == 3
  assert count[("margin_eval", "-")] == 1
  assert count[("structure", "chain")] == 1
  held = {a.decomposition: len(a.members) for a in fitted.arms}
  assert count[("structure", "vine")] >= held["vine"]
  for decomposition in ("chain", "vine"):
    assert count[("copula_fit", decomposition)] == held[decomposition]
    assert count[("copula_eval", decomposition)] == held[decomposition]
    assert count[("copula_eval_true", decomposition)] == held[decomposition]
    assert count[("sample", decomposition)] == 1
  assert ("sample", "independence") not in count
  fits = timing[timing["step"] == "copula_fit"].set_index("decomposition")
  assert set(fits.loc["chain", "regressions"]) == {2}
  assert set(fits.loc["vine", "regressions"]) == {6}
  margins = timing[timing["step"] == "margin_fit"]
  assert sorted(margins["variable"]) == [0, 1, 2]


def test_the_timed_draws_follow_one_order_per_vine(
  backends: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
  """The sampling step must time one cascade per vine member.

  Draws spread over a vine's orders take one cascade per order, so timing
  them would report another step than the finished cost study's, and at
  ``d = 20`` one that never ends.
  """
  config = _config()
  fitted = _fit(config, _cell(config))
  members = {a.decomposition: len(a.members) for a in fitted.arms if a.members}
  cascades: list[int] = []
  invert = RosenblattVinecop.inverse_rosenblatt

  def counted(self: RosenblattVinecop, *args: Any, **kw: Any) -> Any:
    cascades.append(1)
    return invert(self, *args, **kw)

  monkeypatch.setattr(RosenblattVinecop, "inverse_rosenblatt", counted)
  runner._time_sampling(fitted, 200, 3)
  assert len(cascades) == members["vine"]


def test_the_tll_vine_is_fitted_on_the_cells_own_transforms(
  backends: list[int],
) -> None:
  """The TLL reference must share the ICL arms' margins and transforms.

  A TLL vine on margins of its own would make its joint score differ from
  the ICL arms' in the margins as well as the copula, and kernel-density
  margins of density 0 at a test point make that score infinite. A TLL arm
  in an i.i.d. cell would ignore the covariates the truth moves with.
  """
  config = _config()
  assert "tll" not in {
    a.copula_backend for a in _fit(config, _cell(config)).arms
  }
  fitted = _fit(config, _cell(config, "unconditional"))
  assert len(backends) == 2 * 3
  tll = next(a for a in fitted.arms if a.copula_backend == "tll")
  assert tll.decomposition == "vine"
  assert tll.member_logs.shape == (1, config.test_points)
  controls = pv.FitControlsVinecop(
    family_set=[pv.BicopFamily.tll], num_threads=1
  )
  eps = config.eps
  again = pv.Vinecop.from_data(
    fitted.u.clamp(eps, 1 - eps).numpy(), controls=controls
  )
  want = np.log(
    np.asarray(again.pdf(fitted.u_test.clamp(eps, 1 - eps).numpy()))
  )
  np.testing.assert_allclose(tll.member_logs[0].numpy(), want, rtol=1e-12)
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  assert set(scores["backend"]) == {"margin-gaussian"}
  assert np.isfinite(
    scores.loc[scores["copula_backend"] == "tll", "value"]
  ).all()


def test_every_n_and_backend_faces_the_same_test_points(
  backends: list[int],
) -> None:
  """Cells of one replicate must share their truth and test points.

  Their differences are paired within a replicate; another test sample per
  ``n`` would add its own noise to every difference.
  """
  config = _config(ns=(40, 60))
  small = _fit(config, _cell(config, n=40))
  large = _fit(config, _cell(config, n=60))
  torch.testing.assert_close(small.test.y, large.test.y, rtol=0, atol=0)
  other = _fit(config, _cell(config, rep=1))
  assert not torch.equal(small.test.y, other.test.y)


def test_an_unconditional_truth_with_covariates_is_refused(
  backends: list[int],
) -> None:
  """A truth that still has covariates is not the unconditional setting.

  Its estimators would be fitted without the covariates the truth moves
  with, and scored against a law they were never meant to estimate.
  """
  config = _config(dgps=(DgpSpec("gauss", "gauss"),))
  with pytest.raises(ValueError, match="no covariates in the unconditional"):
    runner.check_dgps(config, TRUTHS)


def _tabpfn_config(**changes: Any) -> StudyConfig:
  """An S2-shaped study on the TabPFN fake: unconditional and i.i.d. cells."""
  return _config(
    backends=("tabpfn-quantiles",),
    copula_backends=(),
    references=(),
    sample_draws=0,
    **changes,
  )


def test_an_unconditional_cell_runs_on_a_tabular_learner(
  backends: list[int], patch_tabpfn: None
) -> None:
  """An unconditional ICL margin must be fitted on the auxiliary feature.

  TabPFN drops a constant feature and fails when none is left, as the fake
  does, so a runner that fitted an unconditional margin without
  ``noise_feature_seed`` -- on no feature, or a constant one -- could run
  no S2 cell on a real tabular backend. A conditional cell has covariates
  and must not be handed the seed.
  """
  config = _tabpfn_config(noise_feature_seed=3)
  fitted = _fit(config, _cell(config, "unconditional"))
  assert [m.noise_feature_seed for m in fitted.margins] == [3, 3, 3]
  rows, _ = runner.score_cell(fitted, config, base_seed=1)
  scores = pd.DataFrame(rows[runner.TABLES.index("scores")])
  kl = scores.loc[scores["metric"] == "kl", "value"]
  assert len(kl) > 0
  assert np.isfinite(kl).all()
  conditional = _fit(config, _cell(config, "iid"))
  assert [m.noise_feature_seed for m in conditional.margins] == [None] * 3


def test_an_unconditional_study_without_the_feature_seed_is_refused(
  backends: list[int],
) -> None:
  """A study whose unconditional margins cannot be fitted must not load.

  Left unset, every unconditional cell on a tabular learner would fail at
  its first margin fit, hours into a run rather than at the config check.
  """
  with pytest.raises(ValueError, match="noise_feature_seed must be set"):
    _tabpfn_config(noise_feature_seed=None)


def _run(
  config: StudyConfig, out: Path, **changes: Any
) -> dict[str, pd.DataFrame]:
  run = RunConfig(out=out, device="cpu", fmt="csv", **changes)
  tables, _ = runner.run_study(config, run, resume=True, truths=TRUTHS)
  return tables


def test_a_resumed_run_skips_the_finished_cells(
  backends: list[int], tmp_path: Path
) -> None:
  """A resume must read finished cells back rather than recompute them.

  Recomputing would spend the run's whole cost again after an interruption,
  and a cell computed twice could disagree with its first rows.
  """
  config = _config(settings=("iid",), noise_feature_seed=None, references=())
  first = _run(config, tmp_path)
  fits = len(backends)
  second = _run(config, tmp_path)
  assert len(backends) == fits
  pd.testing.assert_frame_equal(first["scores"], second["scores"])
  key = first["cells"]["cell"].iloc[0]
  stored = runner.read_cell_tables(tmp_path, key, "csv")
  assert len(stored["points"]) == config.test_points
  decompositions = set(stored["pointwise"]["decomposition"])
  assert decompositions == {"chain", "vine", "independence"}


def test_a_changed_dgp_default_is_not_resumed(
  backends: list[int], tmp_path: Path
) -> None:
  """A resume must not read back a cell drawn from another truth.

  A config that leaves a DGP parameter at its default keeps the same
  configured parameters when that default changes, as S3's dependence
  did. Keyed by those alone, the resumed run would report the old truth's
  scores under the new one; keyed by the truth drawn, it computes afresh.
  """
  config = _config(settings=("iid",), noise_feature_seed=None, references=())
  first = _run(config, tmp_path)
  fits = len(backends)
  changed = runner.Truths(
    draw_dgp=partial(_study_dgp.draw_dgp, rho=0.7),
    test_points=sobol_test_points,
  )
  run = RunConfig(out=tmp_path, device="cpu", fmt="csv")
  second, _ = runner.run_study(config, run, resume=True, truths=changed)
  assert len(backends) == 2 * fits
  assert set(first["cells"]["cell"]).isdisjoint(second["cells"]["cell"])
  assert not np.allclose(first["scores"]["value"], second["scores"]["value"])
  assert set(second["cells"]["cell"]) == {
    c.key for c in runner.resolve_cells(config, 317, changed)
  }


def test_shards_compute_the_study_between_them(
  backends: list[int], tmp_path: Path
) -> None:
  """Two shards and a collecting pass must give the unsharded tables.

  A shard that skipped a cell, or computed one under other seeds, would
  leave a hole or a different number in the collected study.
  """
  config = _config(
    settings=("iid",), noise_feature_seed=None, references=(), reps=2
  )
  whole = _run(config, tmp_path / "whole")
  _run(config, tmp_path / "sharded", shard=(0, 2))
  _run(config, tmp_path / "sharded", shard=(1, 2))
  fits = len(backends)
  collected = _run(config, tmp_path / "sharded")
  assert len(backends) == fits
  pd.testing.assert_frame_equal(whole["scores"], collected["scores"])


def test_the_paired_summary_differences_against_the_reference(
  backends: list[int], tmp_path: Path
) -> None:
  """Each arm's difference must be its score less the reference's, paired.

  An unpaired difference, or one against another arm, would report the
  wrong comparison with a plausible standard error.
  """
  from npcc.experiments.study.config import ReferenceArm

  config = _config(
    settings=("iid",),
    noise_feature_seed=None,
    references=(),
    reps=2,
    copula_backends=(),
    reference=ReferenceArm("margin-gaussian", "vine"),
  )
  tables = _run(config, tmp_path)
  full = (tables["scores"]["n_test"] == 32) & (tables["scores"]["k"] == 3)
  scores = tables["scores"][full & (tables["scores"]["metric"] == "kl")]
  summary = runner.paired_summary(scores, config)
  ref = summary[summary["decomposition"] == "vine"]
  assert float(ref["diff_mean"].iloc[0]) == pytest.approx(0.0, abs=1e-12)
  chain = scores[scores["decomposition"] == "chain"]
  vine = scores[scores["decomposition"] == "vine"]
  want = (chain["value"].to_numpy() - vine["value"].to_numpy()).mean()
  row = summary[summary["decomposition"] == "chain"]
  assert float(row["diff_mean"].iloc[0]) == pytest.approx(want, rel=1e-12)


def test_the_prefix_summary_pairs_arms_point_by_point(
  backends: list[int], tmp_path: Path
) -> None:
  """Each prefix difference must be the two arms' scores at that size.

  The stability check reads these differences off the stored pointwise
  ratios; pairing other points, or other members, would report a stability
  the scores do not have.
  """
  config = _config(settings=("iid",), noise_feature_seed=None, references=())
  tables = _run(config, tmp_path)
  summary = runner.prefix_summary(tables["cells"], config, tmp_path, "csv")
  scores = tables["scores"]
  assert sorted(set(summary["n_test"])) == [8, 16, 32]
  for row in summary.to_dict("records"):
    picked = [
      scores[
        (scores["decomposition"] == row[f"decomposition_{side}"])
        & (scores["k"] == row[f"k_{side}"])
        & (scores["metric"] == row["metric"])
        & (scores["n_test"] == row["n_test"])
      ]["value"].iloc[0]
      for side in ("a", "b")
    ]
    assert row["diff_mean"] == pytest.approx(picked[0] - picked[1], abs=1e-10)


_TOML = """
[study]
name = "cli"
settings = ["unconditional"]
d = [3]
n = [50]
reps = 1
backends = ["margin-gaussian"]
copula_backends = ["linear-gaussian"]
k_max = 2
test_points = 16
test_prefixes = [8]
references = ["tll"]
noise_feature_seed = 0

[[study.dgps]]
label = "gauss"
kind = "gauss"
unconditional_params = { fixed_x = { x1 = 0.5 } }

[study.reference]
backend = "margin-gaussian"
decomposition = "vine"

[run]
device = "cpu"
"""


def test_the_cli_writes_every_table(
  backends: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A run from the command line must leave every table it documents.

  A missing table, summary or echo would leave a run unanalyzable.
  """
  monkeypatch.setattr(
    cli, "run_study", partial(runner.run_study, truths=TRUTHS)
  )
  path = tmp_path / "study.toml"
  path.write_text(_TOML)
  out = tmp_path / "out"
  assert (
    cli.main(["--config", str(path), "--out", str(out), "--format", "csv"]) == 0
  )
  summaries = ("scores_summary", "timing_summary", "prefix_summary")
  for name in (*runner.TABLES, *summaries):
    assert (out / f"{name}.csv").exists(), name
  assert (out / "config.json").exists()
  summary = pd.read_csv(out / "scores_summary.csv")
  assert {"tll", "none", "linear-gaussian"} <= set(summary["copula_backend"])


def test_a_listed_position_shards_to_exactly_its_cell(
  backends: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
) -> None:
  """``--reps R --shard I/K`` must compute the cell listed at ``I`` alone.

  A Slurm array runs one cell per task from these listed positions; a
  position that sharded to another cell would compute one cell twice and
  leave another out, and a part launched by replicate that collected tables
  would overwrite the study's with a fraction of its cells.
  """
  monkeypatch.setattr(
    cli, "run_study", partial(runner.run_study, truths=TRUTHS)
  )
  monkeypatch.setattr(
    cli, "resolve_cells", partial(runner.resolve_cells, truths=TRUTHS)
  )
  path = tmp_path / "study.toml"
  path.write_text(
    _TOML.replace("n = [50]", "n = [50, 60]").replace("reps = 1", "reps = 2")
  )
  out = tmp_path / "out"
  common = ["--config", str(path), "--out", str(out), "--format", "csv"]

  assert cli.main([*common, "--reps", "1", "--list-cells"]) == 0
  rows = [line.split("\t") for line in capsys.readouterr().out.splitlines()]
  assert [(r[0], r[1], r[3]) for r in rows] == [
    ("0", "1", "pending"),
    ("1", "1", "pending"),
  ]
  assert not out.exists()

  position, _, key, _ = rows[1]
  shard = f"{position}/{len(rows)}"
  assert cli.main([*common, "--reps", "1", "--shard", shard, "--resume"]) == 0
  assert [p.name for p in (out / "cells").iterdir()] == [key]
  assert (out / "cells" / key / "DONE").exists()
  assert not (out / "scores.csv").exists()

  assert cli.main([*common, "--reps", "1", "--list-cells"]) == 0
  listed = capsys.readouterr().out.splitlines()
  assert [line.split("\t")[3] for line in listed] == ["pending", "done"]


@pytest.mark.parametrize(
  ("text", "reps"),
  [("3", (3,)), ("0-2,7", (0, 1, 2, 7)), ("5-5,4", (4, 5))],
)
def test_reps_reads_replicates_and_ranges(
  text: str, reps: tuple[int, ...]
) -> None:
  """``--reps`` must name exactly the replicates written.

  A range read one short, or a list read as one number, would launch a
  machine on other replicates than the split assigned it, and two machines
  could then compute one replicate.
  """
  assert cli.parse_reps(text) == reps


@pytest.mark.parametrize("text", ["", "a", "4-2", "1-", "-1", "1,,2"])
def test_reps_refuses_what_it_cannot_read(text: str) -> None:
  """A malformed ``--reps`` must be refused, not read as some replicates."""
  with pytest.raises(argparse.ArgumentTypeError, match="reps"):
    cli.parse_reps(text)


def test_the_simplified_vine_draws_the_vines_structures(
  backends: list[int],
) -> None:
  """The simplified vine must fit the vine's structures, from the vine's seed.

  S4 compares the two vines in pairs on S1's structures; a simplified vine
  drawn from a seed of its own would fit other random spanning trees, and
  the comparison would mix the structures' effect with the conditioning's.
  """
  config = _config(dims=(4,), k_max=4, decompositions=("vine", "svine"))
  cell = _cell(config)
  assert runner.member_seed(cell, config, 1, "svine") == runner.member_seed(
    cell, config, 1, "vine"
  )
  fitted = _fit(config, cell)
  arms = {a.decomposition: a for a in fitted.arms if a.members}

  def structures(decomposition: str) -> list[object]:
    return [
      np.asarray(cast("RosenblattVinecop", m).matrix).tolist()
      for m in arms[decomposition].members
    ]

  assert len(arms["vine"].members) == 4
  assert structures("svine") == structures("vine")


@pytest.mark.parametrize(
  ("decomposition", "widths"),
  [("vine", {2, 3}), ("svine", {2})],
)
def test_a_simplified_vines_higher_pairs_see_the_covariates_only(
  backends: list[int],
  pair_fit_widths: list[int | None],
  decomposition: str,
  widths: set[int],
) -> None:
  """A tree-2 pair of the simplified vine must condition on Z alone.

  At d = 3 with two covariates, the vine's tree-2 pair sees its conditioning
  value and both covariates, three columns; the simplified vine's sees the
  two covariates only. A context dropped on the way to the members would
  make "svine" the vine again, and the S4 comparison a vine against itself.
  """
  config = _config(
    settings=("iid",),
    noise_feature_seed=None,
    references=(),
    k_max=1,
    decompositions=(decomposition,),
  )
  _fit(config, _cell(config))
  assert set(pair_fit_widths) == widths


def test_member_agreement_reports_the_gap_of_the_shared_members(
  backends: list[int], tmp_path: Path
) -> None:
  """The rerun check must compare the members both runs hold, and see a gap.

  S4's K = 10 cells refit S1's five members; a check that compared other
  members, or reported agreement whatever the stored values, would let a
  K curve be built from members the two runs do not share.
  """
  from npcc.experiments.study.compare import member_agreement

  config = _config(settings=("iid",), noise_feature_seed=None, references=())
  _run(config, tmp_path / "base")
  _run(replace(config, k_max=4), tmp_path / "rerun")
  same = member_agreement(
    tmp_path / "base", tmp_path / "rerun", base_fmt="csv", other_fmt="csv"
  )
  by_arm = same.set_index("decomposition")
  assert by_arm.loc["vine", "members"] == 3
  assert by_arm.loc["chain", "members"] == 3
  assert by_arm.loc["independence", "members"] == 1
  assert (same["points"] == config.test_points).all()
  for column in ("max_abs_log_ratio", "max_abs_copula_log_ratio"):
    assert same[column].max() == pytest.approx(0.0, abs=1e-12)

  key = str(same["cell"].iloc[0])
  path = tmp_path / "rerun" / "cells" / key / "pointwise.csv"
  pointwise = pd.read_csv(path)
  shifted = (pointwise["decomposition"] == "vine") & (pointwise["member"] == 2)
  pointwise.loc[shifted, "copula_log_ratio"] += 0.5
  pointwise.to_csv(path, index=False)
  moved = member_agreement(
    tmp_path / "base", tmp_path / "rerun", base_fmt="csv", other_fmt="csv"
  ).set_index("decomposition")
  assert moved.loc["vine", "max_abs_copula_log_ratio"] == pytest.approx(0.5)
  assert moved.loc["vine", "max_abs_log_ratio"] == pytest.approx(0.0, abs=1e-12)
  assert moved.loc["chain", "max_abs_copula_log_ratio"] == pytest.approx(
    0.0, abs=1e-12
  )
