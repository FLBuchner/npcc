"""The constant copulas, and their entry point on finished S1-S3 cells."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
from scipy import special, stats

from npcc.core import FitControlsRosenblattBicop
from npcc.experiments.constant import (
  EPS,
  GAUSSIAN,
  SELECTION_CRITERION,
  TLL_VINE,
  VINE,
  ConstantSampler,
  GaussianCopula,
  constant_samplers,
  fit_constant,
  fit_mixture,
  fit_tll_vine,
  log_mean_exp,
  structure_from_json,
  structure_json,
)
from npcc.experiments.study import constant as study_constant
from npcc.experiments.study import overlay
from tests.experiments._study_cells import write_cell

if TYPE_CHECKING:
  from collections.abc import Callable
  from pathlib import Path

_D = 3


def _structures() -> list[pv.RVineStructure]:
  """The three vines on three variables, a D-vine's first."""
  return [
    pv.RVineStructure.from_order([1, 2, 3]),
    pv.RVineStructure.from_order([2, 1, 3]),
    pv.RVineStructure.from_order([1, 3, 2]),
  ]


def _known(n: int, seed: int = 0) -> tuple[pv.Vinecop, np.ndarray]:
  """A D-vine of a Clayton and a Gaussian pair, independence in tree 2."""
  pairs = [
    [
      pv.Bicop(pv.BicopFamily.clayton, parameters=np.array([[3.0]])),
      pv.Bicop(pv.BicopFamily.gaussian, parameters=np.array([[0.7]])),
    ],
    [pv.Bicop()],
  ]
  vine = pv.Vinecop.from_structure(_structures()[0], pair_copulas=pairs)
  return vine, vine.sample(n, seeds=[seed])


def test_bic_selects_the_true_families() -> None:
  """BIC must name the families of a known vine, independence included.

  The screen's ``bic`` candidates were fitted without naming a criterion,
  and pyvinecopulib's default is AIC; a criterion that does not reach the
  controls would select by AIC again under the name BIC.
  """
  _, u = _known(2000)
  (member,) = fit_mixture(u, _structures()[:1], criterion="bic")
  families = [
    [member.get_family(t, e) for e in range(_D - 1 - t)] for t in range(_D - 1)
  ]
  assert families == [
    [pv.BicopFamily.clayton, pv.BicopFamily.gaussian],
    [pv.BicopFamily.indep],
  ]
  assert member.get_parameters(0, 0)[0, 0] == pytest.approx(3.0, rel=0.15)


def test_the_criterion_must_be_named() -> None:
  """A mixture fitted without a criterion must be refused.

  A default would hand the choice to pyvinecopulib's own default, which a
  new release could change without any output recording it.
  """
  _, u = _known(200)
  # The call leaves the keyword-only criterion out on purpose, which is the
  # refusal under test; the cast lets the checker accept the missing argument.
  untyped = cast("Callable[..., object]", fit_mixture)
  with pytest.raises(TypeError):
    untyped(u, _structures())
  with pytest.raises(ValueError, match="criterion must be one of"):
    fit_mixture(u, _structures(), criterion="mbicv")
  assert SELECTION_CRITERION in ("aic", "bic")


def test_the_mixture_is_the_mean_of_its_members_densities() -> None:
  """The mixture's log density must be the log of its members' mean density.

  Averaging the members' log densities, a geometric mean, gives no density
  at all; it must be the log-mean-exp, on the density scale.
  """
  _, u = _known(400)
  fitted = fit_constant(u, _structures(), criterion="bic")
  assert fitted.arms == (VINE, GAUSSIAN, TLL_VINE)
  rng = np.random.default_rng(1)
  at = rng.uniform(0.01, 0.99, (50, _D))
  densities = np.stack([m.pdf(at) for m in fitted.members])
  logs = fitted.logpdf(at)
  np.testing.assert_allclose(
    logs[VINE], np.log(densities.mean(axis=0)), rtol=1e-10
  )
  np.testing.assert_allclose(
    log_mean_exp(np.log(densities)), np.log(densities.mean(axis=0))
  )
  assert [structure_json(m) for m in fitted.members] == [
    structure_json(s) for s in _structures()
  ]
  assert fitted.criterion == "bic"


def test_no_criterion_fits_no_mixture() -> None:
  """``criterion=None`` must leave the mixture out rather than fit a default.

  The Gaussian copula and the TLL vine need no criterion, and must be
  computable before the criterion is decided.
  """
  _, u = _known(200)
  fitted = fit_constant(u, _structures(), criterion=None)
  assert fitted.arms == (GAUSSIAN, TLL_VINE)
  assert set(fitted.logpdf(u[:5])) == {GAUSSIAN, TLL_VINE}
  with pytest.raises(ValueError, match="arm must be one of"):
    fitted.sample(VINE, np.zeros(5, dtype=int), u[:5])


def test_the_tll_vine_is_tll_on_the_first_structure() -> None:
  """Every pair of the TLL vine must be TLL, on the vine arm's first structure.

  A TLL vine fitted on another structure, or with parametric pairs, is not
  the S2 reference the supplement compares with.
  """
  _, u = _known(300)
  fitted = fit_constant(u, _structures(), criterion=None)
  vine = fitted.tll_vine
  assert structure_json(vine) == structure_json(_structures()[0])
  for t in range(_D - 1):
    for e in range(_D - 1 - t):
      assert vine.get_family(t, e) == pv.BicopFamily.tll
  direct = fit_tll_vine(u, _structures()[0])
  np.testing.assert_allclose(
    fitted.logpdf(u[:20])[TLL_VINE], direct.logpdf(u[:20])
  )


def test_the_gaussian_copula_is_the_normal_scores_correlation() -> None:
  """The Gaussian copula must be the normal scores' correlation and density.

  A correlation of the PITs themselves, or a density missing the margins'
  normal densities, would still be a plausible number.
  """
  rng = np.random.default_rng(2)
  corr = np.array([[1.0, 0.6, 0.2], [0.6, 1.0, -0.3], [0.2, -0.3, 1.0]])
  z = rng.multivariate_normal(np.zeros(_D), corr, size=3000)
  u = special.ndtr(z)
  u[5] = np.nan
  copula = GaussianCopula.from_data(u)
  scores = z[np.isfinite(u).all(axis=1)]
  np.testing.assert_allclose(
    copula.correlation, np.corrcoef(scores, rowvar=False), atol=1e-8
  )
  at = rng.uniform(0.02, 0.98, (40, _D))
  x = special.ndtri(at)
  expected = stats.multivariate_normal(np.zeros(_D), copula.correlation).logpdf(
    x
  ) - stats.norm.logpdf(x).sum(axis=1)
  np.testing.assert_allclose(copula.logpdf(at), expected, rtol=1e-10)
  draws = copula.inverse_rosenblatt(rng.uniform(size=(20000, _D)))
  np.testing.assert_allclose(
    np.corrcoef(special.ndtri(draws), rowvar=False),
    copula.correlation,
    atol=0.03,
  )


def test_the_mixture_draws_from_the_member_each_choice_picks() -> None:
  """Each draw must be its own member's inverse Rosenblatt transform.

  Drawing every point from one member, or pairing the members with the
  wrong points, would give the mixture's draws another distribution than
  its density, and break the common random numbers shared with the vine
  mixture.
  """
  _, u = _known(300)
  fitted = fit_constant(u, _structures(), criterion="aic")
  rng = np.random.default_rng(3)
  levels = rng.uniform(size=(30, _D))
  members = rng.integers(0, 3, 30)
  draws = fitted.sample(VINE, members, levels)
  for j, member in enumerate(fitted.members):
    pick = members == j
    np.testing.assert_allclose(
      draws[pick], member.inverse_rosenblatt(levels[pick])
    )
  np.testing.assert_allclose(
    fitted.sample(GAUSSIAN, members, levels),
    fitted.gaussian.inverse_rosenblatt(levels),
  )
  with pytest.raises(ValueError, match="members must give one index"):
    fitted.sample(VINE, members + 3, levels)


def test_the_clip_is_the_chains_and_the_vines() -> None:
  """Every argument must be clamped at the pair copulas' own ``eps``.

  The chain and the vine clamp theirs at ``1e-6``; a constant copula read
  closer to the boundary pays, at a PIT near 0 or 1, several units of log
  density the estimators it is compared with do not.
  """
  assert EPS == FitControlsRosenblattBicop().eps == 1e-6
  _, u = _known(300)
  fitted = fit_constant(u, _structures(), criterion="aic")
  near = np.array([[1e-9, 0.3, 1.0 - 1e-12], [EPS, 0.3, 1.0 - EPS]])
  for arm, logs in fitted.logpdf(near).items():
    assert logs[0] == pytest.approx(logs[1], rel=1e-12), arm


def test_the_samplers_read_their_uniforms_as_the_mixtures_do() -> None:
  """A sampler's draw must be its copula's from the first ``d`` uniforms.

  The vine's last column picks the member as A1 picks the vine mixture's,
  ``floor(k v)``; reading the member from another column, or clipping the
  uniforms, would draw other scenarios than the arms they are paired with.
  """
  _, u = _known(300)
  samplers = constant_samplers(u, _structures())
  assert set(samplers) == {"constant-vine", "constant-gaussian"}
  vine, gaussian = samplers["constant-vine"], samplers["constant-gaussian"]
  assert isinstance(vine, ConstantSampler)
  assert (vine.n_uniforms, gaussian.n_uniforms) == (_D + 1, _D)
  assert vine.copulas.criterion == "aic"
  rng = np.random.default_rng(6)
  w = rng.uniform(size=(40, _D + 1))
  members = np.minimum((w[:, -1] * 3).astype(int), 2)
  np.testing.assert_array_equal(
    vine.simulate(40, w), vine.copulas.sample(VINE, members, w[:, :_D])
  )
  np.testing.assert_array_equal(
    gaussian.simulate(40, w[:, :_D]),
    gaussian.copulas.gaussian.inverse_rosenblatt(w[:, :_D]),
  )
  with pytest.raises(ValueError, match="uniforms must have shape"):
    gaussian.simulate(40, w)


@pytest.mark.parametrize("criterion", ["bic", None])
def test_the_constant_vine_has_mass_one(criterion: str | None) -> None:
  """The fitted constant vines must integrate to one over the unit cube.

  A density that is not normalized -- a pair copula's, or the mixture's
  weights -- would bias every log score by its log mass. Integrated in
  normal scores on a Gauss-Hermite grid, which reaches the corners a grid
  in the cube misses; the TLL pairs are included.
  """
  _, u = _known(500)
  fitted = fit_constant(u, _structures(), criterion=criterion)
  nodes, weights = np.polynomial.hermite_e.hermegauss(40)
  grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1)
  w = np.einsum("i,j,k->ijk", weights, weights, weights).reshape(-1)
  w /= w.sum()
  at = special.ndtr(grid.reshape(-1, _D))
  for arm, logs in fitted.logpdf(at).items():
    assert np.exp(logs) @ w == pytest.approx(1.0, abs=0.02), arm


# The S1-S3 entry point, on a synthetic cell.


def _truth_logs(u: np.ndarray) -> np.ndarray:
  """The log density of a Gaussian copula of correlation 0.5, the truth."""
  corr = np.full((_D, _D), 0.5) + 0.5 * np.eye(_D)
  return GaussianCopula(corr).logpdf(u)


def _cell(
  out: Path, *, true: bool, recal: bool = False
) -> tuple[str, dict[str, np.ndarray]]:
  """A finished i.i.d. cell with a vine arm and its stored transforms."""
  rng = np.random.default_rng(4)
  corr = np.full((_D, _D), 0.5) + 0.5 * np.eye(_D)
  train = special.ndtr(rng.multivariate_normal(np.zeros(_D), corr, 300))
  test_true = special.ndtr(rng.multivariate_normal(np.zeros(_D), corr, 40))
  test = np.clip(
    test_true + 0.01 * rng.standard_normal(test_true.shape), 0.001, 0.999
  )
  # One point beyond the clamp at the fitted transforms, two at the true.
  test[0, 0] = 1e-8
  test_true[[1, 2], 1] = 1.0 - 1e-9
  margin = rng.normal(-1.0, 0.1, 40)
  true_joint = rng.normal(-1.2, 0.1, 40)
  ratios = (rng.normal(0, 0.1, (3, 40)), rng.normal(0, 0.1, (3, 40)))
  arms = {("vine", "tabpfn"): ratios, ("chain", "tabpfn"): ratios}
  if recal:
    arms["recal", "tabpfn"] = (ratios[0][:1], ratios[1][:1])
  key = write_cell(
    out,
    arms,
    points={
      "margin_logpdf": margin,
      "true_logpdf": true_joint,
      "true_copula_logpdf": _truth_logs(test_true),
      **{f"u_{j}": test[:, j] for j in range(_D)},
    },
  )
  folder = out / "cells" / key
  members = pd.DataFrame(
    [
      {
        "cell": key,
        "decomposition": dec,
        "copula_backend": backend,
        "member": j,
        "structure": structure_json(s),
      }
      for dec, backend in (("vine", "tabpfn"), ("vine", "tll"))
      for j, s in enumerate(_structures())
    ]
  )
  members.to_parquet(folder / "members.parquet", index=False)
  arrays: dict[str, np.ndarray] = {
    "train": train,
    "test": test,
    "meta": np.array(json.dumps({})),
  }
  if true:
    arrays["test_true"] = test_true
  np.savez(folder / study_constant.PSEUDO_OBS, allow_pickle=False, **arrays)
  if recal:
    # The runner's layout: every step of the series, a warm-up of no
    # forecast first, then the training steps and the test steps.
    warm = np.full((5, _D), np.nan)
    v_fitted = np.concatenate([warm, train, test])[:, ::-1]
    v_true = np.concatenate([warm, np.full_like(train, 0.5), test_true])
    np.savez(
      folder / study_constant.RECAL_PITS,
      allow_pickle=False,
      v_fitted=v_fitted,
      v_true=v_true[:, ::-1],
      u_true=np.full_like(v_fitted, 0.5),
      rows=np.arange(5, len(v_fitted)),
      test_rows=np.arange(5 + len(train), len(v_fitted)),
      copula_backend=np.array("tabpfn"),
    )
  return key, {
    "train": train,
    "test": test,
    "test_true": test_true,
    "margin": margin,
    "true_joint": true_joint,
    "recal_joint": ratios[0][0],
  }


def test_a_cells_constant_arms_are_scored_as_its_other_arms(
  tmp_path: Path,
) -> None:
  """The constant arms' ratios and scores must be the runner's, on its points.

  The joint ratio is the copula at the margins' transforms plus the
  margins' log density less the truth's; the copula ratio is the copula at
  the true transforms less the truth's copula. Swapping the two sets of
  points, or scoring the mixture by its members' mean log density, gives
  plausible numbers that answer another question.
  """
  key, data = _cell(tmp_path / "run", true=True)
  new = study_constant.cell_rows(
    tmp_path / "run" / "cells" / key, "parquet", criterion="bic"
  )
  fitted = fit_constant(data["train"], _structures(), criterion="bic")
  base = data["margin"] - data["true_joint"]
  scores = new["scores"]
  for arm, backend in study_constant.BACKENDS.items():
    logs = fitted.logpdf(data["test"])[arm]
    copula = fitted.logpdf(data["test_true"])[arm] - _truth_logs(
      data["test_true"]
    )
    top = scores[
      (scores["copula_backend"] == backend)
      & (scores["n_test"] == 40)
      & (
        scores["k"]
        == scores.loc[scores["copula_backend"] == backend, "k"].max()
      )
    ].set_index("metric")["value"]
    assert top["kl"] == pytest.approx(-(logs + base).mean(), rel=1e-9)
    assert top["copula_kl"] == pytest.approx(-copula.mean(), rel=1e-9)
  mixture = scores[
    (scores["copula_backend"] == "vine") & (scores["n_test"] == 40)
  ]
  assert sorted(mixture["k"].unique()) == [1, 2, 3]
  assert set(scores["n_test"]) == {20, 40}
  arms = new["arms"].set_index("copula_backend")
  assert json.loads(arms.loc["vine", "settings"])["criterion"] == "bic"
  assert (arms["nonfinite_fitted"] == 0).all()
  assert (arms["clipped_fitted"] == 1).all()
  assert (arms["clipped_true"] == 2).all()
  flags = new["pointwise"].drop_duplicates(["copula_backend", "test_index"])
  for _, rows in flags.groupby("copula_backend"):
    assert rows.sort_values("test_index")["clipped"].tolist() == (
      [True] + [False] * 39
    )
    assert rows["clipped_true"].sum() == 2
  assert set(new["pointwise"]["decomposition"]) == {"constant"}
  described = new["members"]
  assert list(
    described.loc[described["copula_backend"] == "vine", "structure"]
  ) == [structure_json(s) for s in _structures()]
  assert structure_from_json(described["structure"].iloc[0]).dim == _D


def test_a_cell_without_true_transforms_gets_the_joint_divergence(
  tmp_path: Path,
) -> None:
  """With no true transforms and no configuration, ``copula_kl`` is left out.

  Scoring the copula divergence at the margins' transforms instead would
  mix the margins' error into a score meant to exclude it.
  """
  key, _ = _cell(tmp_path / "run", true=False)
  new = study_constant.cell_rows(
    tmp_path / "run" / "cells" / key, "parquet", criterion=None
  )
  assert set(new["scores"]["metric"]) == {"kl"}
  assert set(new["scores"]["copula_backend"]) == {"gaussian", "tll-vine"}


def test_the_recalibrated_references_add_log_c_of_v(tmp_path: Path) -> None:
  """A recalibrated constant arm's ratio must be recal's plus ``log c(V)``.

  Fitting the constant copula on ``U`` rather than ``V``, or dropping the
  recalibrated factors' density, changes the reference into another arm.
  """
  key, data = _cell(tmp_path / "run", true=True, recal=True)
  new = study_constant.cell_rows(
    tmp_path / "run" / "cells" / key, "parquet", criterion="bic"
  )
  v_train, v_test = data["train"][:, ::-1], data["test"][:, ::-1]
  gaussian = GaussianCopula.from_data(v_train)
  rows = new["pointwise"]
  mine = rows[rows["copula_backend"] == "recal-gaussian"].sort_values(
    "test_index"
  )
  np.testing.assert_allclose(
    mine["log_ratio"], data["recal_joint"] + gaussian.logpdf(v_test)
  )
  assert set(rows["copula_backend"]) >= {"recal-vine", "recal-gaussian"}


def test_the_entry_point_writes_a_new_folder_and_leaves_the_run(
  tmp_path: Path,
) -> None:
  """``--out`` must hold the merged cell, and the run must not change.

  A summary reads the copy with ``--supersede``; an entry point writing into
  the run would overwrite the frozen inputs of results already cited.
  """
  run = tmp_path / "run"
  key, _ = _cell(run, true=True)
  before = {
    p.name: p.read_bytes()
    for p in (run / "cells" / key).iterdir()
    if p.is_file()
  }
  out = tmp_path / "new"
  argv = ["--in", str(run), "--out", str(out), "--criterion", "bic"]
  assert study_constant.main(argv) == 0
  after = {
    p.name: p.read_bytes()
    for p in (run / "cells" / key).iterdir()
    if p.is_file()
  }
  assert after == before
  merged = pd.read_parquet(out / "cells" / key / "scores.parquet")
  assert {"vine", "chain", "constant"} <= set(merged["decomposition"])
  assert (out / "cells" / key / "DONE").exists()
  record = json.loads((out / "constant.json").read_text())
  assert record["criterion"] == "bic"
  assert record["written"] == [key]
  assert study_constant.main(argv) == 1


def test_the_entry_point_reads_the_written_pseudo_observations(
  tmp_path: Path,
) -> None:
  """``--pseudo-obs`` must read each cell's file from its run, or leave it out.

  The summary writes the transforms into a root of its own, from the copy
  of each cell it reports; a file written from another run's copy would fit
  the constant copulas on transforms the cell's scores were not computed
  from.
  """
  run = tmp_path / "run"
  key, data = _cell(run, true=True)
  inside = run / "cells" / key / study_constant.PSEUDO_OBS
  root = tmp_path / "pseudo"
  (root / "cells" / key).mkdir(parents=True)
  for name, source in (("good", run), ("other", tmp_path / "elsewhere")):
    arrays: dict[str, np.ndarray] = {
      "train": data["train"],
      "test": data["test"],
      "test_true": data["test_true"],
      "meta": np.array(json.dumps({"source_dir": str(source)})),
    }
    np.savez(
      root / "cells" / key / study_constant.PSEUDO_OBS,
      allow_pickle=False,
      **arrays,
    )
    if name == "good":
      inside.unlink()
      result = study_constant.add_constant(
        [run], "parquet", criterion="aic", out=tmp_path / name, pseudo_obs=root
      )
      assert result["written"] == [key]
      arms = pd.read_parquet(tmp_path / name / "cells" / key / "arms.parquet")
      settings = arms.loc[arms["decomposition"] == "constant", "settings"]
      assert {json.loads(t)["transforms"] for t in settings} == {
        study_constant.PSEUDO_OBS
      }
    else:
      result = study_constant.add_constant(
        [run], "parquet", criterion="aic", out=tmp_path / name, pseudo_obs=root
      )
      assert result["written"] == []
      assert "was written from" in str(result["left_out"])


def test_an_overlay_reads_the_pseudo_observations_of_its_run(
  tmp_path: Path,
) -> None:
  """An overlay's cells must take the transforms written from their run.

  S3 d = 3 reads the stored arms and the onedir pass's recalibrated PITs
  through an overlay of the run; the stored arms are the run's, so are the
  transforms the summary wrote from it. Refusing them would leave every
  cell without stored margins out of the constant copulas; a root that is
  no copy of the run must still be refused.
  """
  run = tmp_path / "run"
  key, data = _cell(run, true=True, recal=True)
  (run / "cells" / key / study_constant.PSEUDO_OBS).unlink()
  added = tmp_path / "added" / "cells" / key
  added.mkdir(parents=True)
  shutil.copy2(run / "cells" / key / study_constant.RECAL_PITS, added)
  (added / "DONE").touch()
  out = tmp_path / "overlay"
  overlay.overlay_added(run, tmp_path / "added", out, "parquet")
  root = tmp_path / "pseudo"
  (root / "cells" / key).mkdir(parents=True)
  np.savez(
    root / "cells" / key / study_constant.PSEUDO_OBS,
    allow_pickle=False,
    train=data["train"],
    test=data["test"],
    test_true=data["test_true"],
    meta=np.array(json.dumps({"source_dir": str(run)})),
  )

  def add(name: str) -> dict[str, object]:
    return study_constant.add_constant(
      [run, out],
      "parquet",
      criterion="aic",
      out=tmp_path / name,
      supersede=[(run, out)],
      pseudo_obs=root,
    )

  result = add("through-overlay")
  assert result["written"] == [key]
  pointwise = pd.read_parquet(
    tmp_path / "through-overlay" / "cells" / key / "pointwise.parquet"
  )
  assert "recal-gaussian" in set(pointwise["copula_backend"])
  (out / overlay.RECORD).unlink()
  refused = add("no-record")
  assert refused["written"] == []
  assert "was written from" in str(refused["left_out"])


def test_the_entry_point_writes_only_the_dimensions_asked(
  tmp_path: Path,
) -> None:
  """``--d`` must keep the cells of the dimensions given and no other.

  The first read wants S1 at d <= 10 before the d = 20 cells; a filter that
  matched a key's other numbers (``n500``, a replicate) would write cells of
  any dimension.
  """
  run = tmp_path / "run"
  key, _ = _cell(run, true=True)
  assert "__d3__" in key
  kept = study_constant.add_constant(
    [run], "parquet", criterion="aic", out=tmp_path / "d3", dims=[3]
  )
  assert kept["written"] == [key]
  none = study_constant.add_constant(
    [run], "parquet", criterion="aic", out=tmp_path / "d5", dims=[5, 50]
  )
  assert none["written"] == []
