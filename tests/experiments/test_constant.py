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
from npcc.experiments._study import RunConfig
from npcc.experiments.constant import (
  EPS,
  EXCLUDED_FAMILIES,
  FAMILIES,
  GAUSSIAN,
  LOG_FLOOR,
  SELECTION_CRITERION,
  TLL_VINE,
  VINE,
  ConstantSampler,
  GaussianCopula,
  TreeVine,
  constant_samplers,
  fit_constant,
  fit_mixture,
  fit_tll_vine,
  log_mean_exp,
  pair_table_csv,
  structure_from_json,
  structure_json,
)
from npcc.experiments.study import constant as study_constant
from npcc.experiments.study import overlay, runner
from npcc.experiments.study.config import load_study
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
  families = [[p.family for p in tree] for tree in member.pair_copulas]
  assert families == [
    [pv.BicopFamily.clayton, pv.BicopFamily.gaussian],
    [pv.BicopFamily.indep],
  ]
  clayton = member.pair_copulas[0][0]
  assert clayton.parameters[0, 0] == pytest.approx(3.0, rel=0.15)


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
  densities = np.stack([np.exp(m.logpdf(at)) for m in fitted.members])
  logs = fitted.logpdf(at)
  np.testing.assert_allclose(
    logs[VINE], np.log(densities.mean(axis=0)), rtol=1e-10
  )
  np.testing.assert_allclose(
    log_mean_exp(np.log(densities)), np.log(densities.mean(axis=0))
  )
  assert [structure_json(m.structure) for m in fitted.members] == [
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
  assert structure_json(vine.structure) == structure_json(_structures()[0])
  for tree in vine.pair_copulas:
    assert all(p.family == pv.BicopFamily.tll for p in tree)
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
      draws[pick], member.vinecop().inverse_rosenblatt(levels[pick])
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


def _four() -> tuple[np.ndarray, list[pv.RVineStructure]]:
  """A sample of a known vine on four variables, and two structures.

  Dissmann's structure for the sample, which is neither a C- nor a D-vine
  in general, and a D-vine, so that both arguments of a pair are read
  from either h-function somewhere.
  """
  pairs = [
    [
      pv.Bicop(pv.BicopFamily.clayton, parameters=np.array([[2.0]])),
      pv.Bicop(pv.BicopFamily.gumbel, 90, parameters=np.array([[1.6]])),
      pv.Bicop(pv.BicopFamily.frank, parameters=np.array([[4.0]])),
    ],
    [
      pv.Bicop(pv.BicopFamily.gaussian, parameters=np.array([[0.5]])),
      pv.Bicop(pv.BicopFamily.joe, 180, parameters=np.array([[1.8]])),
    ],
    [pv.Bicop(pv.BicopFamily.student, parameters=np.array([[0.3], [6.0]]))],
  ]
  truth = pv.Vinecop.from_structure(
    pv.RVineStructure.from_order([2, 4, 1, 3]), pair_copulas=pairs
  )
  u = truth.sample(600, seeds=[11])
  dissmann = pv.Vinecop.from_data(u).structure
  return u, [dissmann, pv.RVineStructure.from_order([1, 2, 3, 4])]


def _no_clamp_acts(vine: TreeVine, u: np.ndarray) -> np.ndarray:
  """The rows of ``u`` at which no pair argument is clamped."""
  seen: list[np.ndarray] = []

  class Recorder:
    def __init__(self, bicop: pv.Bicop) -> None:
      self.bicop = bicop

    def pdf(self, x: np.ndarray) -> np.ndarray:
      seen.append(np.asarray(((x < EPS) | (x > 1.0 - EPS)).any(axis=1)))
      return np.asarray(self.bicop.pdf(x))

    def hfunc1(self, x: np.ndarray) -> np.ndarray:
      return np.asarray(self.bicop.hfunc1(x))

    def hfunc2(self, x: np.ndarray) -> np.ndarray:
      return np.asarray(self.bicop.hfunc2(x))

  # The recorder stands in for each pair copula, duck-typed, to see the
  # arguments before the walk clamps them; the cast states the stand-in.
  wrapped = tuple(
    tuple(cast("pv.Bicop", Recorder(b)) for b in tree)
    for tree in vine.pair_copulas
  )
  TreeVine(vine.structure, wrapped, eps=0.0).logpdf(u)
  return ~np.any(seen, axis=0)


@pytest.mark.parametrize("families", ["selected", "tll"])
def test_the_recursion_is_pyvinecopulibs_where_no_clamp_acts(
  families: str,
) -> None:
  """Fit and density must be pyvinecopulib's wherever no argument is clamped.

  The walk reads each pair's arguments from the natural-order arrays as
  vinecopulib does; reading the wrong h-function, or the wrong column, still
  gives a density that is finite and plausible, but not the vine's.
  """
  u, structures = _four()
  chosen = FAMILIES if families == "selected" else (pv.BicopFamily.tll,)
  bicop = pv.FitControlsBicop(
    family_set=list(chosen), selection_criterion="aic"
  )
  vinecop = pv.FitControlsVinecop(
    family_set=list(chosen), selection_criterion="aic"
  )
  rng = np.random.default_rng(12)
  at = rng.uniform(0.001, 0.999, (300, 4))
  for structure in structures:
    mine = TreeVine.from_data(u, bicop, structure=structure)
    theirs = pv.Vinecop.from_data(u, structure=structure, controls=vinecop)
    for t, tree in enumerate(mine.pair_copulas):
      for e, pair in enumerate(tree):
        other = theirs.get_pair_copula(t, e)
        assert (pair.family, pair.rotation) == (other.family, other.rotation)
        np.testing.assert_allclose(
          pair.parameters, other.parameters, rtol=1e-10
        )
    interior = _no_clamp_acts(mine, at)
    assert interior.mean() > 0.5
    np.testing.assert_allclose(
      mine.logpdf(at)[interior],
      np.log(theirs.pdf(at))[interior],
      rtol=1e-10,
      atol=1e-12,
    )
    assert (mine.train_nonfinite, mine.train_floor) == (0, 0)


def test_every_tree_clamps_its_arguments() -> None:
  """An h-function value outside ``[eps, 1 - eps]`` must reach the next tree
  clamped.

  pyvinecopulib clamps at ``1e-10``, so a strong first tree hands the second
  arguments ``1e4`` times closer to the boundary than the chain and the vine
  ever read; the clamp must act in every tree, not only on the inputs.
  """
  structure = pv.RVineStructure.from_order([1, 2, 3])
  first = pv.Bicop(pv.BicopFamily.clayton, parameters=np.array([[8.0]]))
  second = pv.Bicop(pv.BicopFamily.gaussian, parameters=np.array([[0.3]]))
  third = pv.Bicop(pv.BicopFamily.gaussian, parameters=np.array([[0.4]]))
  vine = TreeVine(structure, ((first, second), (third,)))
  at = np.array([[0.2, 1e-5, 0.6], [0.4, 0.5, 0.6]])
  assert not _no_clamp_acts(vine, at)[0]
  assert _no_clamp_acts(vine, at)[1]
  logs = vine.pair_logpdf(at)
  assert np.isfinite(logs).all()
  wide = TreeVine(structure, vine.pair_copulas, eps=1e-12).pair_logpdf(at)
  np.testing.assert_allclose(logs[1], wide[1], rtol=1e-12)
  np.testing.assert_allclose(logs[0, :2], wide[0, :2], rtol=1e-12)
  assert logs[0, 2] != pytest.approx(wide[0, 2], rel=1e-3)


def _gumbel_logc(theta: float, u: float, v: float) -> float:
  """Gumbel's log copula density in 50-digit arithmetic, closed form.

  ``c = C / (u v) (x y)^(theta - 1) A^(2 / theta - 2) (1 + (theta - 1)
  A^(-1 / theta))`` with ``x = -log u``, ``y = -log v``, ``A = x^theta +
  y^theta`` and ``C = exp(-A^(1 / theta))``; after Experiments'
  ``library-densities/exact.py`` (2026-12-25), which differentiates the
  distribution function in 300-digit arithmetic instead.
  """
  mp = pytest.importorskip("mpmath")
  with mp.workdps(50):
    t, a, b = mp.mpf(theta), mp.mpf(u), mp.mpf(v)
    x, y = -mp.log(a), -mp.log(b)
    big = x**t + y**t
    return float(
      -(big ** (1 / t))
      - mp.log(a * b)
      + (t - 1) * mp.log(x * y)
      + (2 / t - 2) * mp.log(big)
      + mp.log(1 + (t - 1) * big ** (-1 / t))
    )


def test_the_bb_families_are_left_out_and_the_failing_pair_is_exact() -> None:
  """No BB family may be a candidate, and the S1 cell's failing pairs must be
  exact.

  In pyvinecopulib 1.0.0, BB1 with its first parameter near 0 returns NaN
  at points such as these, taken from S1 cell ``iid__mixture-4db11428.
  6b53d86b__d10__n1000__tabpfn-quantiles__pf5__r5``, where its limit,
  Gumbel's copula, is finite; ``Bicop.select`` skips such points, so the
  broken family won the selection. The vine must give that limit's exact
  density there, and a fit on a sample of it must select no BB family.
  """
  assert not set(FAMILIES) & set(EXCLUDED_FAMILIES)
  assert set(FAMILIES) | set(EXCLUDED_FAMILIES) == set(
    pv.FitControlsBicop().family_set
  )
  theta = 1.0766
  limit = pv.Bicop(pv.BicopFamily.gumbel, 270, parameters=np.array([[theta]]))
  points = np.array(
    [
      [0.682903281581087, 1.607130157832426e-05],
      [0.9999407189645597, 3.598521535919108e-05],
      [0.056710536175222745, 5.793382167984579e-05],
    ]
  )
  exact = [_gumbel_logc(theta, a, 1.0 - b) for a, b in points]
  structure = pv.RVineStructure.from_order([1, 2])
  vine = TreeVine(structure, ((limit,),))
  np.testing.assert_allclose(vine.logpdf(points), exact, rtol=1e-8)
  fitted = TreeVine.from_data(
    limit.sample(2000, seeds=[5]),
    pv.FitControlsBicop(family_set=list(FAMILIES), selection_criterion="aic"),
    structure=structure,
  )
  assert fitted.pair_copulas[0][0].family not in EXCLUDED_FAMILIES
  logs = fitted.logpdf(points)
  assert np.isfinite(logs).all()
  assert (logs > LOG_FLOOR + 1.0).all()


def test_a_broken_pair_density_is_counted_never_floored() -> None:
  """A pair density of zero, NaN or at the floor must be counted and kept.

  pyvinecopulib floors a density at the smallest normal ``float64``; summed
  as it is, such a pair is a finite log density of about -708 that no
  count of non-finite values sees, and flooring a NaN would hide a broken
  evaluation behind a plausible number.
  """

  class Fixed:
    def __init__(self, values: list[float]) -> None:
      self.values = np.array(values)

    def pdf(self, x: np.ndarray) -> np.ndarray:
      return self.values[: len(x)]

    def hfunc1(self, x: np.ndarray) -> np.ndarray:
      return x[:, 1]

    def hfunc2(self, x: np.ndarray) -> np.ndarray:
      return x[:, 0]

  # Each stand-in returns fixed densities, duck-typed for a pair copula;
  # the cast states it.
  broken = cast("pv.Bicop", Fixed([1.0, 0.0, np.nan, np.finfo(float).tiny]))
  vine = TreeVine(pv.RVineStructure.from_order([1, 2]), ((broken,),))
  at = np.full((4, 2), 0.5)
  logs = vine.logpdf(at)
  assert logs[0] == 0.0
  assert logs[1] == -np.inf
  assert np.isnan(logs[2])
  assert logs[3] == pytest.approx(LOG_FLOOR)
  nonfinite, floor = vine.broken(at)
  assert nonfinite.tolist() == [False, True, True, False]
  assert floor.tolist() == [False, False, False, True]


def test_every_pair_copula_is_listed() -> None:
  """Every fitted pair must be a row, with its parameters in the library's
  order.

  The exact-density check reads these rows; a parameter in the wrong
  column, or a member left out, would check another copula than the one
  that was scored.
  """
  _, u = _known(400)
  fitted = fit_constant(u, _structures(), criterion="aic")
  pairs = fitted.pairs()
  assert list(pairs.columns[:3]) == ["arm", "member", "tree"]
  assert len(pairs) == 3 * 3 + 3
  for row in pairs[pairs["arm"] == VINE].itertuples():
    bicop = fitted.members[row.member].pair_copulas[row.tree][row.edge]
    assert row.family == bicop.family.name
    values = np.asarray(bicop.parameters).ravel()
    got = [row.p1, row.p2, row.p3][: len(values)]
    np.testing.assert_array_equal(got, values)
    assert row.rotation == bicop.rotation
  csv = pair_table_csv(pairs)
  assert list(csv.columns) == ["family", "rotation", "p1", "p2", "p3"]
  assert not set(csv["family"]) & {"tll", "indep"}
  assert not csv.duplicated().any()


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
  assert (arms["floor_fitted"] == 0).all()
  assert (arms["floor_true"] == 0).all()
  assert (arms.loc[["vine", "tll-vine"], "nonfinite_train"] == 0).all()
  assert arms.loc["gaussian", ["nonfinite_train", "floor_train"]].isna().all()
  pairs = new["constant_pairs"]
  assert len(pairs) == 3 * 3 + 3
  vine_pairs = pairs[pairs["copula_backend"] == "vine"]
  assert sorted(vine_pairs["member"].unique()) == [0, 1, 2]
  assert set(vine_pairs["tree"]) == {0, 1}
  assert not set(vine_pairs["family"]) & {
    str(f).split(".")[-1] for f in EXCLUDED_FAMILIES
  }
  tll = pairs[pairs["copula_backend"] == "tll-vine"]
  assert (tll["family"] == "tll").all()
  assert tll[["rotation", "p1"]].isna().all().all()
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
  gathered = pd.read_parquet(out / "constant_pairs.parquet")
  assert set(gathered["cell"]) == {key}
  parametric = pd.read_csv(out / "constant_pairs_parametric.csv")
  assert list(parametric.columns) == ["family", "rotation", "p1", "p2", "p3"]
  assert not set(parametric["family"]) & {"tll", "indep"}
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
  # The added cell holds the recalibrated PITs alone, so no arm is named:
  # the overlay leaves out a cell whose added copy lacks a named arm.
  overlay.overlay_added(run, tmp_path / "added", out, "parquet", arms=())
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


_STUDY = """
[study]
name = "workers"
settings = ["iid"]
d = [3]
n = [60]
reps = 2
backends = ["linear-gaussian"]
copula_backends = ["linear-gaussian"]
k_max = 2
test_points = 16

[[study.dgps]]
label = "vine"
kind = "vine"
"""


def test_the_entry_point_draws_the_truth_again_in_worker_processes(
  register_linear_gaussian_backend: None, tmp_path: Path
) -> None:
  """``--config`` with ``--workers 2`` must score every cell's copula.

  Each cell's job carries its study to a worker process, which draws the
  true test transforms again. A study that cannot be pickled fails the
  pool before any cell, and one that reached the worker without its
  configuration would leave ``copula_kl`` out of every constant arm.
  """
  path = tmp_path / "study.toml"
  path.write_text(_STUDY)
  config = load_study(path)
  run = tmp_path / "run"
  runner.run_study(config, RunConfig(out=run, device="cpu"))
  keys = sorted(p.name for p in (run / "cells").iterdir())
  assert len(keys) == 2
  out = tmp_path / "new"
  argv = ["--in", str(run), "--out", str(out), "--criterion", "aic"]
  argv += ["--config", str(path), "--base-seed", "317", "--workers", "2"]
  assert study_constant.main(argv) == 0
  record = json.loads((out / "constant.json").read_text())
  assert sorted(record["written"]) == keys
  for key in keys:
    scores = pd.read_parquet(out / "cells" / key / "scores.parquet")
    constant = scores[scores["decomposition"] == "constant"]
    assert set(constant["metric"]) == {"kl", "copula_kl"}


def test_worker_processes_write_what_one_process_writes(
  register_linear_gaussian_backend: None, tmp_path: Path
) -> None:
  """A study's cells must come out of a pool as they do in one process.

  Each job crosses to its worker as a pickle and its study is frozen again
  there without the load-time checks. A study whose state came back other
  than the parent's -- a mapping lost or thawed, another truth drawn --
  would score its cells against another truth, and only the numbers would
  show it. The wall-clock tables, ``timing`` and ``arms``, are left out.
  """
  path = tmp_path / "study.toml"
  path.write_text(_STUDY)
  config = load_study(path)
  run = tmp_path / "run"
  runner.run_study(config, RunConfig(out=run, device="cpu"))
  keys = sorted(p.name for p in (run / "cells").iterdir())
  outs = {}
  for workers in (1, 2):
    outs[workers] = tmp_path / f"workers{workers}"
    record = study_constant.add_constant(
      [run],
      "parquet",
      criterion="aic",
      out=outs[workers],
      configs=[config],
      base_seed=317,
      workers=workers,
    )
    assert sorted(cast("list[str]", record["written"])) == keys
  tables = ("scores", "pointwise", "members", study_constant.PAIRS)
  for key in keys:
    for name in tables:
      one, two = (
        pd.read_parquet(outs[w] / "cells" / key / f"{name}.parquet")
        for w in (1, 2)
      )
      pd.testing.assert_frame_equal(one, two)
    scores = pd.read_parquet(outs[2] / "cells" / key / "scores.parquet")
    constant = scores[scores["decomposition"] == "constant"]
    assert set(constant["metric"]) == {"kl", "copula_kl"}
