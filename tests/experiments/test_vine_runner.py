"""Vine runner: arms, context wiring, scoring and the resume guard (hermetic)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvinecopulib as pv
import torch
from pyvinecopulib.core import NonSimplifiedContext, SimplifiedContext

from npcc.core import (
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  RosenblattChaincop,
  RosenblattDist,
  draw_orders,
)
from npcc.core.vinecop import RosenblattVinecop
from npcc.experiments import scenarios, vine_runner, vine_scenarios
from npcc.experiments._study import derive_seed
from npcc.experiments.config import EstimatorSpec, RunConfig
from npcc.experiments.vine_config import VineCell, VineGridConfig


def _grid(*, arms: list[str] | None = None, eval_m: int = 20) -> VineGridConfig:
  return VineGridConfig(
    dims=[3],
    n=[40],
    n_rep=1,
    estimators=[
      EstimatorSpec(label="uni", backend="normal-quantile", transform="logit")
    ],
    arms=["oracle", "random", "tll"] if arms is None else arms,
    eval_x_n=2,
    eval_m=eval_m,
  )


def test_score_is_zero_for_the_truth() -> None:
  """A perfect estimate must score zero, or every metric is biased."""
  p = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
  s = vine_runner.score(p, p)
  assert s["KL"] == pytest.approx(0.0)
  assert s["L1"] == pytest.approx(0.0)
  assert s["ISE"] == pytest.approx(0.0)


def test_random_structure_is_independent_of_the_truth() -> None:
  """A random arm reusing the truth's seed would draw the oracle's structure."""
  matrices = {
    str(vine_runner.random_structure_for(317, 5, rep).matrix.tolist())
    == str(vine_runner.truth_for(317, 5, rep).structure.matrix.tolist())
    for rep in range(5)
  }
  assert matrices == {False}


def test_one_cell_runs_every_arm(register_hermetic_backends: None) -> None:
  """Every configured arm must yield finite scores at every evaluation x."""
  grid = _grid()
  metrics, runtime = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  arms = {row["arm"] for row in metrics}
  assert arms == {"oracle", "random", "tll"}
  assert len(metrics) == 3 * grid.eval_x_n
  assert len(runtime) == 3
  for row in metrics:
    for name in vine_runner.METRIC_NAMES:
      assert math.isfinite(row[name]), name
    assert math.isfinite(row["loglik_true"])


def test_arms_use_their_contexts(
  register_hermetic_backends: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The oracle is simplified; the random and selected arms condition on u_D.

  Swapping them silently would hand the oracle extra information and strip
  an arm on a possibly wrong structure of the conditioning it needs.
  """
  seen: list[type] = []
  original = RosenblattVinecop.__init__

  def spy(
    self: RosenblattVinecop,
    *args: Any,
    **kwargs: Any,
  ) -> None:
    seen.append(type(kwargs["context"]))
    original(self, *args, **kwargs)

  monkeypatch.setattr(RosenblattVinecop, "__init__", spy)
  grid = _grid(arms=["oracle", "random", "selected"])
  vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  assert seen == [SimplifiedContext, NonSimplifiedContext, NonSimplifiedContext]


def _fit(
  arm: str,
  structure: pv.RVineStructure | None,
  y: torch.Tensor,
  x: torch.Tensor,
) -> tuple[Any, RosenblattVinecop, float]:
  """Fit one NPCC arm with the hermetic estimator, on the CPU."""
  return vine_runner._fit_npcc(
    arm,
    _est(),
    structure,
    y,
    x,
    device="cpu",
    projection_grid_size=30,
    batch_size=None,
  )


def _est() -> EstimatorSpec:
  """The hermetic estimator, built once its backend is registered."""
  return EstimatorSpec(
    label="uni", backend="normal-quantile", transform="logit"
  )


def test_the_selected_arm_fits_as_the_random_arm_does(
  register_hermetic_backends: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """On one structure, the selected arm's fit must be the random arm's.

  The arms are compared paired, so a two-step fit that differed from
  ``RosenblattDist.fit`` in anything but the structure -- the margins'
  controls, the data's placement, the copula's context -- would show up in
  selected - random as if the structure caused it.
  """
  truth = vine_runner.truth_for(317, 3, 0)
  y, _, x = vine_scenarios.sample(truth, 60, 11)
  structure = vine_runner.random_structure_for(317, 3, 0)
  monkeypatch.setattr(vine_runner, "select_structure", lambda u: structure)
  torch.manual_seed(5)
  given, _, none = _fit("random", structure, y, x)
  torch.manual_seed(5)
  chosen, vine, seconds = _fit("selected", None, y, x)
  assert math.isnan(none)
  assert seconds >= 0.0
  np.testing.assert_array_equal(
    np.asarray(vine.structure.matrix), np.asarray(structure.matrix)
  )
  y_eval, _, x_eval = vine_scenarios.sample(truth, 20, 12)
  torch.testing.assert_close(
    chosen.pdf(y_eval, x=x_eval), given.pdf(y_eval, x=x_eval), rtol=0, atol=0
  )


def test_the_selection_sees_the_margins_transforms(
  register_hermetic_backends: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The structure is selected on the scale the pair copulas see, not on y.

  Ranks of ``y`` carry the dependence that the margins' shift in ``x``
  induces, which is not the copula's, so a selection on them would choose
  partly on the margins. The scale is the margins' out-of-fold transforms,
  the data the vine is fitted on; the in-sample transforms agree with them
  only up to rounding here, because the hermetic backend ignores its context.
  """
  seen: list[torch.Tensor] = []
  original = vine_runner.select_structure

  def spy(u: torch.Tensor) -> pv.RVineStructure:
    seen.append(u.clone())
    return original(u)

  monkeypatch.setattr(vine_runner, "select_structure", spy)
  truth = vine_runner.truth_for(317, 3, 0)
  y, _, x = vine_scenarios.sample(truth, 60, 11)
  dist, vine, _ = _fit("selected", None, y, x)
  [u] = seen
  oof = RosenblattDist.fitted_copula_data(dist.margins, y, x=x)
  torch.testing.assert_close(u, oof, rtol=0, atol=0)
  np.testing.assert_array_equal(
    np.asarray(vine.structure.matrix), np.asarray(original(u).matrix)
  )


def test_the_selection_follows_the_data() -> None:
  """A selection that ignored its data would hand every cell one structure.

  Data from a D-vine on the path 1 - 3 - 2, not the natural order, with a
  strong Gaussian on both of its first-tree edges: the selection must find
  that tree.
  """
  structure = pv.RVineStructure.from_order([1, 3, 2])
  strong = pv.Bicop(
    family=pv.BicopFamily.gaussian, parameters=np.array([[0.8]])
  )
  truth = pv.Vinecop.from_structure(
    structure=structure, pair_copulas=[[strong, strong], [pv.Bicop()]]
  )
  u = torch.as_tensor(truth.sample(500, seeds=[1]))
  chosen = vine_runner.select_structure(u)
  pairs = {frozenset((a, b)) for a, b, _ in chosen.get_trees()[0]}
  assert pairs == {frozenset((1, 3)), frozenset((3, 2))}


def test_each_npcc_arm_records_its_structure(
  register_hermetic_backends: None,
) -> None:
  """Whether an arm's structure is the truth is read from its runtime row.

  The analysis compares each recorded matrix with the truth's, so a row that
  held another arm's structure, or none, would misreport the recovery; and
  only the selected arm spends time selecting.
  """
  grid = _grid(arms=["oracle", "random", "selected"])
  _, runtime = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  rows = {row["arm"]: row for row in runtime}
  truth = vine_runner.truth_for(317, 3, 0).structure
  drawn = vine_runner.random_structure_for(317, 3, 0)
  assert json.loads(str(rows["oracle"]["structure"])) == (
    np.asarray(truth.matrix).tolist()
  )
  assert json.loads(str(rows["random"]["structure"])) == (
    np.asarray(drawn.matrix).tolist()
  )
  selected = np.asarray(json.loads(str(rows["selected"]["structure"])))
  assert (
    pv.RVineStructure.from_matrix(
      np.asfortranarray(selected.astype(np.uint64))
    ).dim
    == 3
  )
  assert math.isnan(float(rows["oracle"]["selection_time"]))
  assert math.isnan(float(rows["random"]["selection_time"]))
  assert float(rows["selected"]["selection_time"]) >= 0.0


def test_resume_refuses_a_changed_grid(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """Resuming a different grid would silently mix two studies' cells."""
  run = RunConfig(out=tmp_path, device="cpu", fmt="csv")
  vine_runner.run_vine_study(_grid(arms=["tll"]), run)
  with pytest.raises(ValueError, match="resume"):
    vine_runner.run_vine_study(_grid(arms=["tll"], eval_m=30), run, resume=True)


def test_resume_reads_back_done_cells(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A resumed run must return the checkpointed rows, not an empty table."""
  run = RunConfig(out=tmp_path, device="cpu", fmt="csv")
  first, _, _ = vine_runner.run_vine_study(_grid(arms=["tll"]), run)
  again, _, _ = vine_runner.run_vine_study(
    _grid(arms=["tll"]), run, resume=True
  )
  assert len(again) == len(first)
  assert again["KL"].tolist() == pytest.approx(first["KL"].tolist())


def test_tll_baseline_keeps_the_oracle_structure(
  register_hermetic_backends: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A baseline that re-selects its structure would confound the x effect.

  ``kde-tll`` is there to price ignoring the covariate, so it must share the
  oracle's structure rather than pick its own from the data.
  """
  fitted: list[pv.Vinedist] = []
  original = pv.Vinedist.from_data

  def spy(*args: Any, **kwargs: Any) -> pv.Vinedist:
    model = original(*args, **kwargs)
    fitted.append(model)
    return model

  monkeypatch.setattr(pv.Vinedist, "from_data", spy)
  grid = _grid(arms=["tll"])
  vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  truth = vine_runner.truth_for(317, 3, 0)
  assert len(fitted) == 1
  copula = fitted[0].vinecop
  assert isinstance(copula, pv.Vinecop)
  np.testing.assert_array_equal(
    np.asarray(copula.matrix), np.asarray(truth.structure.matrix)
  )


def test_the_signature_fingerprints_the_regimes(
  register_hermetic_backends: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Redefining a regime changes every truth, so it must refuse a resume.

  Moving the tau bounds is not the only way to change the truth: a regime
  can be redefined inside unchanged bounds, as the sine regime once was.
  """
  run = RunConfig(out=Path("unused"), device="cpu")
  grid = _grid(arms=["tll"])
  before = vine_runner.grid_signature(grid, run)
  spec = scenarios.TAU_SCENARIOS["sin"]
  monkeypatch.setitem(
    scenarios.TAU_SCENARIOS,
    "sin",
    scenarios.ScenarioSpec("sin", True, lambda x: torch.full_like(x, 0.3)),
  )
  assert spec is not scenarios.TAU_SCENARIOS["sin"]
  assert vine_runner.grid_signature(grid, run) != before


def test_more_repetitions_resume_on_the_finished_cells(
  register_hermetic_backends: None,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Growing a grid must not refit, or throw away, the cells it already has.

  A cell's output depends on its own (d, n, rep) only, so a signature that
  hashed ``n_rep`` would refuse the resume and force a full rerun.
  """
  run = RunConfig(out=tmp_path, device="cpu", fmt="csv")
  small = _grid(arms=["tll"])
  first, _, _ = vine_runner.run_vine_study(small, run)

  fitted: list[VineCell] = []
  original = vine_runner.summarize_one_cell

  def spy(cell: VineCell, *args: Any, **kwargs: Any) -> Any:
    fitted.append(cell)
    return original(cell, *args, **kwargs)

  monkeypatch.setattr(vine_runner, "summarize_one_cell", spy)
  grown = VineGridConfig(
    dims=small.dims,
    n=small.n,
    n_rep=2,
    estimators=small.estimators,
    arms=small.arms,
    eval_x_n=small.eval_x_n,
    eval_m=small.eval_m,
  )
  again, _, _ = vine_runner.run_vine_study(grown, run, resume=True)
  assert [c.rep for c in fitted] == [1]
  kept = again[again["rep"] == 0]
  assert kept["KL"].tolist() == pytest.approx(first["KL"].tolist())


def _mixture_grid(
  *, arms: list[str], mixture_k: int, backend: str = "linear-gaussian"
) -> VineGridConfig:
  return VineGridConfig(
    dims=[4],
    n=[60],
    n_rep=1,
    estimators=[
      EstimatorSpec(label="lin", backend=backend, transform="probit")
    ],
    arms=arms,
    eval_x_n=2,
    eval_m=30,
    mixture_k=mixture_k,
  )


def _by_arm(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
  out: dict[str, list[dict[str, Any]]] = {}
  for row in rows:
    out.setdefault(str(row["arm"]), []).append(row)
  return out


def test_weighted_random_structures_follow_their_seed() -> None:
  """A member's structure must be a function of the data and its seed alone.

  Otherwise a resumed or rerun cell would mix other members than it scored,
  and members sharing a seed would all be one structure.
  """
  gen = torch.Generator().manual_seed(1)
  z = torch.randn(300, 5, generator=gen, dtype=torch.float64)
  z = z + 0.8 * z[:, [0]]
  u = torch.special.ndtr(z)
  draws = [vine_runner.weighted_random_structure(u, s) for s in (11, 12, 11)]
  matrices = [np.asarray(s.matrix).tolist() for s in draws]
  assert matrices[0] == matrices[2]
  assert matrices[0] != matrices[1]


def test_identical_members_reproduce_the_member() -> None:
  """A mixture of k copies of one density must be that density.

  Dropping the ``- log k`` would shift every mixture log-density by it.
  """
  member = torch.tensor([-3.0, -0.5, 1.25, -800.0], dtype=torch.float64)
  margins = [torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float64)]
  mixture, members = vine_runner.joint_log_densities(
    member.expand(3, -1), margins
  )
  torch.testing.assert_close(mixture, member + margins[0])
  torch.testing.assert_close(members, (member + margins[0]).expand(3, -1))


def test_the_mixtures_kl_is_at_most_its_members_mean() -> None:
  """Jensen's inequality must hold for the Monte-Carlo KL, point by point.

  The log of a mean density is at least the mean of the log-densities at
  every point, so a mixture scored above its members' mean is wired wrong.
  """
  gen = torch.Generator().manual_seed(0)
  z = torch.randn(2000, generator=gen, dtype=torch.float64)
  normal = torch.distributions.Normal(0.0, 1.0)
  log_true = normal.log_prob(z)
  logs = torch.stack(
    [torch.distributions.Normal(mu, 1.0).log_prob(z) for mu in (-0.6, 0.2, 1.0)]
  )
  mixture = vine_runner.mixture_log_density(logs)
  kl_mixture = vine_runner.score(log_true.exp(), mixture.exp())["KL"]
  kl_members = [
    vine_runner.score(log_true.exp(), member.exp())["KL"] for member in logs
  ]
  assert kl_mixture <= float(np.mean(kl_members))
  assert kl_mixture < float(np.mean(kl_members)) - 1e-3


def test_a_mixture_of_one_reproduces_the_selected_arm(
  register_linear_gaussian_backend: None,
) -> None:
  """With k = 1 the mixture is the selected arm, fitted and scored the same.

  Its joint density is assembled from parts rather than through
  ``RosenblattDist.pdf``, so any drift there would show here as a
  mixture that is not its own single member.
  """
  grid = _mixture_grid(arms=["selected", "mixture"], mixture_k=1)
  metrics, runtime = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  rows = _by_arm(metrics)
  assert set(rows) == {"selected", "mixture", "mixture-member-1"}
  for name in (*vine_runner.METRIC_NAMES, "loglik_hat"):
    for arm in ("mixture", "mixture-member-1"):
      assert [r[name] for r in rows[arm]] == pytest.approx(
        [r[name] for r in rows["selected"]], rel=1e-12, abs=1e-12
      ), (arm, name)
  structures = {str(r["arm"]): r["structure"] for r in runtime}
  assert structures["mixture"] == structures["selected"]


def test_the_mixture_scores_itself_and_each_member(
  register_linear_gaussian_backend: None,
) -> None:
  """Every member must be scored, and the mixture by at most their mean KL.

  The paper reads the mixture against its average member; without the
  members' own rows, or with a mean over some other set, it could not.
  """
  k = 3
  grid = _mixture_grid(arms=["selected", "mixture"], mixture_k=k)
  metrics, runtime = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  rows = _by_arm(metrics)
  members = [f"mixture-member-{j}" for j in range(1, k + 1)]
  assert set(rows) == {"selected", "mixture", *members}
  for i, row in enumerate(rows["mixture"]):
    for name in ("KL", "KL_copula"):
      mean = float(np.mean([rows[m][i][name] for m in members]))
      assert row[f"{name}_members_mean"] == pytest.approx(mean)
      assert math.isfinite(row[name])
    assert row["KL"] <= row["KL_members_mean"] + 1e-12
  kls = {m: [r["KL"] for r in rows[m]] for m in members}
  assert len({tuple(v) for v in kls.values()}) > 1
  assert rows["mixture-member-1"][0]["KL"] == pytest.approx(
    rows["selected"][0]["KL"], rel=1e-12
  )
  mixture = next(r for r in runtime if r["arm"] == "mixture")
  matrices = json.loads(str(mixture["mixture_structures"]))
  assert len(matrices) == k
  assert matrices[0] == json.loads(str(mixture["structure"]))
  assert len({str(m) for m in matrices}) > 1
  assert float(mixture["selection_time"]) >= 0.0


def test_the_signature_reads_k_only_for_a_mixture(
  register_linear_gaussian_backend: None,
) -> None:
  """k changes a mixture's cells, and nothing else's.

  Hashing it for every grid would refuse to resume a run made before the
  arm existed; not hashing it would resume a mixture of 5 as one of 3.
  """
  run = RunConfig(out=Path("unused"), device="cpu")
  plain = [_mixture_grid(arms=["random"], mixture_k=k) for k in (3, 5)]
  assert len({vine_runner.grid_signature(g, run) for g in plain}) == 1
  mixed = [_mixture_grid(arms=["mixture"], mixture_k=k) for k in (3, 5)]
  assert len({vine_runner.grid_signature(g, run) for g in mixed}) == 2


def _chain_grid(
  *, arms: list[str], chain_k: int, dims: list[int] | None = None
) -> VineGridConfig:
  return VineGridConfig(
    dims=[3] if dims is None else dims,
    n=[60],
    n_rep=1,
    estimators=[
      EstimatorSpec(label="lin", backend="linear-gaussian", transform="probit")
    ],
    arms=arms,
    eval_x_n=2,
    eval_m=30,
    chain_k=chain_k,
  )


def test_the_chain_scores_itself_and_each_order(
  register_linear_gaussian_backend: None,
) -> None:
  """Every order must be scored, and the chain by at most their mean KL.

  E11 reads the chain mixture against its average order and its best one;
  without the orders' own rows, or with a mean over some other set, it
  could not, and a chain whose KL exceeded its orders' mean would be wired
  wrong (Jensen's inequality bounds it at every x).
  """
  k = 3
  grid = _chain_grid(arms=["chain"], chain_k=k)
  metrics, runtime = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  rows = _by_arm(metrics)
  orders = [f"chain-m{j}" for j in range(1, k + 1)]
  assert set(rows) == {"chain", *orders}
  for arm in rows:
    assert len(rows[arm]) == grid.eval_x_n
    for row in rows[arm]:
      for name in vine_runner.METRIC_NAMES:
        assert math.isfinite(row[name]), (arm, name)
  for i, row in enumerate(rows["chain"]):
    for name in ("KL", "KL_copula"):
      mean = float(np.mean([rows[m][i][name] for m in orders]))
      assert row[f"{name}_members_mean"] == pytest.approx(mean)
      assert row[name] <= row[f"{name}_members_mean"] + 1e-12
  assert len({tuple(r["KL"] for r in rows[m]) for m in orders}) == k
  [record] = runtime
  assert record["arm"] == "chain"
  assert json.loads(str(record["chain_orders"])) == vine_runner.chain_orders(
    317, 3, 0, k
  )
  assert float(record["fit_time"]) > 0.0


def test_a_chain_of_one_order_is_that_order(
  register_linear_gaussian_backend: None,
) -> None:
  """With k = 1 the chain mixture is its single order, scored the same.

  The mixture's joint density is assembled from parts -- the margins, the
  log-sum-exp less log k -- so any drift there would show as a mixture that
  is not its own single member.
  """
  grid = _chain_grid(arms=["chain"], chain_k=1)
  metrics, _ = vine_runner.summarize_one_cell(
    grid.cells()[0], grid, base_seed=317, device="cpu"
  )
  rows = _by_arm(metrics)
  assert set(rows) == {"chain", "chain-m1"}
  for name in (*vine_runner.METRIC_NAMES, "loglik_hat"):
    assert [r[name] for r in rows["chain"]] == pytest.approx(
      [r[name] for r in rows["chain-m1"]], rel=1e-12, abs=1e-12
    ), name


def test_orders_and_factor_seeds_follow_derive_seed(
  register_linear_gaussian_backend: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Each order and each order's torch seed must be a function of its key.

  Orders come from (d, rep) alone, so every n in a repetition mixes the same
  ones, and seeds from the cell, the estimator, the order and the factor, so
  a rerun reproduces the cell and no two factors share a draw; an order's
  fit is seeded with its first factor's. The orders are fitted on the
  margins' transforms, as the vines are.
  """
  seen: list[tuple[list[int], int, torch.Tensor]] = []
  original = RosenblattChaincop.fit

  def spy(self: Any, u: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
    seen.append((list(self.order), torch.initial_seed(), u.clone()))
    return original(self, u, *args, **kwargs)

  monkeypatch.setattr(RosenblattChaincop, "fit", spy)
  k, d = 4, 5
  grid = _chain_grid(arms=["chain"], chain_k=k, dims=[d])
  cell = grid.cells()[0]
  vine_runner.summarize_one_cell(cell, grid, base_seed=317, device="cpu")

  orders = vine_runner.chain_orders(317, d, 0, k)
  assert orders == vine_runner.chain_orders(317, d, 0, k)
  assert orders == [
    draw_orders(d, [derive_seed(317, "chain", d, 0, j)])[0]
    for j in range(1, k + 1)
  ]
  assert len({tuple(o) for o in orders}) > 1
  assert [order for order, _, _ in seen] == orders

  cell_seed = derive_seed(317, "cell", d, cell.n, 0)
  est = grid.estimators[0]
  seeds = [
    vine_runner.chain_factor_seeds(cell_seed, est.estimator_id, j, d)
    for j in range(1, k + 1)
  ]
  assert seeds == [
    [
      derive_seed(cell_seed, "chain", est.estimator_id, j, f)
      for f in range(2, d + 1)
    ]
    for j in range(1, k + 1)
  ]
  assert [s for _, s, _ in seen] == [row[0] for row in seeds]
  flat = [s for row in seeds for s in row]
  assert len(set(flat)) == len(flat)

  y, _, x = vine_runner.training_sample(317, cell)
  controls = est.controls(
    FitControlsRosenblattVinecop,
    device="cpu",
    projection_grid_size=grid.projection_grid_size,
    batch_size=None,
  )
  _, u = vine_runner._fit_margins(controls, y, x)
  for _, _, fitted_on in seen:
    torch.testing.assert_close(fitted_on, u, rtol=1e-10, atol=1e-12)


def test_a_mixture_of_chain_densities_is_pointwise_above_its_orders_mean(
  register_linear_gaussian_backend: None,
) -> None:
  """The log of a mean density is at least the mean of the log-densities.

  At every point, so a chain mixture below its orders' mean anywhere -- a
  dropped ``- log k``, or orders mixed on different points -- is wired
  wrong.
  """
  truth = vine_runner.truth_for(317, 4, 0)
  _, u, x = vine_scenarios.sample(truth, 80, 11)
  _, u_eval, x_eval = vine_scenarios.sample(truth, 50, 12)
  controls = FitControlsRosenblattBicop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  logs = torch.stack(
    [
      RosenblattChaincop(order).fit(u, controls, x=x).logpdf(u_eval, x=x_eval)
      for order in vine_runner.chain_orders(317, 4, 0, 3)
    ]
  )
  mixture = vine_runner.mixture_log_density(logs)
  assert bool((mixture >= logs.mean(dim=0) - 1e-12).all())
  assert float((mixture - logs.mean(dim=0)).max()) > 1e-6


def test_the_signature_reads_chain_k_only_for_a_chain(
  register_linear_gaussian_backend: None,
) -> None:
  """chain_k changes a chain's cells, and nothing else's.

  Hashing it for every grid would refuse to resume every run made before the
  arm existed; not hashing it would resume a chain of 5 orders as one of 3.
  """
  run = RunConfig(out=Path("unused"), device="cpu")
  plain = [_chain_grid(arms=["random"], chain_k=k) for k in (3, 5)]
  assert len({vine_runner.grid_signature(g, run) for g in plain}) == 1
  chained = [_chain_grid(arms=["chain"], chain_k=k) for k in (3, 5)]
  assert len({vine_runner.grid_signature(g, run) for g in chained}) == 2


#: fa7aee3's ``chain_orders(317, d, rep, 5)``, when an order could repeat:
#: the rule's backward compatibility is pinned against these draws.
_FA7AEE3_ORDERS = {
  (10, 0): [
    [1, 7, 6, 3, 9, 10, 4, 8, 2, 5],
    [1, 3, 6, 9, 5, 2, 4, 7, 10, 8],
    [2, 1, 4, 7, 9, 10, 5, 6, 8, 3],
    [3, 5, 1, 6, 10, 4, 9, 2, 7, 8],
    [10, 9, 6, 7, 4, 1, 2, 8, 5, 3],
  ],
  (5, 0): [
    [5, 1, 2, 3, 4],
    [4, 5, 3, 1, 2],
    [1, 4, 3, 5, 2],
    [1, 4, 5, 2, 3],
    [4, 5, 1, 3, 2],
  ],
  (5, 7): [
    [1, 3, 4, 2, 5],
    [1, 5, 2, 4, 3],
    [4, 5, 1, 3, 2],
    [5, 1, 3, 2, 4],
    [1, 3, 4, 2, 5],
  ],
  (3, 0): [[1, 2, 3], [3, 2, 1], [3, 1, 2], [2, 1, 3], [1, 2, 3]],
}


@pytest.mark.parametrize(("d", "rep"), sorted(_FA7AEE3_ORDERS))
def test_chain_orders_are_distinct_and_unchanged_where_none_repeated(
  d: int, rep: int
) -> None:
  """K = min(k, d!) distinct orders, the earlier draws kept where distinct.

  An order drawn twice weighs twice in an equal-weight mixture, which at
  d = 3 is the rule rather than the exception. The fix redraws a repeat from
  the same order's generator, so a cell whose orders were already distinct,
  as every d = 10 cell of the runs before it, keeps them bitwise; only a
  repeated order changes.
  """
  old = _FA7AEE3_ORDERS[(d, rep)]
  new = vine_runner.chain_orders(317, d, rep, 5)
  assert len({tuple(o) for o in new}) == len(new) == 5
  for j, order in enumerate(old):
    if order not in old[:j]:
      assert new[j] == order
    else:
      assert new[j] not in old[:j]
  if len({tuple(o) for o in old}) == 5:
    assert new == old


def test_every_order_is_drawn_when_fewer_exist_than_asked() -> None:
  """With d! < k the mixture is over every order, each once."""
  orders = vine_runner.chain_orders(317, 3, 0, 9)
  assert sorted(map(tuple, orders)) == sorted(itertools.permutations([1, 2, 3]))
  assert vine_runner.chain_orders(317, 3, 0, 5) == orders[:5]
  assert sorted(map(tuple, vine_runner.chain_orders(317, 2, 4, 5))) == [
    (1, 2),
    (2, 1),
  ]
