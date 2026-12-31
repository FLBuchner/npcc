"""S4-d, constant dependence: S1's vine truth with constant pair copulas.

S4-d's differences are paired with S1's by replicate, so its truth must be
S1's vine drawn from the same seeds with the dependence shapes alone
replaced, its cells must draw with S1's seeds, and its summary must pair
each replicate with S1's.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.experiments.dgps import VineDGP, draw_dgp, sobol_test_points
from npcc.experiments.study import runner
from npcc.experiments.study.config import (
  Cell,
  DgpSpec,
  StudyConfig,
  load_study,
)
from npcc.experiments.study.runner import DGPS, cell_seeds, member_seed
from npcc.experiments.summary import cli, simulation
from npcc.experiments.summary.collect import Adopted, collect
from tests.experiments._study_cells import Ratios, write_cell

CONFIGS = Path(__file__).parents[2] / "configs"
#: S1's base seed, as its jobs ran.
BASE_SEED = 317
TABPFN = "tabpfn-quantiles"
ONEDIR = "vine-folds10-onedir"


def _studies() -> tuple[list[Cell], dict[str, Cell]]:
  """S4-d's cells, and S1's vine cells by the S4-d key they pair with."""
  s1 = load_study(CONFIGS / "study_s1.toml")
  s4d = load_study(CONFIGS / "study_s4d.toml")
  vine = next(g for g in s1.dgps if g.label == "vine")
  by_key = {c.key: c for c in s1.cells() if c.dgp.label == "vine"}
  twins = {
    cell.key: by_key[replace(cell, dgp=vine).key] for cell in s4d.cells()
  }
  return s4d.cells(), twins


def _truths(cell: Cell, twin: Cell) -> tuple[VineDGP, VineDGP]:
  """S4-d's truth of ``cell`` and S1's of ``twin``, each from its seeds."""
  s1 = load_study(CONFIGS / "study_s1.toml")
  s4d = load_study(CONFIGS / "study_s4d.toml")
  ours = DGPS.draw_dgp(
    cell.dgp.kind,
    cell.d,
    seed=cell_seeds(cell, s4d, BASE_SEED)["truth"],
    **cell.dgp.params_for(cell.setting),
  )
  theirs = DGPS.draw_dgp(
    twin.dgp.kind, twin.d, seed=cell_seeds(twin, s1, BASE_SEED)["truth"]
  )
  assert isinstance(ours, VineDGP)
  assert isinstance(theirs, VineDGP)
  return ours, theirs


def test_s4d_runs_the_plans_grid_under_s1s_seeds() -> None:
  """S4-d is d = 5 and 10, n = 1000, TabPFN, 10 replicates, with S1's
  10-fold vine and its one-direction density; a config that drifted from
  the plan would spend its GPU hours on cells the paper cannot pair."""
  s1 = load_study(CONFIGS / "study_s1.toml")
  s4d = load_study(CONFIGS / "study_s4d.toml")
  assert s4d.seed_root == s1.seed_root == "s1"
  assert s4d.test_sizes() == s1.test_sizes()
  assert {(c.d, c.n, c.backend) for c in s4d.cells()} == {
    (5, 1000, TABPFN),
    (10, 1000, TABPFN),
  }
  assert sorted({c.rep for c in s4d.cells()}) == list(range(10))
  assert s4d.training_at("vine", 5) == s4d.training_at("vine", 10) == "folds10"
  assert dict(s4d.outputs) == {"vine": ("onedir",)}
  assert s4d.independence


def test_every_s4d_cell_draws_with_its_s1_cells_seeds() -> None:
  """A seed derived from S4-d's own DGP key would give replicate r another
  structure, other margins and other test points than S1's replicate r,
  and the paired S1 - S4-d differences would be those of unrelated
  truths."""
  s1 = load_study(CONFIGS / "study_s1.toml")
  s4d = load_study(CONFIGS / "study_s4d.toml")
  cells, twins = _studies()
  assert len(cells) == 20
  for cell in cells:
    twin = twins[cell.key]
    assert cell.key != twin.key
    ours = cell_seeds(cell, s4d, BASE_SEED)
    theirs = cell_seeds(twin, s1, BASE_SEED)
    assert ours | {"torch": 0} == theirs | {"torch": 0}
    for decomposition in ("chain", "vine"):
      assert member_seed(cell, s4d, BASE_SEED, decomposition) == member_seed(
        twin, s1, BASE_SEED, decomposition
      )


@pytest.mark.parametrize("d", [5, 10])
def test_each_replicates_truth_is_s1s_bar_the_dependence_shapes(
  d: int,
) -> None:
  """The flag must replace the drawn shapes without spending a random
  number of its own: one draw more or less would move the families,
  rotations and margins of S4-d's truth away from S1's, replicate by
  replicate, and the pairing would hold in name only."""
  cells, twins = _studies()
  changed = 0
  for cell in (c for c in cells if c.d == d):
    ours, theirs = _truths(cell, twins[cell.key])
    assert np.array_equal(
      np.asarray(ours.structure.matrix), np.asarray(theirs.structure.matrix)
    )
    assert ours.margins == theirs.margins
    for mine, s1s in zip(ours.edges, theirs.edges, strict=True):
      for e, f in zip(mine, s1s, strict=True):
        assert (e.family, e.rotation) == (f.family, f.rotation)
        assert e.shape == "constant"
        changed += f.shape != "constant"
  # S1's shapes are drawn from four, so most edges change.
  assert changed > 0


@pytest.mark.parametrize("d", [5, 10])
def test_each_replicate_shares_s1s_covariates_and_uniforms(d: int) -> None:
  """S4-d's training and test covariates must be S1's, and its responses
  S1's uniforms mapped through its own truth: a test design that drifted
  would pair the two studies' divergences on different points."""
  s1 = load_study(CONFIGS / "study_s1.toml")
  s4d = load_study(CONFIGS / "study_s4d.toml")
  cells, twins = _studies()
  cell = next(c for c in cells if c.d == d and c.rep == 3)
  twin = twins[cell.key]
  ours, theirs = _truths(cell, twin)
  seeds = cell_seeds(cell, s4d, BASE_SEED)
  assert seeds["test"] == cell_seeds(twin, s1, BASE_SEED)["test"]
  x, y = sobol_test_points(ours, m=64, seed=seeds["test"])
  x1, y1 = sobol_test_points(theirs, m=64, seed=seeds["test"])
  torch.testing.assert_close(x, x1, rtol=0.0, atol=0.0)
  assert not torch.allclose(y, y1)
  w = ours.rosenblatt(ours.margin_cdf(y, x), x)
  w1 = theirs.rosenblatt(theirs.margin_cdf(y1, x1), x1)
  torch.testing.assert_close(w, w1, rtol=1e-6, atol=1e-8)
  gen = torch.Generator().manual_seed(seeds["train"])
  gen1 = torch.Generator().manual_seed(seeds["train"])
  xt, xt1 = ours.sample_x(50, gen), theirs.sample_x(50, gen1)
  torch.testing.assert_close(xt, xt1, rtol=0.0, atol=0.0)
  yt, yt1 = ours.sample(xt, gen), theirs.sample(xt1, gen1)
  wt = ours.rosenblatt(ours.margin_cdf(yt, xt), xt)
  wt1 = theirs.rosenblatt(theirs.margin_cdf(yt1, xt1), xt1)
  torch.testing.assert_close(wt, wt1, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("d", [5, 10])
def test_no_pair_copula_moves_with_the_covariates(d: int) -> None:
  """S4-d is the control where the covariates carry nothing about the
  dependence; a pair copula that still moved with x would make it a
  weaker S1, and the S1 - S4-d difference would understate what the
  covariates add."""
  truth = draw_dgp("vine", d, seed=11, constant_dependence=True)
  assert isinstance(truth, VineDGP)
  rng = np.random.default_rng(0)
  x = torch.from_numpy(rng.uniform(size=(200, 4)))
  for tree, row in enumerate(truth.edges):
    for edge in range(len(row)):
      u_cond = rng.uniform(size=(200, tree))
      tau = truth.edge_tau(tree, edge, x[:, 1:3].mean(1).numpy(), u_cond)
      assert np.ptp(tau) == pytest.approx(0.0, abs=1e-15)
  u = torch.from_numpy(rng.uniform(0.02, 0.98, size=(1, d))).expand(200, d)
  logc = truth.copula_logpdf(u.contiguous(), x)
  torch.testing.assert_close(logc, logc[:1].expand(200), rtol=1e-12, atol=0)


@pytest.mark.parametrize("d", [5, 10])
def test_the_constant_truth_integrates_to_one(d: int) -> None:
  """A constant truth whose density lost mass would bias every copula KL
  of S4-d by its log mass and so every S1 - S4-d difference.

  The mass is estimated by importance sampling: half the points from the
  copula, half uniform, so the ratio ``c / ((c + 1) / 2)`` is bounded by 2.
  """
  cells, _ = _studies()
  cell = next(c for c in cells if c.d == d and c.rep == 0)
  s4d = load_study(CONFIGS / "study_s4d.toml")
  seed = cell_seeds(cell, s4d, BASE_SEED)["truth"]
  truth = DGPS.draw_dgp("vine", d, seed=seed, constant_dependence=True)
  m = 20_000
  gen = torch.Generator().manual_seed(seed)
  x = truth.sample_x(m, gen)
  u = truth.margin_cdf(truth.sample(x, gen), x)
  from_c = 2.0 / (1.0 + np.exp(-truth.copula_logpdf(u, x).numpy()))
  x = truth.sample_x(m, gen)
  uniform = torch.rand((m, d), generator=gen, dtype=torch.float64)
  from_u = 2.0 / (1.0 + np.exp(-truth.copula_logpdf(uniform, x).numpy()))
  mass = (from_c.mean() + from_u.mean()) / 2.0
  se = np.sqrt((from_c.var() + from_u.var()) / m) / 2.0
  assert abs(mass - 1.0) < 4.0 * se, f"mass {mass:.5f} +- {se:.5f}"


def test_a_dgp_without_seeds_from_keeps_its_key() -> None:
  """S1's cells are keyed by their DGP's hash; a new field hashed for every
  DGP would rename all of S1's finished cells, and a resume would compute
  them again."""
  assert DgpSpec("vine", "vine").key == "vine-b30df83c"
  spec = DgpSpec(
    "cvine",
    "vine",
    params={"constant_dependence": True},
    seeds_from=DgpSpec("vine", "vine"),
  )
  assert spec.seed_key == "vine-b30df83c"
  assert spec.key != DgpSpec("cvine", "vine", spec.params).key


def test_seeds_from_is_one_level_and_refuses_unknown_keys(
  tmp_path: Path,
) -> None:
  """A chain of seeds_from would hide which DGP a cell draws with, and an
  unknown key in the table would be silently dropped."""
  inner = DgpSpec("a", "vine", seeds_from=DgpSpec("b", "vine"))
  with pytest.raises(ValueError, match="takes them"):
    DgpSpec("c", "vine", seeds_from=inner)
  path = tmp_path / "study.toml"
  path.write_text(
    '[study]\nname = "x"\nsettings = ["iid"]\nd = [3]\nn = [100]\nreps = 1\n'
    'backends = ["tabpfn-quantiles"]\n'
    '[[study.dgps]]\nlabel = "c"\nkind = "vine"\n'
    'seeds_from = { label = "vine", kind = "vine", extra = 1 }\n'
  )
  with pytest.raises(ValueError, match="unknown"):
    load_study(path)


def _const(value: float, k: int = 1, m: int = 8) -> np.ndarray:
  return np.full((k, m), -value)


def _arms(
  chain: float, onedir: float, vine: float
) -> dict[tuple[str, str], Ratios]:
  return {
    ("chain", TABPFN): (_const(chain), _const(chain / 2)),
    ("vine-folds10", TABPFN): (_const(vine, k=5), _const(vine / 2, k=5)),
    (ONEDIR, TABPFN): (_const(onedir), _const(onedir / 2)),
    ("independence", "none"): (_const(0.6), _const(0.3)),
  }


def _write_runs(tmp_path: Path, s1_reps: range = range(3)) -> tuple[Path, Path]:
  """S1's vine cells and S4-d's at d = 5, n = 1000, replicates 0-2."""
  s1, s4d = tmp_path / "s1", tmp_path / "s4d"
  for rep in range(3):
    if rep in s1_reps:
      s1_arms = _arms(0.3 + 0.01 * rep, 0.25, 0.2)
      write_cell(s1, s1_arms, dgp="vine", d=5, n=1000, rep=rep)
    write_cell(s4d, _arms(0.15, 0.12, 0.1), dgp="cvine", d=5, n=1000, rep=rep)
  return s1, s4d


def test_s4d_pairs_each_replicate_with_s1s_vine_cell(tmp_path: Path) -> None:
  """Each comparison must be paired within a replicate in each study and
  across the two; an unpaired difference would carry the between-truth
  spread, and a sign flipped between studies would read a loss as a
  gain."""
  s1, s4d = _write_runs(tmp_path)
  collected = collect(
    [s1, s4d],
    labels=["s1", "s4d"],
    arms=[ONEDIR],
    adopt=[Adopted("vine-folds10")],
  )
  tables = simulation.s4d_tables(collected)
  table = tables["table_s4d"]
  kl = table[table["metric"] == "kl"].set_index(["comparison", "quantity"])
  row = kl.loc[("independence - chain", "s1")]
  assert row["units"] == 3
  assert row["mean"] == pytest.approx(0.6 - 0.31)
  assert kl.loc[("independence - chain", "s4d"), "mean"] == pytest.approx(0.45)
  assert kl.loc[("independence - chain", "s1 - s4d"), "mean"] == pytest.approx(
    0.29 - 0.45
  )
  assert kl.loc[(f"vine - {ONEDIR}", "s4d"), "mean"] == pytest.approx(-0.02)
  assert kl.loc[(f"{ONEDIR} - chain", "s1"), "mean"] == pytest.approx(-0.06)
  arms = tables["table_s4d_arms"]
  assert set(arms["arm"]) == {"chain", "vine", ONEDIR, "independence"}
  assert tables["s4d_reps"]["s1_lacking"].tolist() == [""]


def test_s4d_clear_is_the_t_interval_on_its_replicates(tmp_path: Path) -> None:
  """S4-d's ``units`` may be few: at three the t quantile is 4.30, so a mean
  at 2.6 standard errors is beyond two of them and not clear. A ``clear``
  on another number of units than the row's would pass it."""
  s1, s4d = tmp_path / "s1", tmp_path / "s4d"
  for rep in range(3):
    # Less the chain, the one-direction vine is at -0.005, -0.015 and -0.025.
    arms = _arms(0.3 + 0.01 * rep, 0.295, 0.2)
    write_cell(s1, arms, dgp="vine", d=5, n=1000, rep=rep)
    write_cell(s4d, _arms(0.15, 0.12, 0.1), dgp="cvine", d=5, n=1000, rep=rep)
  collected = collect(
    [s1, s4d],
    labels=["s1", "s4d"],
    arms=[ONEDIR],
    adopt=[Adopted("vine-folds10")],
  )
  table = simulation.s4d_tables(collected)["table_s4d"]
  kl = table[(table["metric"] == "kl") & (table["quantity"] == "s1")]
  kl = kl.set_index("comparison")
  near = kl.loc[f"{ONEDIR} - chain"]
  assert abs(near["mean"]) / near["se"] == pytest.approx(1.5 * 3**0.5)
  assert bool(near["beyond_2se"])
  assert not bool(near["clear"])
  assert bool(kl.loc["independence - chain", "clear"])


def test_s4d_repeats_its_comparisons_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """The plan's check on the clip covers S4-d, the control of S1's gain
  over the constant copulas: each comparison, in each study and across
  the two, must be computed again without each cell's clipped test points,
  the same for every arm of the cell, while table_s4d keeps every point."""
  s1, s4d = tmp_path / "s1", tmp_path / "s4d"
  u = np.full((8, 5), 0.5)
  u[2, 1] = 1.0 - 1e-9
  points = {f"u_{j}": u[:, j] for j in range(5)}
  for rep in range(3):
    for root, dgp, chain in ((s1, "vine", 0.3), (s4d, "cvine", 0.15)):
      arms = _arms(chain, 0.12, 0.1)
      spiked = _const(chain)
      spiked[0, 2] = -5.0
      arms[("chain", TABPFN)] = (spiked, _const(chain / 2))
      write_cell(root, arms, dgp=dgp, d=5, n=1000, rep=rep, points=points)
  collected = collect(
    [s1, s4d],
    labels=["s1", "s4d"],
    arms=[ONEDIR],
    adopt=[Adopted("vine-folds10")],
  )
  tables = simulation.s4d_tables(collected)
  key = ["comparison", "quantity"]
  main = tables["table_s4d"]
  main = main[main["metric"] == "kl"].set_index(key)
  trimmed = tables["table_s4d_unclipped"].set_index(key)
  assert set(trimmed["table"]) == {"table_s4d"}
  row = ("independence - chain", "s1 - s4d")
  assert trimmed.loc[row, "mean"] == pytest.approx((0.6 - 0.3) - (0.6 - 0.15))
  full = (0.6 - (0.3 + (5.0 - 0.3) / 8)) - (0.6 - (0.15 + (5.0 - 0.15) / 8))
  assert main.loc[row, "mean"] == pytest.approx(full)
  share = tables["s4d_clip_share"].set_index("study")
  assert share.loc["s4d", "clipped_fitted"] == 3
  assert share.loc["s1", "clipped_fitted"] == 3


def test_s4d_refuses_or_names_the_replicates_s1_lacks(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """While S1 lacks a replicate S4-d ran, a table would rest on fewer
  replicates than S4-d holds with nothing to say so; the summary must
  refuse, and on request pair those both hold and name the rest."""
  s1, s4d = _write_runs(tmp_path, s1_reps=range(2))
  argv = ["s4d", "--in", f"s1={s1}", "--in", f"s4d={s4d}"]
  argv += ["--adopt", "vine-folds10", "--arm", ONEDIR, "--out"]
  with pytest.raises(SystemExit):
    cli.main([*argv, str(tmp_path / "refused")])
  assert "S1 lacks 1" in capsys.readouterr().err
  out = tmp_path / "partial"
  assert cli.main([*argv, str(out), "--allow-partial-s1"]) == 0
  reps = pd.read_csv(out / "s4d_reps.csv", keep_default_na=False, dtype=str)
  assert reps["s1_lacking"].tolist() == ["2"]
  table = pd.read_csv(out / "table_s4d.csv")
  assert set(table["units"]) == {2}


def test_s4d_refuses_a_cell_drawn_with_other_seeds(tmp_path: Path) -> None:
  """An S4-d cell run under another base seed or seed name would face
  another truth than its S1 cell; read as paired, its difference would
  be meaningless, so the summary must refuse it."""
  s1, s4d = _write_runs(tmp_path)
  for root, seed in ((s1, 1), (s4d, 2)):
    for folder in (root / "cells").iterdir():
      cells = pd.read_parquet(folder / "cells.parquet")
      cells = cells.assign(truth_seed=seed, train_seed=3, test_seed=4)
      cells.to_parquet(folder / "cells.parquet", index=False)
  collected = collect([s1, s4d], labels=["s1", "s4d"])
  with pytest.raises(ValueError, match="seeds"):
    simulation.s4d_tables(collected)


def test_a_cell_with_seeds_from_runs_on_its_twins_draws(
  register_linear_gaussian_backend: None,
) -> None:
  """The runner must read seeds_from wherever it derives a seed; one site
  left on the cell's own key would give the S4-d cell another test design
  or sample than its S1 twin while the configs still looked paired."""
  vine = DgpSpec("vine", "vine")
  cvine = DgpSpec(
    "cvine", "vine", params={"constant_dependence": True}, seeds_from=vine
  )
  base = StudyConfig(
    name="unit",
    settings=("iid",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("linear-gaussian",),
    copula_backends=("linear-gaussian",),
    dgps=(vine,),
    k_max=1,
    test_points=16,
    device="cpu",
  )
  ours_config = replace(base, name="s4d", seed_name="unit", dgps=(cvine,))
  fitted = [
    runner.fit_cell(config.cells()[0], config, base_seed=5, device="cpu")
    for config in (ours_config, base)
  ]
  ours, theirs = fitted
  assert ours.seeds | {"torch": 0} == theirs.seeds | {"torch": 0}
  torch.testing.assert_close(ours.test.x, theirs.test.x, rtol=0.0, atol=0.0)
  assert not torch.equal(ours.test.y, theirs.test.y)
  assert isinstance(ours.truth, VineDGP)
  assert isinstance(theirs.truth, VineDGP)
  assert ours.truth.margins == theirs.truth.margins
  assert all(e.shape == "constant" for row in ours.truth.edges for e in row)
