"""The results step: the paper's tables and the stop rules, from finished cells.

Hermetic: every cell is synthetic, written by
:mod:`tests.experiments._study_cells` in the layout ``npcc-study`` leaves.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from npcc.experiments._study import read_table
from npcc.experiments.application.scores import score_draws
from npcc.experiments.study.config import load_study
from npcc.experiments.summary import application, cli, sanity, simulation
from npcc.experiments.summary.collect import (
  Adopted,
  Collected,
  cell_commits,
  collect,
  newey_west_se,
  pointwise_pairs,
)
from tests.experiments._study_cells import Ratios, write_cell

if TYPE_CHECKING:
  from collections.abc import Sequence

M = 8
TABPFN = "tabpfn-quantiles"
_RECAL = "recal"


def _const(value: float, k: int = 1, m: int = M) -> np.ndarray:
  """Log ratios whose divergence is ``value`` with no test-point spread."""
  return np.full((k, m), -value)


def _arms(
  chain: float,
  vine: float,
  indep: float,
  *,
  copula: tuple[float, float, float] = (0.1, 0.1, 0.3),
  backend: str = TABPFN,
) -> dict[tuple[str, str], Ratios]:
  """Constant arms: joint divergences, then copula divergences."""
  return {
    ("chain", backend): (_const(chain), _const(copula[0])),
    ("vine", backend): (_const(vine), _const(copula[1])),
    ("independence", "none"): (_const(indep), _const(copula[2])),
  }


def _noisy(
  rng: np.random.Generator, value: float, m: int = 64, sd: float = 0.01
) -> np.ndarray:
  """Log ratios with divergence near ``value`` and a test-point spread."""
  return -(value + sd * rng.standard_normal((1, m)))


def _files(root: Path) -> set[tuple[str, int]]:
  return {(str(p), p.stat().st_mtime_ns) for p in root.rglob("*")}


def test_only_finished_cells_are_read_and_inputs_are_untouched(
  tmp_path: Path,
) -> None:
  """A cell without its DONE marker is still running: reading it would mix
  a half-written cell into the tables. Nothing may be written under an
  input directory, which a running job is still filling."""
  a = tmp_path / "a"
  key = write_cell(a, _arms(0.2, 0.1, 0.5))
  write_cell(a, _arms(0.2, 0.1, 0.5), done=False, n=1000)
  before = _files(a)
  collected = collect([a])
  simulation.s1_tables(collected)
  sanity.check_cells(collected)
  assert list(collected.sources["cell"]) == [key]
  assert collected.superseded.empty
  assert _files(a) == before


def test_a_cell_in_two_directories_is_refused_unless_one_supersedes(
  tmp_path: Path,
) -> None:
  """A rerun under a cell's own key -- new code, a new arm -- and the old
  copy are both finished cells; read in input order, the old copy would win
  wherever its directory came first, or both would count as two units. The
  caller alone knows which copy is current, so an undeclared pair must
  stop the run, and a declared one must read the rerun whatever the input
  order, while the old directory's other cells are still read."""
  old, new = tmp_path / "old", tmp_path / "new"
  key = write_cell(old, _arms(9.0, 9.0, 9.0))
  other = write_cell(old, _arms(0.3, 0.2, 0.6), rep=1)
  write_cell(new, _arms(0.2, 0.1, 0.5))
  with pytest.raises(ValueError, match="--supersede OLD=NEW"):
    collect([old, new])
  for dirs in ([old, new], [new, old]):
    collected = collect(dirs, supersede=[(old, new)])
    assert sorted(collected.sources["cell"]) == sorted([key, other])
    assert collected.cell_dir(key) == new / "cells" / key
    assert collected.cell_dir(other) == old / "cells" / other
    assert collected.superseded.to_dict(orient="records") == [
      {"cell": key, "part": "", "old": str(old), "new": str(new)}
    ]
    scores = collected.tables["scores"]
    assert scores.loc[scores["cell"] == key, "value"].max() < 1.0
  with pytest.raises(ValueError, match="two directories of one part"):
    collect([old, new], labels=["s1", "k"], supersede=[(old, new)])
  with pytest.raises(ValueError, match="two input directories"):
    collect([old], supersede=[(old, new)])
  argv = ["s1", "--in", str(old), "--in", str(new), "--include-incomplete-d"]
  argv.append("--out")
  with pytest.raises(SystemExit):
    cli.main([*argv, str(tmp_path / "refused")])
  out = tmp_path / "summary"
  assert cli.main([*argv, str(out), "--supersede", f"{old}={new}"]) == 0
  manifest = json.loads((out / "manifest.json").read_text())
  assert [row["cell"] for row in manifest["superseded"]] == [key]


def test_full_scores_take_the_whole_mixture_and_test_design(
  tmp_path: Path,
) -> None:
  """The tables report each mixture at its full size on the full test
  design; a smaller k or a test prefix would report another estimator."""
  rng = np.random.default_rng(0)
  joint = -(0.2 + 0.1 * rng.random((3, M)))
  arms = {
    ("vine", TABPFN): (joint, joint),
    ("independence", "none"): (
      _const(0.5),
      _const(0.3),
    ),
  }
  write_cell(tmp_path, arms)
  full = simulation.full_scores(collect([tmp_path]).tables["scores"])
  vine = full[(full["arm"] == "vine") & (full["metric"] == "kl")]
  top = joint.max(axis=0)
  expected = -(top + np.log(np.exp(joint - top).mean(axis=0))).mean()
  assert vine["k"].tolist() == [3]
  assert vine["n_test"].tolist() == [M]
  assert vine["value"].iloc[0] == pytest.approx(expected)


def test_chain_less_vine_is_paired_within_a_replicate(tmp_path: Path) -> None:
  """Replicates differ in difficulty far more than chain and vine differ
  within one; an unpaired error would bury a constant difference."""
  for rep in range(4):
    write_cell(tmp_path, _arms(1.1 + rep, 1.0 + rep, 3.0 + rep), rep=rep)
  table = simulation.s1_tables(collect([tmp_path]))["table_s1b_stored_vine"]
  row = table[table["metric"] == "kl"].iloc[0]
  assert row["units"] == 4
  assert row["mean"] == pytest.approx(0.1)
  assert row["se"] == pytest.approx(0.0, abs=1e-12)


def test_the_backend_table_pools_each_replicate_first(tmp_path: Path) -> None:
  """Table S1-c pools over DGPs and n with the replicate as the unit; pooling
  cells as if each were a unit would overstate the units, and leaving out the
  "all DGPs" row would drop the one pooled row the plan marks. Its reference
  is TabPFN's one-direction vine (here 0.03 above TabPFN's averaged vine)."""
  for rep in range(3):
    for dgp in ("mixture", "vine"):
      for n in (500, 1000):
        base = 0.1 * rep + (0.05 if dgp == "vine" else 0.0)
        for backend, shift in ((TABPFN, 0.0), ("nori", 0.2)):
          value = base + shift
          arms = _arms(value + 0.01, value, 1.0, backend=backend)
          arms[("vine-onedir", backend)] = (_const(value + 0.03), _const(0.1))
          write_cell(tmp_path, arms, rep=rep, dgp=dgp, n=n, backend=backend)
  read = collect([tmp_path], arms=["vine-onedir"])
  table = simulation.s1_tables(read)["table_s1c"]
  pooled = table[
    (table["dgp"] == "all")
    & (table["backend"] == "nori")
    & (table["arm"] == "vine")
    & (table["metric"] == "kl")
  ].iloc[0]
  assert pooled["units"] == 3
  assert pooled["cells"] == 12
  assert pooled["mean"] == pytest.approx(0.2 - 0.03)


def test_table_s1c_reads_each_chain_against_tabpfns_chain(
  tmp_path: Path,
) -> None:
  """The chain rule had no same-decomposition reference: Table S1-c read
  every arm against TabPFN's one-direction vine, so a learner's chain was
  never set against TabPFN's chain, as the learner table needs. Its rows
  against the chain carry ``reference = "chain"``, pooled as the vine's
  are, and the rows against the one-direction vine are unchanged."""
  for rep in range(3):
    for dgp in ("mixture", "vine"):
      for n in (500, 1000):
        base = 0.1 * rep + (0.05 if dgp == "vine" else 0.0)
        for backend, shift in ((TABPFN, 0.0), ("nori", 0.2)):
          value = base + shift
          chain = value + 0.01 + (0.04 if backend == "nori" else 0.0)
          arms = _arms(chain, value, 1.0, backend=backend)
          arms[("vine-onedir", backend)] = (_const(value + 0.03), _const(0.1))
          write_cell(tmp_path, arms, rep=rep, dgp=dgp, n=n, backend=backend)
  read = collect([tmp_path], arms=["vine-onedir"])
  table = simulation.s1_tables(read)["table_s1c"]
  pooled = table[(table["dgp"] == "all") & (table["metric"] == "kl")]
  chain = pooled[pooled["reference"] == "chain"].set_index("backend")
  assert set(chain["arm"]) == {"chain"}
  assert chain.loc["nori", "units"] == 3
  assert chain.loc["nori", "cells"] == 12
  assert chain.loc["nori", "mean"] == pytest.approx(0.2 + 0.04)
  assert chain.loc[TABPFN, "mean"] == pytest.approx(0.0)
  onedir = pooled[pooled["reference"] == "onedir"]
  vine = onedir[(onedir["backend"] == "nori") & (onedir["arm"] == "vine")]
  assert vine["mean"].iloc[0] == pytest.approx(0.2 - 0.03)
  assert {"chain", "vine", "independence"} <= set(onedir["arm"])
  copula = table[
    (table["reference"] == "chain") & (table["metric"] == "copula_kl")
  ]
  assert not copula.empty


def test_the_margin_divergence_is_independences_joint_less_copula(
  tmp_path: Path,
) -> None:
  """Every arm shares its margins, so the independence arm's joint less
  copula divergence is the margins' summed divergence; reading it off any
  other arm would mix in that arm's copula error. Each cell is one unit of
  its own group: crossing the axes of cells that differ in ``d`` and ``n``
  would invent empty groups and count every cell in each of them."""
  write_cell(tmp_path, _arms(0.4, 0.35, 0.7, copula=(0.05, 0.02, 0.2)))
  write_cell(tmp_path, _arms(0.4, 0.35, 0.9, copula=(0.05, 0.02, 0.2)), d=5)
  write_cell(tmp_path, _arms(0.4, 0.35, 0.8, copula=(0.05, 0.02, 0.2)), n=1000)
  table = simulation.s1_tables(collect([tmp_path]))["s1_margin_kl"]
  cells = table[table["dgp"] == "vine"].set_index(["d", "n"])
  assert len(cells) == 3
  assert cells["units"].eq(1).all()
  assert cells.loc[(3, 500), "mean"] == pytest.approx(0.5)
  assert cells.loc[(5, 500), "mean"] == pytest.approx(0.7)


def test_copula_divergence_is_shared_over_the_edges_and_the_factors(
  tmp_path: Path,
) -> None:
  """A vine on ``d`` variables has ``d (d - 1) / 2`` pair copulas and a chain
  ``d - 1`` factors; dividing either by the other's count, or by ``d``,
  would make the per-term divergences of the two decompositions
  incomparable."""
  write_cell(tmp_path, _arms(0.4, 0.35, 0.7, copula=(0.2, 0.3, 0.6)), d=4)
  table = simulation.s1_tables(collect([tmp_path]))["s1_copula_per_term"]
  rows = table.set_index("arm")
  assert rows.loc["vine", "per_term"] == pytest.approx(0.3 / 6)
  assert rows.loc["chain", "per_term"] == pytest.approx(0.2 / 3)
  assert np.isnan(rows.loc["independence", "per_term"])
  assert rows.loc["independence", "per_edge"] == pytest.approx(0.6 / 6)
  assert rows.loc["independence", "per_factor"] == pytest.approx(0.6 / 3)


def test_the_high_dimensional_view_pairs_each_arm_with_independence(
  tmp_path: Path,
) -> None:
  """Whether the vine still beats independence at ``d >= 10`` is read per
  DGP, ``n`` and backend: a low-dimensional cell in the view, or a gain
  taken against another cell's independence arm, would answer it wrongly."""
  write_cell(tmp_path, _arms(0.4, 0.35, 0.7, copula=(0.2, 0.9, 0.6)), d=10)
  write_cell(
    tmp_path, _arms(0.4, 0.35, 0.7, copula=(0.2, 0.3, 0.6)), d=10, n=1000
  )
  write_cell(tmp_path, _arms(0.4, 0.35, 0.7))
  view = simulation.s1_tables(collect([tmp_path]))["s1_high_d"]
  assert set(view["d"]) == {10}
  copula = view[(view["metric"] == "copula_kl") & (view["arm"] == "vine")]
  gains = copula.set_index("n")["gain"]
  assert gains[500] == pytest.approx(-0.3)
  assert gains[1000] == pytest.approx(0.3)
  assert copula["independence"].eq(0.6).all()


def test_pointwise_pairs_agree_with_the_scores(tmp_path: Path) -> None:
  """A one-replicate check pairs two arms point by point; a pairing built
  from another member, or the wrong sign, would not reproduce the
  difference of their scores."""
  rng = np.random.default_rng(1)
  arms = {
    ("chain", TABPFN): (_noisy(rng, 0.3), _noisy(rng, 0.1)),
    ("vine", TABPFN): (_noisy(rng, 0.2), _noisy(rng, 0.05)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.4)),
  }
  write_cell(tmp_path, arms)
  collected = collect([tmp_path])
  pairs = pointwise_pairs(collected).set_index(["arm_a", "arm_b", "metric"])
  full = simulation.full_scores(collected.tables["scores"]).set_index(
    ["arm", "metric"]
  )["value"]
  got = pairs.loc[(f"chain:{TABPFN}", f"vine:{TABPFN}", "kl"), "diff_mean"]
  assert got == pytest.approx(full[("chain", "kl")] - full[("vine", "kl")])
  assert pairs["diff_se"].gt(0).all()


def _rules(collected_dir: Path) -> list[int]:
  checks = sanity.check_cells(collect([collected_dir]))
  return sorted(checks["check_flags"]["rule"].unique().tolist())


def test_a_clean_cell_fires_no_rule(tmp_path: Path) -> None:
  """A rule that fires on a sound cell would pause a study for nothing."""
  rng = np.random.default_rng(2)
  arms = {
    ("chain", TABPFN): (_noisy(rng, 0.3), _noisy(rng, 0.1)),
    ("vine", TABPFN): (_noisy(rng, 0.2), _noisy(rng, 0.05)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.4)),
  }
  write_cell(tmp_path, arms)
  assert _rules(tmp_path) == []


def test_a_negative_or_non_finite_divergence_fires(tmp_path: Path) -> None:
  """A divergence from the truth below zero beyond its error, or not
  finite, points to a density that does not integrate to one or to a truth
  defect, and must stop the part of the study it came from (rules 1, 2)."""
  rng = np.random.default_rng(3)
  bad = _noisy(rng, -0.2)
  infinite = _noisy(rng, 0.2)
  infinite[0, 0] = -np.inf
  arms = {
    ("chain", TABPFN): (bad, _noisy(rng, 0.1)),
    ("vine", TABPFN): (infinite, _noisy(rng, 0.05)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.4)),
  }
  write_cell(tmp_path, arms)
  assert _rules(tmp_path) == [1, 2]


def test_independence_beating_both_decompositions_fires(tmp_path: Path) -> None:
  """Every S1 DGP depends strongly somewhere, so independence winning on the
  copula against both decompositions is a defect (rule 3); one of them
  losing is a result and must not fire."""
  rng = np.random.default_rng(4)
  arms = {
    ("chain", TABPFN): (_noisy(rng, 0.9), _noisy(rng, 0.5)),
    ("vine", TABPFN): (_noisy(rng, 0.9), _noisy(rng, 0.5)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.2)),
  }
  write_cell(tmp_path, arms)
  assert _rules(tmp_path) == [3]
  arms[("vine", TABPFN)] = (_noisy(rng, 0.3), _noisy(rng, 0.1))
  write_cell(tmp_path, arms)
  assert _rules(tmp_path) == []


def test_a_backend_that_gains_nothing_beside_one_that_does_is_flagged(
  tmp_path: Path,
) -> None:
  """A backend whose copulas gain nothing over independence where another's
  gain clearly points to its margins or its adapter (rule 4)."""
  rng = np.random.default_rng(5)
  # Nori's copulas score exactly as independence does.
  indep = (_noisy(rng, 0.6), _noisy(rng, 0.4))
  flat = {
    ("chain", "nori"): indep,
    ("vine", "nori"): indep,
    ("independence", "none"): indep,
  }
  write_cell(tmp_path, flat, backend="nori")
  clear = {
    ("chain", TABPFN): (_noisy(rng, 0.3), _noisy(rng, 0.1)),
    ("vine", TABPFN): (_noisy(rng, 0.2), _noisy(rng, 0.05)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.4)),
  }
  write_cell(tmp_path, clear)
  checks = sanity.check_cells(collect([tmp_path]))["check_flags"]
  assert checks["rule"].tolist() == [4]
  assert "backend=nori" in checks["where"].iloc[0]


def test_a_cell_over_twice_its_projection_fires(tmp_path: Path) -> None:
  """A cell twice as slow as projected means the projection, and the study's
  end date, are wrong (rule 5); the most specific projection must apply."""
  write_cell(tmp_path, _arms(0.3, 0.2, 0.6), seconds=500.0)
  projections = pd.DataFrame(
    {"backend": [TABPFN, None], "d": [3, None], "seconds": [200.0, 1000.0]}
  )
  checks = sanity.check_cells(collect([tmp_path]), projections)
  assert checks["check_flags"]["rule"].tolist() == [5]
  costs = checks["check_costs"].iloc[0]
  assert costs["ratio"] == pytest.approx(2.5)
  assert costs["gpu_peak_mb"] == pytest.approx(200.0)
  assert costs["projection"].startswith("projections file")


def test_a_cell_is_projected_from_its_own_device(tmp_path: Path) -> None:
  """On a small GPU test evaluation dominates and time barely moves with
  ``n``; a projection scaled by ``n`` from another device fires rule 5 on a
  cell that ran as fast as its neighbors. A device with too few cells falls
  back to the projections file, and says so."""
  for n, seconds in ((500, 530.0), (1000, 566.0), (2000, 600.0)):
    write_cell(
      tmp_path, _arms(0.3, 0.2, 0.6), seconds=seconds, device="small", n=n
    )
  write_cell(
    tmp_path, _arms(0.3, 0.2, 0.6), seconds=900.0, device="big", n=1500
  )
  projections = pd.DataFrame(
    {"n": [500, 1000, 1500, 2000], "seconds": [261.0, 522.0, 300.0, 1044.0]}
  )
  checks = sanity.check_cells(collect([tmp_path]), projections)
  costs = checks["check_costs"].set_index("n")
  assert costs.loc[500, "projected"] == pytest.approx(566.0 - 34.0 * 0.5)
  assert costs.loc[500, "projection"] == "2 cells on small"
  assert costs.loc[1500, "projection"].startswith("projections file")
  flags = checks["check_flags"]
  assert flags["rule"].tolist() == [5]
  assert "n1500" in flags["where"].iloc[0]


def test_an_excluded_wall_time_is_no_reference_and_no_flag(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A cell that shared its machine with other work keeps its scores but
  not its time: as a reference it would move its neighbors' projections,
  and checked it would fire rule 5 for a reason outside the study."""
  slow = write_cell(
    tmp_path, _arms(0.3, 0.2, 0.6), seconds=5000.0, device="small", n=2000
  )
  for n in (500, 1000, 1500):
    write_cell(
      tmp_path, _arms(0.3, 0.2, 0.6), seconds=500.0, device="small", n=n
    )
  monkeypatch.setattr(
    sanity, "TIMING_EXCLUSIONS", ((slow, "small", "shared machine"),)
  )
  checks = sanity.check_cells(collect([tmp_path]))
  costs = checks["check_costs"].set_index("n")
  assert costs.loc[2000, "timing_excluded"] == "shared machine"
  assert np.isnan(costs.loc[2000, "projected"])
  assert costs.loc[500, "projected"] == pytest.approx(500.0)
  assert costs.loc[500, "projection"] == "2 cells on small"
  assert checks["check_flags"].empty


def test_the_forecasting_tables_pair_against_timesfm_at_730(
  tmp_path: Path,
) -> None:
  """S3's reference is TimesFM's one-direction vine at L = 730; pairing
  against another window would mix the effect of L into every backend
  comparison, and against the averaged vine would read every arm against
  a density whose mass is not one, which the plan keeps for S2 and S4."""
  for rep in range(4):
    level = 0.3 + 0.1 * rep
    # TS-ICL is behind by 0.002 on average, well inside one error.
    swing = 0.02 if rep % 2 else -0.02
    for backend, shift, seconds in (
      ("timesfm", 0.0, 400.0),
      ("tsicl", 0.002 + swing, 100.0),
    ):
      for length in (365, 730):
        value = level + shift + (0.05 if length == 365 else 0.0)
        arms = _arms(value + 0.01, value, value + 0.3, backend=backend)
        arms[("vine-onedir", backend)] = (_const(value + 0.02), _const(0.1))
        write_cell(
          tmp_path,
          arms,
          setting="forecasting",
          dgp="seasonal",
          n=1460,
          backend=backend,
          pit_folds=5,
          context_length=length,
          native_levels="native",
          rep=rep,
          seconds=seconds,
        )
  tables = simulation.s3_tables(collect([tmp_path], arms=["vine-onedir"]))
  ref = tables["table_s3a"].set_index(
    ["backend", "context_length", "arm", "metric"]
  )
  assert ref.loc[("timesfm", 730, "vine-onedir", "kl"), "ref_mean"] == 0.0
  assert ref.loc[("timesfm", 730, "vine", "kl"), "ref_mean"] == pytest.approx(
    -0.02
  )
  assert ref.loc[
    ("timesfm", 365, "vine-onedir", "kl"), "ref_mean"
  ] == pytest.approx(0.05)


def _a1_rule(
  kl: dict[str, float],
  seconds: dict[str, float],
  *,
  swing: float = 0.02,
  missing: int = 0,
  rtx3080: dict[str, float] | None = None,
  grid: dict[str, float] | None = None,
) -> pd.DataFrame:
  """A1's backend rule on synthetic S3 scores and timings.

  Each backend's joint KL is ``kl[backend]`` plus a series effect shared by
  every backend and, for every backend but the first, a swing of
  ``+-swing`` by series, which sets the paired SE; ``missing`` units are
  left out from the end. A cell takes ``seconds[backend]`` per row on a
  card of no account; given ``rtx3080``, the odd series' cells run on the
  rule's card instead, ``rtx3080[backend]`` minutes each. Given ``grid``,
  each backend it names also has quantile-grid cells (S3b, fewer native
  levels) on the rule's card, ``grid[backend]`` minutes each and scored
  nowhere.
  """
  rows, timing, cells = [], [], []
  first = next(iter(kl))
  for backend, level in kl.items():
    for length in simulation.A1_RULE_LENGTHS:
      for rep in simulation.A1_RULE_REPS:
        sign = 1.0 if rep % 2 else -1.0
        value = level + 0.1 * rep + (0.0 if backend == first else sign * swing)
        cell = f"{backend}-{length}-{rep}"
        cells.append(
          {
            "cell": cell,
            "backend": backend,
            "d": 3,
            "n": 1460,
            "n_test": 365,
            "native_levels": "native",
          }
        )
        if grid and backend in grid:
          subset = f"{cell}-grid"
          cells.append(
            {
              "cell": subset,
              "backend": backend,
              "d": 3,
              "n": 1460,
              "n_test": 365,
              "native_levels": "0.1,0.5,0.9",
            }
          )
          timing.append(
            {
              "cell": subset,
              "backend": backend,
              "d": 3,
              "context_length": length,
              "native_levels": "0.1,0.5,0.9",
              "seconds": grid[backend] * 60.0,
              "gpu_peak_alloc_mb": 1.0,
              "rss_mb": 1.0,
              "device_name": simulation.A1_RULE_DEVICE,
            }
          )
        timing.append(
          {
            "cell": cell,
            "backend": backend,
            "d": 3,
            "context_length": length,
            "native_levels": "native",
            "seconds": (
              rtx3080[backend] * 60.0
              if rtx3080 and rep % 2
              else seconds[backend] * (1460 + 365)
            ),
            "gpu_peak_alloc_mb": 1.0,
            "rss_mb": 1.0,
            "device_name": (
              simulation.A1_RULE_DEVICE if rtx3080 and rep % 2 else "fake"
            ),
          }
        )
        for arm in ("chain", "vine"):
          rows.append(
            {
              "cell": cell,
              "dgp": "seasonal",
              "d": 3,
              "backend": backend,
              "context_length": length,
              "rep": rep,
              "decomposition": arm,
              "metric": "kl",
              "value": value,
            }
          )
  native = pd.DataFrame(rows)
  if missing:
    gone = native["cell"].drop_duplicates().iloc[-missing:]
    native = native[~native["cell"].isin(gone)]
  collected = Collected(
    tables={"timing": pd.DataFrame(timing), "cells": pd.DataFrame(cells)},
    sources=pd.DataFrame(columns=["cell", "part", "source"]),
  )
  return simulation.a1_backend_choice(collected, native).set_index("backend")


def test_a1_takes_the_fastest_backend_within_one_se_of_the_best() -> None:
  """A1's backend is the fastest per row among those within one paired SE
  of the best joint KL. A best but slowest backend is passed over for a
  faster one within one SE of it, and chosen when none is; ranking by KL
  alone, or timing alone, would pick wrongly in one case or the other."""
  seconds = {"timesfm": 5.0, "tsicl": 1.0, "timestral": 1.2}
  close = _a1_rule(
    {"timesfm": 0.50, "tsicl": 0.505, "timestral": 0.60}, seconds
  )
  assert close.loc["timesfm", "diff_mean"] == 0.0
  assert close.loc["tsicl", "diff_se"] == pytest.approx(0.02 / np.sqrt(10 - 1))
  assert bool(close.loc["tsicl", "within_one_se"])
  assert not bool(close.loc["timestral", "within_one_se"])
  assert bool(close.loc["tsicl", "chosen"])
  assert close["chosen"].sum() == 1
  far = _a1_rule({"timesfm": 0.50, "tsicl": 0.60, "timestral": 0.60}, seconds)
  assert bool(far.loc["timesfm", "chosen"])
  assert far["chosen"].sum() == 1


def test_a1_breaks_a_tie_on_time_per_row() -> None:
  """Two backends with the same joint KL on every series are both within
  one SE of the best; the faster must be chosen, whichever is listed as
  the best."""
  tie = _a1_rule(
    {"timestral": 0.5, "tsicl": 0.5, "timesfm": 0.9},
    {"timesfm": 5.0, "tsicl": 1.0, "timestral": 1.2},
    swing=0.0,
  )
  assert bool(tie.loc["tsicl", "chosen"])
  assert not bool(tie.loc["timestral", "chosen"])


def test_a1_orders_the_backends_by_their_minutes_per_cell_on_the_3080() -> None:
  """A1 runs on the RTX 3080, so the rule's speed is the whole-cell time
  there. Seconds per row pool every card a backend happened to run on: a
  backend whose other cells ran on a fast card looks fast per row while
  being slower on the 3080, and would be chosen wrongly. The same holds
  for its quantile-grid cells (S3b), which forecast fewer levels: only S3's
  own cells may time a backend."""
  table = _a1_rule(
    {"timesfm": 0.9, "tsicl": 0.5, "timestral": 0.5},
    {"timesfm": 5.0, "tsicl": 1.0, "timestral": 5.0},
    swing=0.0,
    rtx3080={"timesfm": 80.0, "tsicl": 60.0, "timestral": 30.0},
    grid={"tsicl": 1.0},
  )
  assert (
    table.loc["tsicl", "seconds_per_row"]
    < table.loc["timestral", "seconds_per_row"]
  )
  for length in simulation.A1_RULE_LENGTHS:
    assert table.loc["timestral", f"cells_{length}"] == 5
    assert table.loc["timestral", f"minutes_per_cell_{length}"] == (
      pytest.approx(30.0)
    )
  assert table.loc["tsicl", "minutes_per_cell"] == pytest.approx(60.0)
  assert bool(table.loc["timestral", "chosen"])
  assert table["chosen"].sum() == 1
  assert "per cell on the NVIDIA GeForce RTX 3080" in table["verdict"].iloc[0]


def test_a1_withholds_its_verdict_until_every_unit_is_in() -> None:
  """A verdict on part of the series could change once the rest arrive, so
  until all 60 backend x L x series units are in, the table is printed
  with no choice and says how many units it holds."""
  partial = _a1_rule(
    {"timesfm": 0.50, "tsicl": 0.60, "timestral": 0.60},
    {"timesfm": 5.0, "tsicl": 1.0, "timestral": 1.2},
    missing=1,
  )
  assert partial["chosen"].isna().all()
  assert partial["verdict"].iloc[0] == (
    "verdict withheld: 59 of 60 backend x L x rep units"
  )


def test_the_s3_split_separates_margins_from_the_copula(tmp_path: Path) -> None:
  """The copula's divergence at the fitted transforms, joint less margins,
  differs from its divergence at the true ones and may be negative; a
  table with only the latter would not report it. Independence's joint
  less copula divergence is the margins' divergence exactly, so the summed
  per-variable divergences must equal it."""
  rng = np.random.default_rng(11)
  m = 64
  fitted = rng.normal(-0.1, 0.05, (3, m))
  true = rng.normal(0.0, 0.05, (3, m))
  margins = (fitted - true).sum(axis=0)
  log_c = rng.normal(0.4, 0.1, m)
  offset = 0.5 * -margins
  arms = {
    ("chain", "timesfm"): (
      (margins - 0.1 * log_c)[None, :],
      (-0.1 * log_c)[None, :],
    ),
    ("vine", "timesfm"): (
      (margins + offset - 0.05 * log_c)[None, :],
      (-0.05 * log_c)[None, :],
    ),
    ("independence", "none"): ((margins - log_c)[None, :], -log_c[None, :]),
  }
  points = {
    **{f"margin_logpdf_{j}": fitted[j] for j in range(3)},
    **{f"true_margin_logpdf_{j}": true[j] for j in range(3)},
  }
  write_cell(
    tmp_path,
    arms,
    points=points,
    setting="forecasting",
    dgp="seasonal",
    n=1460,
    backend="timesfm",
    context_length=730,
    native_levels="native",
  )
  split = simulation.s3_tables(collect([tmp_path]))["table_s3_split"]
  rows = split.set_index("arm")
  margin_kl = float(-margins.mean())
  assert rows["margin_kl"].to_numpy() == pytest.approx(np.full(3, margin_kl))
  assert rows["margin_kl_vars"].to_numpy() == pytest.approx(
    rows["margin_kl"].to_numpy()
  )
  assert sum(rows.loc["vine", f"margin_kl_{j}"] for j in range(3)) == (
    pytest.approx(margin_kl)
  )
  vine = rows.loc["vine"]
  assert vine["copula_kl_fitted"] == pytest.approx(vine["joint_kl"] - margin_kl)
  assert vine["copula_kl_fitted"] < 0 < vine["copula_kl_true"]
  indep = rows.loc["independence"]
  assert indep["copula_kl_fitted"] == pytest.approx(indep["copula_kl_true"])


def _s3_cell(
  root: Path,
  arms: dict[tuple[str, str], Ratios],
  *,
  d: int,
  context_length: int,
  rep: int,
  backend: str = "timesfm",
) -> None:
  """One S3 cell, TimesFM's unless named, on every native level."""
  write_cell(
    root,
    arms,
    setting="forecasting",
    dgp="seasonal",
    d=d,
    n=1460,
    backend=backend,
    pit_folds=5,
    context_length=context_length,
    native_levels="native",
    rep=rep,
  )


def test_the_recal_rows_pair_each_series_and_pool_its_two_lengths(
  tmp_path: Path,
) -> None:
  """Table S3-a's recal rows must pair within a series and pool whole series.

  The gains over recal are differences within one series, backend and
  ``L``; unpaired, their errors would carry the spread between series,
  which here is fifty times the paired spread. Pooled, a series averages its
  two ``L`` and one with a single ``L`` stays out, as it would otherwise
  weigh that length twice. ``vine - recal`` reads the stored vine whatever
  vine the paper reads, so its rows must name it, and no other row a vine.
  """
  rng = np.random.default_rng(5)
  levels = rng.normal(0.8, 0.1, 5)
  shifts = rng.normal(0.0, 0.002, (5, 2, 3))
  values = {}
  for rep, level in enumerate(levels):
    for j, length in enumerate((365, 730)):
      if rep == 4 and length == 730:
        continue
      recal = level - 0.1 * j
      chain, vine, indep = (
        recal + np.array([-0.27, -0.30, 0.13]) + shifts[rep, j]
      )
      values[rep, length] = (recal, chain, vine, indep)
      arms = {
        ("chain", "timesfm"): (_const(chain), _const(0.1)),
        ("vine", "timesfm"): (_const(vine), _const(0.1)),
        (_RECAL, "timesfm"): (_const(recal), _const(0.3)),
        ("independence", "none"): (_const(indep), _const(0.3)),
      }
      _s3_cell(tmp_path, arms, d=3, context_length=length, rep=rep)
  tables = simulation.s3_tables(collect([tmp_path]))
  per_length = tables["table_s3a_recal"]
  pooled = tables["table_s3a_recal_pooled"]
  assert set(per_length["d"]) == set(pooled["d"]) == {3}
  assert per_length.groupby("quantity")["vine"].agg(set).to_dict() == {
    _RECAL: {""},
    "chain - recal": {""},
    "vine - recal": {"vine"},
    "recal - independence": {""},
  }
  kl = per_length[per_length["metric"] == "kl"].set_index(
    ["context_length", "quantity"]
  )
  table = np.array([values[key] for key in sorted(values)])
  reps = [rep for rep, _ in sorted(values)]
  for j, length in enumerate((365, 730)):
    rows = table[[length == key[1] for key in sorted(values)]]
    recal, chain, vine, indep = rows.T
    for quantity, diff in (
      (_RECAL, recal),
      ("chain - recal", chain - recal),
      ("vine - recal", vine - recal),
      ("recal - independence", recal - indep),
    ):
      entry = kl.loc[(length, quantity)]
      assert entry["units"] == len(diff) == (5 - j)
      assert entry["mean"] == pytest.approx(diff.mean())
      assert entry["se"] == pytest.approx(diff.std(ddof=1) / np.sqrt(len(diff)))
  assert kl.loc[(365, "vine - recal"), "se"] < 0.1 * kl.loc[(365, _RECAL), "se"]
  both = np.array(
    [table[[r == rep for r in reps]].mean(axis=0) for rep in range(4)]
  )
  recal, chain, vine, indep = both.T
  rows = pooled[pooled["metric"] == "kl"].set_index("quantity")
  for quantity, diff in (
    (_RECAL, recal),
    ("chain - recal", chain - recal),
    ("vine - recal", vine - recal),
    ("recal - independence", recal - indep),
  ):
    assert rows.loc[quantity, "units"] == 4
    assert rows.loc[quantity, "mean"] == pytest.approx(diff.mean())
    assert rows.loc[quantity, "se"] == pytest.approx(
      diff.std(ddof=1) / np.sqrt(4)
    )
  s3a = tables["table_s3a"].set_index(["d", "context_length", "arm", "metric"])
  assert s3a.loc[(3, 365, _RECAL, "kl"), "mean"] == pytest.approx(
    table[[k[1] == 365 for k in sorted(values)], 0].mean()
  )


def test_timesfm_less_each_backend_pairs_by_series(tmp_path: Path) -> None:
  """S3's backend comparison must difference within a series.

  TimesFM and TS-ICL share each series' level, which here varies twenty
  times more than their difference; unpaired, the error would carry that
  spread and hide a difference the series agree on. The table must give
  TimesFM less TS-ICL for each arm and each gain over recal, at each ``L``
  and pooled, a series averaging its two ``L``.
  """
  rng = np.random.default_rng(11)
  levels = rng.normal(0.8, 0.1, 5)
  values: dict[tuple[str, int, int], np.ndarray] = {}
  for rep, level in enumerate(levels):
    for length in (365, 730):
      for backend, shift in (("timesfm", -0.1), ("tsicl", 0.0)):
        recal = level + shift + rng.normal(0.0, 0.005)
        chain, vine, indep = recal + np.array([-0.27, -0.30, 0.13])
        vine += 0.02 * (backend == "tsicl") + rng.normal(0.0, 0.005)
        values[backend, length, rep] = np.array([recal, chain, vine, indep])
        arms = {
          ("chain", backend): (_const(chain), _const(0.1)),
          ("vine", backend): (_const(vine), _const(0.1)),
          (_RECAL, backend): (_const(recal), _const(0.3)),
          ("independence", "none"): (_const(indep), _const(0.3)),
        }
        _s3_cell(
          tmp_path, arms, d=3, context_length=length, rep=rep, backend=backend
        )
  tables = simulation.s3_tables(collect([tmp_path]))
  per_length = tables["table_s3a_backends"]
  assert set(per_length["backend"]) == {"tsicl"}
  assert set(per_length["reference"]) == {"timesfm"}
  rows = per_length[per_length["metric"] == "kl"].set_index(
    ["context_length", "quantity"]
  )

  def diff(
    length: int | None, column: int, base: int | None = None
  ) -> list[float]:
    out = []
    for rep in range(5):
      lengths = (365, 730) if length is None else (length,)
      gap = np.mean(
        [
          values["timesfm", ell, rep] - values["tsicl", ell, rep]
          for ell in lengths
        ],
        axis=0,
      )
      out.append(float(gap[column] - (gap[base] if base is not None else 0.0)))
    return out

  for length in (365, 730):
    for quantity, column, base in (
      (_RECAL, 0, None),
      ("vine", 2, None),
      ("vine - recal", 2, 0),
    ):
      expected = np.array(diff(length, column, base))
      entry = rows.loc[(length, quantity)]
      assert entry["units"] == 5
      assert entry["mean"] == pytest.approx(expected.mean())
      assert entry["se"] == pytest.approx(expected.std(ddof=1) / np.sqrt(5))
  assert rows.loc[(365, _RECAL), "se"] < 0.2 * np.std(levels, ddof=1) / np.sqrt(
    5
  )
  pooled = tables["table_s3a_backends_pooled"]
  pooled = pooled[pooled["metric"] == "kl"].set_index("quantity")
  expected = np.array(diff(None, 2, 0))
  assert pooled.loc["vine - recal", "units"] == 5
  assert pooled.loc["vine - recal", "mean"] == pytest.approx(expected.mean())
  assert pooled.loc["vine - recal", "se"] == pytest.approx(
    expected.std(ddof=1) / np.sqrt(5)
  )


def test_an_added_arm_stays_out_of_its_cells_wall_time(tmp_path: Path) -> None:
  """An arm added to a finished cell runs in another job, often on another
  card. Counted in the cell's wall time, it would inflate the run's cost,
  and its device would join the cell's, so the cell would drop out of a
  per-card speed comparison such as A1's rule."""
  key = write_cell(
    tmp_path,
    {("chain", TABPFN): (_const(0.2), _const(0.1))},
    seconds=40.0,
    device="card A",
  )
  folder = tmp_path / "cells" / key
  timing = pd.read_parquet(folder / "timing.parquet")
  added = timing.iloc[[0]].assign(
    step="copula_eval", decomposition=_RECAL, seconds=7.0, device_name="card B"
  )
  pd.concat([timing, added], ignore_index=True).to_parquet(
    folder / "timing.parquet", index=False
  )
  cell = timing.iloc[0][
    ["cell", "setting", "dgp", "d", "n", "backend"]
  ].to_dict()
  pd.DataFrame(
    [
      {**cell, "decomposition": "chain", "status": "done", "added": False},
      {**cell, "decomposition": _RECAL, "status": "done", "added": True},
    ]
  ).to_parquet(folder / "arms.parquet", index=False)
  costs = simulation.cell_costs(collect([tmp_path]))
  assert len(costs) == 1
  assert costs["seconds"].iloc[0] == pytest.approx(40.0)
  assert costs["added_seconds"].iloc[0] == pytest.approx(7.0)
  assert costs["device_name"].iloc[0] == "card A"


def test_the_newey_west_error_counts_a_series_autocorrelation() -> None:
  """A forecasting cell's test points are successive days, whose log ratios
  are autocorrelated; the plain error over them treats the days as
  independent and is too small. The Newey-West error must grow with a
  positive autocorrelation, stay near the plain error without one, and
  follow its Bartlett-weighted formula."""
  rng = np.random.default_rng(2)
  m = 4000
  noise = rng.standard_normal(m)
  ar = np.empty(m)
  ar[0] = noise[0]
  for t in range(1, m):
    ar[t] = 0.8 * ar[t - 1] + noise[t]
  plain = ar.std(ddof=0) / np.sqrt(m)
  assert newey_west_se(ar) > 2.0 * plain
  assert newey_west_se(noise) == pytest.approx(
    noise.std(ddof=0) / np.sqrt(m), rel=0.1
  )
  x = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
  c = x - x.mean()
  gamma = [float(c[k:] @ c[: len(c) - k]) / 5 for k in range(3)]
  variance = gamma[0] + 2 * (2 / 3) * gamma[1] + 2 * (1 / 3) * gamma[2]
  assert newey_west_se(x, lag=2) == pytest.approx(np.sqrt(variance / 5))


def test_a_forecasting_replicate_reads_its_newey_west_error(
  tmp_path: Path,
) -> None:
  """One forecasting replicate's error, as ``check_units`` gives it and rule
  2 reads it, must be the Newey-West error over its days; the scores'
  own error treats the days as independent. An i.i.d. cell keeps the
  scores' error."""
  days = np.arange(64)
  slow = (0.2 + 0.1 * np.sin(days / 6.0))[None, :]
  arms = {
    ("chain", "timesfm"): (-slow, -slow),
    ("independence", "none"): (-(slow + 0.3), -(slow + 0.2)),
  }
  _s3_cell(tmp_path, arms, d=3, context_length=365, rep=3)
  write_cell(tmp_path, {("chain", TABPFN): (-slow, -slow)})
  units = sanity.check_cells(collect([tmp_path]))["check_units"]
  forecast = units[
    (units["setting"] == "forecasting") & (units["arm"] == "chain")
  ]
  for metric in ("kl", "copula_kl"):
    se = forecast.loc[forecast["metric"] == metric, "se"].iloc[0]
    assert se == pytest.approx(newey_west_se(slow[0]))
    assert se > 1.5 * slow[0].std(ddof=1) / np.sqrt(64)
  iid = units[(units["setting"] == "iid") & (units["metric"] == "kl")]
  assert iid["se"].iloc[0] == pytest.approx(slow[0].std(ddof=1) / np.sqrt(64))


def test_recal_enters_each_d_whose_cells_all_hold_it(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """Recal must be reported at every ``d`` whole, or left out of it.

  Table S3-a shows recal at ``d = 3`` and ``d = 5``. At a ``d`` where only
  some cells hold it -- an add still running -- its entries would come
  from fewer series than the other arms', so that ``d`` must be left out
  of the recal tables, with a warning, while a ``d`` whose cells all hold
  it stays in; once the add finishes, the ``d`` must enter.
  """

  def arms(*, recal: bool) -> dict[tuple[str, str], Ratios]:
    out = {
      ("chain", "timesfm"): (_const(0.55), _const(0.1)),
      ("vine", "timesfm"): (_const(0.5), _const(0.1)),
      ("independence", "none"): (_const(1.0), _const(0.3)),
    }
    if recal:
      out[(_RECAL, "timesfm")] = (_const(0.8), _const(0.3))
    return out

  for rep in range(2):
    _s3_cell(tmp_path, arms(recal=True), d=3, context_length=365, rep=rep)
    _s3_cell(tmp_path, arms(recal=rep == 0), d=5, context_length=365, rep=rep)
  with caplog.at_level("WARNING"):
    tables = simulation.s3_tables(collect([tmp_path]))
  assert set(tables["table_s3a_recal"]["d"]) == {3}
  assert set(tables["table_s3a_recal_pooled"]["d"]) == {3}
  assert "d = 5" in caplog.text
  assert "1 of its 2 cells" in caplog.text

  _s3_cell(tmp_path, arms(recal=True), d=5, context_length=365, rep=1)
  tables = simulation.s3_tables(collect([tmp_path]))
  rows = tables["table_s3a_recal"].set_index(["d", "metric", "quantity"])
  assert set(rows.index.get_level_values("d")) == {3, 5}
  assert rows.loc[(5, "kl", "vine - recal"), "mean"] == pytest.approx(-0.3)
  assert rows.loc[(5, "kl", "vine - recal"), "units"] == 2
  assert set(tables["table_s3a_recal_pooled"]["d"]) == {3, 5}


def test_the_curve_over_k_keeps_every_mixture_size(tmp_path: Path) -> None:
  """Figure S4-b is the divergence against the mixture size; keeping the
  full mixture alone, as the other tables do, would leave one point."""
  joint = -(0.2 + 0.05 * np.arange(4)[:, None] + np.zeros((4, M)))
  write_cell(
    tmp_path,
    {
      ("vine", TABPFN): (joint, joint),
      ("independence", "none"): (
        _const(0.5),
        _const(0.3),
      ),
    },
  )
  curve = simulation.s4_tables(collect([tmp_path]))["figure_s4b"]
  assert sorted(curve.loc[curve["metric"] == "kl", "k"]) == [1, 2, 3, 4]


def test_a1_reads_every_draw_score_the_application_writes() -> None:
  """Table A1-a picks the draw scores out by name: a score renamed in the
  application would drop out of the table without an error."""
  rng = np.random.default_rng(3)
  observed = np.tile([10.0, 60.0, 950.0, 3.0, 5.0], (4, 1))
  draws = observed[:, None, :] * (1.0 + 0.01 * rng.standard_normal((4, 16, 5)))
  frame = score_draws(observed, draws, np.ones(5))
  written = {
    c for c in frame.columns if not c.startswith(("crps_", "violation_"))
  }
  assert written == set(application.DRAW_SCORES)


def test_a1_pairs_by_station_and_passes_the_bootstrap_through(
  tmp_path: Path,
) -> None:
  """A1's arms are compared station by station, and the uncertainty is the
  application's date-block bootstrap: recomputing an error here, over
  station means, would put a second, inconsistent interval in the paper."""
  rng = np.random.default_rng(7)
  rows = []
  for station in range(5):
    for issue in range(30):
      # The cells as `--onedir` reads them: the one-direction vine is the
      # vine, the averaged one carries its own name.
      for arm, shift in (
        ("vine-mixture", 0.0),
        ("vine-mixture-averaged", 0.05),
        ("chain-mixture", 0.1),
        ("independence", 0.4),
      ):
        rows.append(
          {
            "station": station,
            "context_length": 730,
            "issue": issue,
            "arm": arm,
            "joint_nll": 1.0 + station + shift + 0.5 * rng.standard_normal(),
          }
        )
  folder = tmp_path / "cells" / "s0"
  folder.mkdir(parents=True)
  pd.DataFrame(rows).to_parquet(folder / "log_scores.parquet")
  (folder / "DONE").write_text("")
  paired = pd.DataFrame({"score": ["joint_nll"], "low": [-0.2], "high": [0.0]})
  paired.to_parquet(tmp_path / "summary_paired.parquet")
  tables = application.a1_tables(collect([tmp_path], application.A1_TABLES))
  supplement = tables["table_a1a_supplement"]
  log = supplement[supplement["main"] & (supplement["score"] == "joint_nll")]
  row = log.set_index("arm").loc["chain-mixture"]
  assert row["pairs"] == 5
  station = pd.DataFrame(rows).groupby(["station", "arm"])["joint_nll"].mean()
  diff = station.xs("chain-mixture", level="arm") - station.xs(
    "vine-mixture", level="arm"
  )
  assert row["diff_mean"] == pytest.approx(diff.mean())
  assert row["diff_low"] < row["diff_mean"] < row["diff_high"]
  main = tables["table_a1a"]
  vine = main[main["score"] == "joint_nll"].set_index("arm").loc["vine-mixture"]
  assert vine["diff_chain_mean"] == pytest.approx(-diff.mean())
  assert (
    vine["diff_chain_low"] < vine["diff_chain_mean"] < vine["diff_chain_high"]
  )
  assert vine["sign"] == application.SIGN
  assert "diff_se" not in main.columns
  assert "diff_mean" not in main.columns
  assert tables["a1_paired"]["low"].tolist() == [-0.2]
  gains = tables["figure_a1b"]
  assert len(gains) == 5
  assert (gains["vine-mixture"] > 0).all()


def _a1_logs(
  root: Path, arms: dict[str, float], rng: np.random.Generator
) -> pd.DataFrame:
  """A cell of log scores at L = 730, four stations, eight issues."""
  rows = [
    {
      "station": station,
      "context_length": 730,
      "issue": pd.Timestamp("2025-01-01") + pd.Timedelta(days=issue),
      "arm": arm,
      "joint_nll": 1.0 + shift + 0.2 * rng.standard_normal(),
    }
    for station in range(4)
    for issue in range(8)
    for arm, shift in arms.items()
  ]
  folder = root / "cells" / "s0"
  folder.mkdir(parents=True)
  frame = pd.DataFrame(rows)
  frame.to_parquet(folder / "log_scores.parquet")
  (folder / "DONE").write_text("")
  return frame


def test_a1a_never_reads_the_averaged_vine_as_a_reference(
  tmp_path: Path,
) -> None:
  """Table A1-a's main difference is against the chain mixture and the
  supplement's against the one-direction vine mixture; reading the
  averaged vine as that reference would compare with a density no draw
  follows. Without the one-direction pass the supplement's log-score
  differences must stay blank, not fall back to the averaged vine. The
  constant copulas enter from the application's station means, their
  intervals from their per-issue log scores; and the constant pass's own
  paired table, whose vine log score is the averaged one, must name it so
  even beside a collect that read the one-direction vine."""
  rng = np.random.default_rng(3)
  arms = {
    "vine-mixture": 0.0,
    "vine-mixture-averaged": -0.3,
    "chain-mixture": 0.1,
    "independence": 0.5,
  }
  logs = _a1_logs(tmp_path, arms, rng)
  constant = logs[logs["arm"] == "independence"].assign(
    arm="constant-vine", joint_nll=lambda f: f["joint_nll"] - 0.2
  )
  constant.to_parquet(tmp_path / "constant_log_scores.parquet")
  station = (
    constant.groupby(["station", "context_length", "arm"])["joint_nll"]
    .mean()
    .reset_index()
    .rename(columns={"joint_nll": "value"})
    .assign(score="joint_nll")
  )
  station.to_parquet(
    tmp_path / "summary_added_after_l365_constant_station_scores.parquet"
  )
  pd.DataFrame(
    {
      "context_length": [730],
      "score": ["joint_nll"],
      "minuend": ["constant-vine"],
      "subtrahend": ["vine-mixture"],
      "mean": [0.1],
    }
  ).to_parquet(tmp_path / "summary_added_after_l365_constant_paired.parquet")
  (tmp_path / "selection.json").write_text(
    json.dumps({"vine_log_score": "one-direction"})
  )
  tables = application.a1_tables(collect([tmp_path], application.A1_TABLES))
  means = (
    pd.concat([logs, constant])
    .groupby(["arm", "station"])["joint_nll"]
    .mean()
    .groupby("arm")
    .mean()
  )
  main = tables["table_a1a"]
  row = main[main["score"] == "joint_nll"].set_index("arm").loc["constant-vine"]
  assert row["mean"] == pytest.approx(means["constant-vine"])
  assert row["diff_chain_mean"] == pytest.approx(
    means["constant-vine"] - means["chain-mixture"]
  )
  assert row["diff_chain_low"] < row["diff_chain_mean"] < row["diff_chain_high"]
  supplement = tables["table_a1a_supplement"]
  log = supplement[supplement["score"] == "joint_nll"].set_index("arm")
  assert log.loc["constant-vine", "diff_mean"] == pytest.approx(
    means["constant-vine"] - means["vine-mixture"]
  )
  assert log.loc["vine-mixture-averaged", "diff_mean"] == pytest.approx(
    means["vine-mixture-averaged"] - means["vine-mixture"]
  )
  passed = tables["a1_added_after_l365_constant_paired"]
  # The constant pass's row names the averaged vine; the summary's own,
  # after it, pairs with the one-direction vine.
  assert passed["subtrahend"].tolist() == [
    "vine-mixture-averaged",
    "vine-mixture",
  ]
  assert passed["mean"].iloc[1] == pytest.approx(
    means["constant-vine"] - means["vine-mixture"]
  )
  # Without the pass, the cells' vine log score is the averaged one.
  bare = tmp_path / "bare"
  _a1_logs(
    bare, {k: v for k, v in arms.items() if not k.endswith("averaged")}, rng
  )
  tables = application.a1_tables(collect([bare], application.A1_TABLES))
  supplement = tables["table_a1a_supplement"]
  log = supplement[supplement["score"] == "joint_nll"]
  assert log[["diff_mean", "diff_low", "diff_high"]].isna().all(axis=None)
  averaged = log[log["arm"] == "vine-mixture-averaged"]
  assert averaged["diff_chain_mean"].notna().all()


def test_a1a_puts_l730_in_the_main_table_and_the_rest_in_the_supplement(
  tmp_path: Path,
) -> None:
  """Table A1-a's main entries are fixed before L = 730 is read: at L = 730,
  the log score of the one-direction vines, the chain, its first order,
  the constant copulas, recal and independence, and the draw scores of the
  mixtures, the constant copulas and independence, the variogram score
  centered. A main table that mixed L = 365 in, ranked the averaged vine's
  log score, or dropped an entry not yet computed would read as final with
  the wrong entries; each gap keeps a blank row saying why, L = 365 has the
  same layout in the supplement, and every other entry follows there."""
  rng = np.random.default_rng(5)
  logs, draws = [], []
  log_arms = ("vine-mixture", "chain-mixture", "vine", "chain", "recal")
  drawn = ("vine-mixture", "chain-mixture", "independence")
  for length in (365, 730):
    for station in range(4):
      for issue in range(6):
        case = {"station": station, "context_length": length, "issue": issue}
        for arm in (*log_arms, "independence"):
          shift = 0.2 if arm == "chain-mixture" else 0.0
          value = 1.0 + shift + 0.1 * rng.standard_normal()
          logs.append({**case, "arm": arm, "joint_nll": value})
        for arm in drawn:
          draws.append(
            {
              **case,
              "arm": arm,
              **{
                score: 1.0 + 0.1 * rng.standard_normal()
                for score in (
                  *application.DRAW_SCORES,
                  "crps_dew_point_temperature",
                  "crps_water_vapor_mixing_ratio",
                )
              },
            }
          )
  folder = tmp_path / "cells" / "s0"
  folder.mkdir(parents=True)
  pd.DataFrame(logs).to_parquet(folder / "log_scores.parquet")
  pd.DataFrame(draws).to_parquet(folder / "draw_scores.parquet")
  (folder / "DONE").write_text("")
  centered = pd.DataFrame(
    [
      {
        "station": station,
        "context_length": length,
        "arm": arm,
        "score": "variogram_centered",
        "value": 0.5,
      }
      for length in (365, 730)
      for station in range(4)
      for arm in drawn
    ]
  )
  centered.to_parquet(
    tmp_path / "summary_added_after_l365_station_scores.parquet"
  )
  tables = application.a1_tables(collect([tmp_path], application.A1_TABLES))
  main = tables["table_a1a"]
  assert set(main["context_length"]) == {730}
  held = main[main["note"] == ""]
  expected = {
    (arm, "joint_nll")
    for arm in ("chain-mixture", "chain", "recal", "independence")
  }
  expected |= {
    (arm, score) for arm in drawn for score in application.A1_MAIN_DRAW_SCORES
  }
  assert set(zip(held["arm"], held["score"], strict=True)) == expected
  blank = main[main["note"] != ""]
  assert blank["mean"].isna().all()
  assert blank["added_after_l365"].all()
  notes = dict(zip(zip(blank["arm"], blank["score"]), blank["note"]))
  # Read without the one-direction pass, the vines have no log score.
  assert notes[("vine-mixture", "joint_nll")] == application.NOT_COMPUTED
  assert notes[("vine", "joint_nll")] == application.NOT_COMPUTED
  constant = {k: v for k, v in notes.items() if k[0].startswith("constant")}
  assert len(constant) == 2 * (1 + len(application.A1_MAIN_DRAW_SCORES))
  assert set(constant.values()) == {application.NOT_COMPUTED}
  supplement = tables["table_a1a_supplement"]
  at365 = supplement[supplement["context_length"] == 365]
  # L = 365 in the main table's layout -- eight log scores, four draw scores
  # of five arms, blanks included -- then the averaged vines' log scores and
  # three supplementary draw scores of the three drawn arms.
  assert len(at365) == 8 + 5 * 4 + 2 + 3 * 3
  laid = at365[at365["arm"].isin(application.A1_LOG_ARMS)]
  vine = laid[
    (laid["arm"] == "vine-mixture")
    & laid["score"].isin(application.A1_MAIN_DRAW_SCORES)
  ]
  assert vine["mean"].notna().all()
  assert len(vine) == len(application.A1_MAIN_DRAW_SCORES)
  unranked = supplement[~supplement["ranked"]]
  assert set(zip(unranked["arm"], unranked["score"], strict=True)) == {
    ("vine-mixture-averaged", "joint_nll"),
    ("vine-averaged", "joint_nll"),
  }
  assert set(unranked["context_length"]) == {365, 730}
  assert unranked["mean"].notna().all()
  at730 = supplement[supplement["context_length"] == 730]
  # The main table's rows come again, with the one-direction vine's column.
  assert at730["main"].sum() == len(main)
  rest = at730[~at730["main"]]
  assert "variogram" in set(rest["score"])
  assert "variogram_centered" not in set(rest["score"])
  station = pd.DataFrame(logs)
  station = station[station["context_length"] == 730]
  means = station.groupby(["station", "arm"])["joint_nll"].mean()
  diff = means.xs("independence", level="arm") - means.xs(
    "chain-mixture", level="arm"
  )
  row = held[(held["arm"] == "independence") & (held["score"] == "joint_nll")]
  assert row["diff_chain_mean"].iloc[0] == pytest.approx(diff.mean())
  assert row["chain_pairs"].iloc[0] == 4


def test_the_command_writes_its_tables_and_progress_outside_the_inputs(
  tmp_path: Path,
) -> None:
  """The command must count finished replicates against the configuration,
  so a partial table says how far it is from done, and must refuse to write
  into a directory it reads, which a running job may be filling."""
  runs = tmp_path / "runs"
  write_cell(runs, _arms(0.3, 0.2, 0.6))
  config = tmp_path / "s1.toml"
  config.write_text(
    "[study]\n"
    'name = "s1"\nsettings = ["iid"]\nd = [3]\nn = [500]\nreps = 2\n'
    f'backends = ["{TABPFN}"]\n'
    '[[study.dgps]]\nlabel = "vine"\nkind = "vine"\n'
  )
  out = tmp_path / "summary"
  argv = ["s1", "--in", str(runs), "--out", str(out), "--config", str(config)]
  # The d is half done, so its partial tables are written on request.
  assert cli.main([*argv, "--include-incomplete-d"]) == 0
  progress = pd.read_csv(out / "progress.csv")
  assert progress[["expected", "done"]].to_numpy().tolist() == [[2, 1]]
  assert (out / "table_s1b_stored_vine.csv").exists()
  assert (out / "check_flags.csv").exists()
  with pytest.raises(SystemExit):
    cli.main(["s1", "--in", str(runs), "--out", str(runs / "summary")])


def test_reps_keeps_the_choosing_replicates_out_of_every_table(
  tmp_path: Path,
) -> None:
  """A replicate that chose one of a study's settings must not score it.

  S3's reps 0-2 chose its feature transform; a summary that read them would
  score the choice on the data that made it, in the tables and in the cost
  rows alike, and its progress would count them as missing.
  """
  runs = tmp_path / "runs"
  write_cell(runs, _arms(9.0, 9.0, 9.0), rep=0)
  kept = write_cell(runs, _arms(0.3, 0.2, 0.6), rep=1)
  config = tmp_path / "s1.toml"
  config.write_text(
    "[study]\n"
    'name = "s1"\nsettings = ["iid"]\nd = [3]\nn = [500]\nreps = 2\n'
    f'backends = ["{TABPFN}"]\n'
    '[[study.dgps]]\nlabel = "vine"\nkind = "vine"\n'
  )
  out = tmp_path / "summary"
  argv = ["s1", "--in", str(runs), "--out", str(out), "--config", str(config)]
  assert cli.main([*argv, "--reps", "1"]) == 0

  restricted = collect([runs]).restrict([1])
  assert list(restricted.sources["cell"]) == [kept]
  assert set(restricted.tables["scores"]["cell"]) == {kept}
  assert set(pd.read_csv(out / "cells.csv")["cell"]) == {kept}
  assert restricted.tables["scores"]["value"].max() < 1.0
  progress = pd.read_csv(out / "progress.csv")
  assert progress[["expected", "done"]].to_numpy().tolist() == [[1, 1]]
  with pytest.raises(SystemExit):
    cli.main(["a1", "--in", str(runs), "--out", str(out), "--reps", "1"])


def test_a_mass_corrects_the_divergence_and_needs_its_ess(
  tmp_path: Path,
) -> None:
  """A vine is not normalized, so its divergence is understated by the log
  of its mass, the size of the chain - vine gaps; the mass-corrected table
  must remove that. A mass whose importance ratios rest on a few points is
  no estimate and must not be reported (E12's ESS rule), neither in the
  table nor as a number in the unit's own row. The per-arm table must carry
  each arm's control-variate-corrected divergence beside its raw one, the
  chain and the independence copula, whose mass is one, as scored."""
  arms = {
    ("chain", TABPFN): (_const(0.3), _const(0.0)),
    ("vine", TABPFN): (_const(0.2), _const(0.25)),
    ("independence", "none"): (_const(0.6), _const(0.4)),
  }
  write_cell(tmp_path, arms)
  tables = simulation.s1_tables(collect([tmp_path]))
  mass = tables["mass"].set_index(["arm", "member"])
  assert mass.loc[("vine", "mixture"), "mean"] == pytest.approx(np.exp(-0.25))
  corrected = tables["table_s1b_stored_vine_mass_corrected"].set_index("metric")
  assert corrected.loc["copula_kl", "mean"] == pytest.approx(0.0, abs=1e-12)
  raw = tables["table_s1b_stored_vine"].set_index("metric")
  assert raw.loc["copula_kl", "mean"] == pytest.approx(-0.25)
  figure = tables["figure_s1a"].set_index(["arm", "metric"])
  assert "plain_mean" not in figure.columns
  vine = figure.loc[("vine", "kl")]
  assert vine["cv_mean"] == pytest.approx(0.2 - 0.25)
  assert vine["cv_units"] == 1
  for arm, value in (("chain", 0.3), ("independence", 0.6)):
    assert figure.loc[(arm, "kl"), "cv_mean"] == pytest.approx(value)
  spiky = _const(0.0, m=64)
  spiky[0, 0] = 8.0
  arms[("vine", TABPFN)] = (spiky, spiky)
  arms[("chain", TABPFN)] = (_const(0.3, m=64), _const(0.1, m=64))
  arms[("independence", "none")] = (_const(0.6, m=64), _const(0.4, m=64))
  write_cell(tmp_path, arms)
  tables = simulation.s1_tables(collect([tmp_path]))
  mass = tables["mass"]
  vine = mass[(mass["arm"] == "vine") & (mass["member"] == "mixture")]
  assert vine["estimable"].tolist() == [0]
  assert vine["mean"].isna().all()
  units = tables["mass_units"]
  unit = units[(units["arm"] == "vine") & (units["member"] == "mixture")]
  assert not unit["estimable"].any()
  assert unit[["mass", "mass_cv", "mass_cv_se"]].isna().all(axis=None)


def test_mass_reporting_counts_the_replicates_passing_the_ess_rule(
  tmp_path: Path,
) -> None:
  """Each entry's mass, and the corrected divergences, are given only when
  at least 80% of its replicates pass the ESS rule. The table must count,
  per arm and entry, the replicates with a mass and those passing, and say
  whether the entry is reported: 4 of 5 is, 3 of 5 is not; read off the
  mass's mean alone, a withheld entry would not say how close it came. The
  control-variate mass needs the chain to pass too, so the vine's count for
  it is of the replicates where both pass."""
  m = 64
  spiky = _const(0.0, m=m)
  spiky[0, 0] = 8.0
  flat = _const(0.1, m=m)
  for rep in range(5):
    arms = {
      ("chain", TABPFN): (_const(0.3, m=m), spiky if rep == 0 else flat),
      ("vine", TABPFN): (_const(0.2, m=m), spiky if rep < 2 else flat),
      ("independence", "none"): (_const(0.6, m=m), _const(0.4, m=m)),
    }
    write_cell(tmp_path, arms, n=500, rep=rep)
    write_cell(
      tmp_path, {**arms, ("vine", TABPFN): (flat, flat)}, n=1000, rep=rep
    )
  table = simulation.s1_tables(collect([tmp_path]))["mass_reporting"]
  rows = table.set_index("n")
  assert rows.loc[500, "chain_units"] == 5
  assert rows.loc[500, "chain_estimable"] == 4
  assert bool(rows.loc[500, "chain_reported"])
  assert rows.loc[500, "vine_estimable"] == 3
  assert not bool(rows.loc[500, "vine_reported"])
  assert rows.loc[1000, "vine_estimable"] == 5
  assert bool(rows.loc[1000, "vine_reported"])
  assert rows.loc[500, "chain_cv_estimable"] == 4
  assert rows.loc[500, "vine_cv_estimable"] == 3
  assert not bool(rows.loc[500, "vine_cv_reported"])
  assert rows.loc[1000, "vine_cv_estimable"] == 4
  assert bool(rows.loc[1000, "vine_cv_reported"])


def test_the_chain_is_the_control_variate_of_a_mass(tmp_path: Path) -> None:
  """The chain's ratio has mean one, so a vine's mass estimated against it
  loses the test-point noise they share; an estimate that ignored the
  control would carry the chain's sampling error into every correction.
  The chain's plain mass sits beside the vine's in the side-by-side table,
  so the skew of the plain mean is read off a normalized density."""
  rng = np.random.default_rng(8)
  chain = 0.3 * rng.standard_normal((1, 64))
  arms = {
    ("chain", TABPFN): (chain, chain),
    ("vine", TABPFN): (chain + np.log(1.02), chain + np.log(1.02)),
    ("independence", "none"): (_noisy(rng, 0.6), _noisy(rng, 0.4)),
  }
  write_cell(tmp_path, arms)
  tables = simulation.s1_tables(collect([tmp_path]))
  mass = tables["mass"]
  mixture = mass[mass["member"] == "mixture"].set_index("arm")
  assert mixture.loc["vine", "mean_cv"] == pytest.approx(1.02)
  assert mixture.loc["chain", "mean_cv"] == pytest.approx(1.0)
  plain = 1.02 * np.exp(chain).mean()
  assert mixture.loc["vine", "mean"] == pytest.approx(plain)
  side = tables["mass_side"].iloc[0]
  assert side["chain"] == pytest.approx(np.exp(chain).mean())
  assert side["vine"] == pytest.approx(plain)
  assert side["vine_cv"] == pytest.approx(1.02)


def test_s4_runs_pair_with_s1_under_their_own_labels(tmp_path: Path) -> None:
  """S4's runs reuse S1's cell keys; read without labels, a rerun would be
  dropped as a copy of S1's cell, and each comparison would pair a run
  with itself."""
  s1, svine, pit, k10 = (tmp_path / name for name in ("s1", "sv", "pit", "k"))
  for rep in range(2):
    base = 0.1 * rep
    s1_arms = {
      ("chain", TABPFN): (_const(0.3 + base, k=5), _const(0.1, k=5)),
      ("vine", TABPFN): (_const(0.2 + base, k=5), _const(0.05, k=5)),
      ("independence", "none"): (_const(0.6 + base), _const(0.4)),
    }
    write_cell(s1, s1_arms, rep=rep)
    write_cell(
      svine,
      {("svine", TABPFN): (_const(0.25 + base, k=5), _const(0.08, k=5))},
      rep=rep,
    )
    write_cell(
      pit,
      {
        ("chain", TABPFN): (_const(0.5 + base), _const(0.3)),
        ("vine", TABPFN): (_const(0.45 + base), _const(0.25)),
        ("independence", "none"): (_const(0.7 + base), _const(0.4)),
      },
      rep=rep,
      pit_folds=1,
    )
    write_cell(
      k10,
      {("vine", TABPFN): (_const(0.2 + base, k=7), _const(0.05, k=7))},
      rep=rep,
    )
  collected = collect([s1, svine, pit, k10], labels=["s1", "svine", "pit", "k"])
  tables = simulation.s4_tables(collected)
  s4c = tables["table_s4c"].set_index("metric")
  assert s4c.loc["kl", "units"] == 2
  assert s4c.loc["kl", "mean"] == pytest.approx(-0.05)
  curve = tables["figure_s4b"]
  vine = curve[(curve["arm"] == "vine") & (curve["metric"] == "kl")]
  assert sorted(vine["k"]) == [1, 2, 3, 4, 5, 6, 7]
  agreement = tables["s4b_agreement"]
  assert agreement["max_abs_log_ratio"].max() == pytest.approx(0.0)


def _s4_rep_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
  """S1, simplified-vine and K = 10 runs where S1 lacks Nori's reps 0-1.

  Every run holds TabPFN's reps 0-3 and Nori's 0-3 at d = 10, n = 1000;
  S1 holds TabPFN's 0-3 and Nori's 2-3 only, as while vm2 still computes
  them. The vine is 0.2 and the simplified vine 0.25 in every replicate.
  """
  s1, svine, k10 = (tmp_path / name for name in ("s1", "sv", "k"))
  for backend in (TABPFN, "nori"):
    for rep in range(4):
      if backend == TABPFN or rep >= 2:
        write_cell(
          s1,
          {
            ("chain", backend): (_const(0.3, k=5), _const(0.1, k=5)),
            ("vine", backend): (_const(0.2, k=5), _const(0.05, k=5)),
            ("independence", "none"): (_const(0.6), _const(0.4)),
          },
          backend=backend,
          d=10,
          n=1000,
          rep=rep,
        )
      write_cell(
        svine,
        {("svine", backend): (_const(0.25, k=5), _const(0.08, k=5))},
        backend=backend,
        d=10,
        n=1000,
        rep=rep,
      )
      write_cell(
        k10,
        {("vine", backend): (_const(0.2, k=7), _const(0.05, k=7))},
        backend=backend,
        d=10,
        n=1000,
        rep=rep,
      )
  return s1, svine, k10


def test_s4_refuses_or_names_the_replicates_s1_lacks(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """S4 pairs each part's replicate with S1's cell of the same replicate.
  While S1 lacks some for one backend, every S4 table of that backend
  would rest on fewer replicates than another's with nothing to say so. The
  summary must refuse, naming what S1 lacks; asked to go on, it must pair
  the replicates both hold and name them, per part and backend, in
  s4_reps.csv and the manifest."""
  s1, svine, k10 = _s4_rep_dirs(tmp_path)
  argv = ["s4", "--in", f"s1={s1}", "--in", f"svine={svine}"]
  argv += ["--in", f"k={k10}", "--out"]
  with pytest.raises(SystemExit):
    cli.main([*argv, str(tmp_path / "refused")])
  assert "S1 lacks 4" in capsys.readouterr().err
  assert not (tmp_path / "refused").exists()
  out = tmp_path / "partial"
  assert cli.main([*argv, str(out), "--allow-partial-s1"]) == 0
  reps = pd.read_csv(out / "s4_reps.csv", keep_default_na=False)
  reps = reps.set_index(["part", "backend"])
  for part in ("svine", "k"):
    assert reps.loc[(part, "nori"), "reps"] == "0-3"
    assert reps.loc[(part, "nori"), "s1_lacking"] == "0-1"
    assert reps.loc[(part, "nori"), "s1_lacking_units"] == 2
    assert reps.loc[(part, TABPFN), "s1_lacking"] == ""
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["allow_partial_s1"] is True
  assert {row["part"] for row in manifest["s4_reps"]} == {"svine", "k"}
  s4c = pd.read_csv(out / "table_s4c.csv")
  units = s4c[s4c["metric"] == "kl"].set_index("backend")["units"]
  assert units.to_dict() == {"nori": 2, TABPFN: 4}


def test_figure_s4b_reads_every_k_from_the_slice_whatever_s1_lacks(
  tmp_path: Path,
) -> None:
  """Figure S4-b takes every k from the K = 10 slice: S1's members agree
  with the slice's only where both ran on one card type, so joining them
  at k = 5 would put a card change in the curve. Where S1 lacks replicates
  the slice holds, the curve must still read all of the slice's."""
  s1, svine, k10 = _s4_rep_dirs(tmp_path)
  collected = collect([s1, svine, k10], labels=["s1", "svine", "k"])
  with pytest.raises(ValueError, match="S1 lacks 4"):
    simulation.s4_tables(collected)
  curve = simulation.s4_tables(collected, partial_s1=True)["figure_s4b"]
  nori = curve[
    (curve["backend"] == "nori")
    & (curve["arm"] == "vine")
    & (curve["metric"] == "kl")
  ].set_index("k")
  assert sorted(nori.index) == [1, 2, 3, 4, 5, 6, 7]
  assert set(nori["units"]) == {4}


def test_s4_recal_pairs_s1s_replicates_on_the_adopted_vine(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """S4's recal table sets recalibrated independence beside S1's arms,
  paired by replicate, with the vine the summary adopts (vine-folds10):
  read by its own label, the vine would be missing, and unpaired, the
  errors would carry the spread between replicates. A d where only some
  cells hold recal is left out, with a warning, so recal never rests on
  fewer replicates than the arms beside it."""
  values = {}
  for rep, level in enumerate((0.5, 0.7, 0.6)):
    recal, chain, vine, indep = level + np.array([0.0, -0.1, -0.15, 0.2])
    vine += 0.01 * rep
    values[rep] = (recal, chain, vine, indep)
    arms = {
      ("chain", TABPFN): (_const(chain, k=5), _const(0.1, k=5)),
      ("vine-folds10", TABPFN): (_const(vine, k=5), _const(0.05, k=5)),
      ("recal", TABPFN): (_const(recal), _const(0.3)),
      ("independence", "none"): (_const(indep), _const(0.4)),
    }
    write_cell(tmp_path, arms, d=5, n=1000, rep=rep)
    if rep != 2:
      write_cell(tmp_path, arms, d=10, n=1000, rep=rep)
  partial = {
    ("chain", TABPFN): (_const(0.4, k=5), _const(0.1, k=5)),
    ("vine-folds10", TABPFN): (_const(0.35, k=5), _const(0.05, k=5)),
    ("independence", "none"): (_const(0.7), _const(0.4)),
  }
  write_cell(tmp_path, partial, d=10, n=1000, rep=2)
  collected = collect([tmp_path], adopt=[Adopted("vine-folds10")])
  with caplog.at_level("WARNING"):
    table = simulation.s4_tables(collected)["table_s4_recal"]
  assert set(table["d"]) == {5}
  assert "2 of its 3 cells" in caplog.text
  rows = table[table["metric"] == "kl"].set_index("quantity")
  # The vine is the stored one whatever the paper reads, so its rows must
  # name it, and no other row a vine it does not read.
  assert rows["vine"].to_dict() == {
    "recal": "",
    "recal - independence": "",
    "chain - recal": "",
    "vine - recal": "vine-folds10",
  }
  recal, chain, vine, indep = np.array([values[r] for r in range(3)]).T
  for quantity, diff in (
    ("recal", recal),
    ("recal - independence", recal - indep),
    ("chain - recal", chain - recal),
    ("vine - recal", vine - recal),
  ):
    assert rows.loc[quantity, "units"] == 3
    assert rows.loc[quantity, "mean"] == pytest.approx(diff.mean())
    assert rows.loc[quantity, "se"] == pytest.approx(
      diff.std(ddof=1) / np.sqrt(3)
    )


def test_s4a_pairs_each_comparison_on_the_units_both_trainings_hold(
  tmp_path: Path,
) -> None:
  """Table S4-a compares three trainings of the vine at k = 1: in-sample
  (the S4 cells' own vine), S1's vine-folds10 and the 5-fold run. Read by
  position, or from a superseded S1 copy, a comparison would pair the wrong
  training or the wrong cell. Matched on the units all three hold, a
  backend the 5-fold run leaves out by design (Nori at d = 10) would vanish
  from in-sample less 10 folds, the ablation itself; and a failed cell must
  be told from a unit left out by design. Each comparison is paired on its
  own units, with both levels on them, and the slice's agreement is read
  against the S1 copy collect kept."""
  old, rerun, pit, pit5, k10 = (
    tmp_path / name for name in ("s1", "rerun", "pit", "pit5", "k")
  )
  nori = "nori"

  def s1_arms(folds10: float, backend: str) -> dict[tuple[str, str], Ratios]:
    return {
      ("vine", backend): (_const(folds10 + 1.0, k=5), _const(0.05, k=5)),
      ("vine-folds10", backend): (_const(folds10, k=5), _const(0.05, k=5)),
      ("independence", "none"): (_const(0.6), _const(0.4)),
    }

  def vine(value: float, backend: str) -> dict[tuple[str, str], Ratios]:
    return {
      ("chain", backend): (_const(9.0), _const(9.0)),
      ("vine", backend): (_const(value), _const(0.1)),
    }

  write_cell(old, s1_arms(5.0, TABPFN), rep=0)
  write_cell(rerun, s1_arms(0.2, TABPFN), rep=0)
  for rep in (1, 2):
    write_cell(old, s1_arms(0.2 + 0.1 * rep, TABPFN), rep=rep)
  for rep in range(3):
    base = 0.1 * rep
    write_cell(pit, vine(0.45 + base, TABPFN), rep=rep, pit_folds=1)
    write_cell(
      pit, vine(0.5 + base, nori), rep=rep, pit_folds=1, d=10, backend=nori
    )
    write_cell(old, s1_arms(0.3 + base, nori), rep=rep, d=10, backend=nori)
    if rep < 2:
      # Replicate 2 of TabPFN's 5-fold run failed: missing, not by design.
      write_cell(pit5, vine(0.25 + base, TABPFN), rep=rep)
      write_cell(
        k10,
        {("vine", TABPFN): (_const(1.2 + base, k=7), _const(0.05, k=7))},
        rep=rep,
      )
  dirs = [old, rerun, pit, pit5, k10]
  labels = ["s1", "s1", "pit", "pit5", "k"]
  with pytest.raises(ValueError, match="--supersede OLD=NEW"):
    collect(dirs, labels=labels, arms=["vine-folds10"])
  collected = collect(
    dirs, labels=labels, arms=["vine-folds10"], supersede=[(old, rerun)]
  )
  tables = simulation.s4_tables(collected)
  s4a = tables["table_s4a"]
  s4a = s4a[(s4a["metric"] == "kl") & (s4a["decomposition"] == "vine")]
  s4a = s4a.set_index(["backend", "comparison"])
  tab = s4a.loc[TABPFN]
  assert tab.loc["insample-folds10", "units"] == 3
  assert tab.loc["insample-folds10", "mean"] == pytest.approx(0.25)
  assert tab.loc["insample-folds10", "missing"] == 0
  assert tab.loc["insample-folds10", "right_mean"] == pytest.approx(0.3)
  shown = ["mean", "se", "left_mean", "right_mean"]
  for comparison in ("insample-folds5", "folds5-folds10"):
    assert tab.loc[comparison, "units"] == 2
    assert tab.loc[comparison, "missing"] == 1
    assert tab.loc[comparison, "not_run"] == 0
    assert tab.loc[comparison, "status"] == "incomplete"
    assert tab.loc[comparison, shown].isna().all()
  nor = s4a.loc[nori]
  assert nor.loc["insample-folds10", "units"] == 3
  assert nor.loc["insample-folds10", "mean"] == pytest.approx(0.2)
  for comparison in ("insample-folds5", "folds5-folds10"):
    assert nor.loc[comparison, "units"] == 0
    assert nor.loc[comparison, "not_run"] == 3
    assert nor.loc[comparison, "missing"] == 0
    assert nor.loc[comparison, "status"] == "not run"
  levels = tables["table_s4a_trainings"]
  levels = levels[
    (levels["metric"] == "kl") & (levels["decomposition"] == "vine")
  ]
  assert set(levels["backend"]) == {TABPFN}
  assert set(levels["units"]) == {2}
  assert set(levels["status"]) == {"incomplete"}
  assert levels[["mean", "se"]].isna().all(axis=None)
  units = tables["table_s4a_units"]
  units = units[units["decomposition"] == "vine"].set_index(["backend", "rep"])
  assert units.loc[(TABPFN, 2), "folds5"] == "missing"
  assert set(units.loc[nori, "folds5"]) == {"not run"}
  assert set(units.loc[nori, "folds10"]) == {"held"}
  assert "vine-folds10" not in set(tables["figure_s4b"]["arm"])
  agreement = tables["s4b_agreement"]
  assert len(agreement) == 2
  assert agreement["cell"].is_unique
  assert agreement["max_abs_log_ratio"].max() == pytest.approx(0.0)
  # With replicate 2's 5-fold cell in, its entries show their results.
  write_cell(pit5, vine(0.45, TABPFN), rep=2)
  collected = collect(
    dirs, labels=labels, arms=["vine-folds10"], supersede=[(old, rerun)]
  )
  tables = simulation.s4_tables(collected, partial_s1=True)
  s4a = tables["table_s4a"]
  tab = s4a[
    (s4a["metric"] == "kl")
    & (s4a["decomposition"] == "vine")
    & (s4a["backend"] == TABPFN)
  ].set_index("comparison")
  assert set(tab["units"]) == {3}
  assert set(tab["status"]) == {""}
  assert tab.loc["insample-folds5", "mean"] == pytest.approx(0.2)
  assert tab.loc["folds5-folds10", "mean"] == pytest.approx(0.05)
  assert tab.loc["folds5-folds10", "left_mean"] == pytest.approx(0.35)
  assert tab.loc["folds5-folds10", "right_mean"] == pytest.approx(0.3)


def test_s4a_sets_the_chain_beside_the_vine_at_one_member(
  tmp_path: Path,
) -> None:
  """S4-a's question, in-sample against out-of-fold transforms, is asked of
  both decompositions. Read for the vine alone, the chain's rows were
  missing, though every S4 cell fits it; read with one set of units, a
  chain missing where the vine is held would drop the vine's unit or keep
  a chain unit that is not there. Each decomposition is paired on its own
  units, with the vine's columns, the chain's 10-fold training being S1's
  own chain, and S1's cells entering only where an S4 run holds the unit."""
  s1, pit, pit5 = (tmp_path / name for name in ("s1", "pit", "pit5"))
  for rep in range(3):
    base = 0.1 * rep
    write_cell(
      s1,
      {
        ("chain", TABPFN): (_const(0.5 + base, k=5), _const(0.2, k=5)),
        ("vine-folds10", TABPFN): (_const(0.3 + base, k=5), _const(0.1, k=5)),
      },
      rep=rep,
    )
    write_cell(
      pit,
      {
        ("chain", TABPFN): (_const(0.7 + base), _const(0.2)),
        ("vine", TABPFN): (_const(0.45 + base), _const(0.1)),
      },
      rep=rep,
      pit_folds=1,
    )
    five = {("vine", TABPFN): (_const(0.25 + base), _const(0.1))}
    if rep < 2:
      # Replicate 2's 5-fold chain failed; its vine is there.
      five[("chain", TABPFN)] = (_const(0.4 + base), _const(0.2))
    write_cell(pit5, five, rep=rep)
  # An S1 cell at an n no S4 run covers is no unit of S4-a.
  write_cell(
    s1,
    {
      ("chain", TABPFN): (_const(0.5, k=5), _const(0.2, k=5)),
      ("vine-folds10", TABPFN): (_const(0.3, k=5), _const(0.1, k=5)),
    },
    n=2000,
  )
  collected = collect(
    [s1, pit, pit5], labels=["s1", "pit", "pit5"], arms=["vine-folds10"]
  )
  tables = simulation.s4_tables(collected)
  s4a = tables["table_s4a"]
  assert set(s4a["n"]) == {500}
  s4a = s4a[s4a["metric"] == "kl"].set_index(["decomposition", "comparison"])
  assert set(s4a.index.get_level_values("decomposition")) == {"vine", "chain"}
  vine, chain = s4a.loc["vine"], s4a.loc["chain"]
  assert set(vine.columns) == set(chain.columns)
  assert set(vine["units"]) == {3}
  assert vine.loc["insample-folds5", "mean"] == pytest.approx(0.2)
  assert chain.loc["insample-folds10", "units"] == 3
  assert chain.loc["insample-folds10", "mean"] == pytest.approx(0.2)
  for comparison in ("insample-folds5", "folds5-folds10"):
    assert chain.loc[comparison, "units"] == 2
    assert chain.loc[comparison, "missing"] == 1
    assert math.isnan(chain.loc[comparison, "mean"])
  assert vine.loc["folds5-folds10", "mean"] == pytest.approx(-0.05)
  levels = tables["table_s4a_trainings"]
  levels = levels[levels["metric"] == "kl"].set_index(
    ["decomposition", "training"]
  )
  assert levels.loc[("vine", "folds10"), "units"] == 3
  assert levels.loc[("chain", "folds10"), "units"] == 2
  assert levels.loc[("vine", "insample"), "mean"] == pytest.approx(0.55)
  assert math.isnan(levels.loc[("chain", "insample"), "mean"])
  units = tables["table_s4a_units"]
  assert units[["decomposition", "rep", "folds5"]].values.tolist() == [
    ["chain", 2, "missing"]
  ]


def _s4a_vines(
  root: Path, folds10: Sequence[float], insample: Sequence[float]
) -> list[Path]:
  """S1's and the in-sample run's directories, one vine cell per replicate."""
  s1, pit = root / "s1", root / "pit"
  for rep, (mine, theirs) in enumerate(zip(folds10, insample, strict=True)):
    write_cell(
      s1,
      {("vine-folds10", TABPFN): (_const(mine, k=5), _const(0.1, k=5))},
      rep=rep,
    )
    write_cell(
      pit,
      {("vine", TABPFN): (_const(theirs), _const(0.1))},
      rep=rep,
      pit_folds=1,
    )
  return [s1, pit]


def test_s4a_calls_a_difference_clear_by_its_t_interval(
  tmp_path: Path,
) -> None:
  """With few replicates a mean can be beyond two standard errors while its
  95% t interval holds zero, so a reader of the errors alone would call an
  effect the paper's rule does not; at three units the interval is 4.3
  errors wide on each side. An entry with no result must be neither."""
  dirs = _s4a_vines(tmp_path, (0.0, 0.0, 0.0), (0.1, 0.2, 0.3))
  collected = collect(dirs, labels=["s1", "pit"], arms=["vine-folds10"])
  table = simulation.s4_tables(collected)["table_s4a"]
  table = table[table["metric"] == "kl"].set_index("comparison")
  row = table.loc["insample-folds10"]
  assert row["mean"] / row["se"] == pytest.approx(3.4641, abs=1e-4)
  assert (row["beyond_2se"], row["clear"]) == (True, False)
  lacking = table.loc["folds5-folds10"]
  assert (lacking["units"], lacking["missing"]) == (0, 3)
  assert (lacking["beyond_2se"], lacking["clear"]) == (False, False)


def test_s4a_drops_the_points_either_cell_clipped_from_both(
  tmp_path: Path,
) -> None:
  """The two cells of an S4-a comparison fit their own margins and clip test
  points of their own. Each dropping its own alone, the two sides would be
  read on different points, and their difference would hold the points'
  spread. S1's cell holds five members and S4-a compares single vines, so
  the first member must be read, not the mixture that the other studies'
  tables without the clipped points read."""
  rng = np.random.default_rng(17)
  s1, pit = tmp_path / "s1", tmp_path / "pit"

  def noisy(value: float, k: int) -> np.ndarray:
    return -(value + 0.5 * rng.standard_normal((k, M)))

  def points(clipped: int) -> dict[str, np.ndarray]:
    u = np.full((M, 3), 0.5)
    u[clipped, 1] = 1e-8
    return {f"u_{j}": u[:, j] for j in range(3)}

  expected, levels = [], []
  for rep in range(3):
    folds10, insample = noisy(0.2, 5), noisy(0.4, 1)
    write_cell(
      s1,
      {("vine-folds10", TABPFN): (folds10, noisy(0.1, 5))},
      rep=rep,
      points=points(rep),
    )
    write_cell(
      pit,
      {("vine", TABPFN): (insample, noisy(0.1, 1))},
      rep=rep,
      pit_folds=1,
      points=points(rep + 2),
    )
    keep = np.ones(M, dtype=bool)
    keep[[rep, rep + 2]] = False
    left, right = -insample[0][keep].mean(), -folds10[0][keep].mean()
    expected.append(left - right)
    levels.append((left, right))
  collected = collect([s1, pit], labels=["s1", "pit"], arms=["vine-folds10"])
  tables = simulation.s4_tables(collected)
  table = tables["table_s4a_unclipped"].set_index("comparison")
  assert set(table["metric"]) == {"kl"}
  assert set(table["points"]) == {"unclipped"}
  assert set(table["table"]) == {"table_s4a"}
  row = table.loc["insample-folds10"]
  assert row["mean"] == pytest.approx(np.mean(expected))
  assert row["se"] == pytest.approx(np.std(expected, ddof=1) / np.sqrt(3))
  assert (row["left_mean"], row["right_mean"]) == pytest.approx(
    tuple(np.mean(levels, axis=0))
  )
  assert (row["units"], row["n_test"], row["n_kept"]) == (3, M, M - 2)
  assert table.loc["insample-folds5", "status"] == "incomplete"
  full = tables["table_s4a"].set_index(["comparison", "metric"])
  assert full.loc[("insample-folds10", "kl"), "mean"] != pytest.approx(
    row["mean"]
  )


def test_s4a_without_clipped_points_withholds_a_unit_without_transforms(
  tmp_path: Path,
) -> None:
  """A cell written without its margins' transforms can't say which points
  were clipped. Its unit leaves the table without the clipped points, and
  the entry would then rest on fewer replicates than the main table's, so
  it must be withheld; where no cell holds them there is no table."""
  s1, pit = _s4a_vines(tmp_path, (0.2, 0.3), (0.4, 0.5))
  labels = ["s1", "pit"]
  collected = collect([s1, pit], labels=labels, arms=["vine-folds10"])
  assert simulation.s4_tables(collected)["table_s4a_unclipped"].empty
  held = {f"u_{j}": np.full(M, 0.5) for j in range(3)}
  write_cell(
    s1,
    {("vine-folds10", TABPFN): (_const(0.2, k=5), _const(0.1, k=5))},
    rep=0,
    points=held,
  )
  write_cell(
    pit,
    {("vine", TABPFN): (_const(0.4), _const(0.1))},
    rep=0,
    pit_folds=1,
    points=held,
  )
  collected = collect([s1, pit], labels=labels, arms=["vine-folds10"])
  tables = simulation.s4_tables(collected)
  row = tables["table_s4a_unclipped"].set_index("comparison")
  row = row.loc["insample-folds10"]
  assert (row["units"], row["missing"]) == (1, 1)
  assert row["status"] == "incomplete"
  assert math.isnan(row["mean"])
  full = tables["table_s4a"].set_index(["comparison", "metric"])
  assert full.loc[("insample-folds10", "kl"), "units"] == 2


def test_s4a_reads_the_five_fold_runs_design_from_its_config() -> None:
  """S4-a tells a unit left out of the 5-fold run by design from a failed
  one by the run's backend_max_d; a config that changed it alone would
  report failed cells as not run, or the other way round."""
  config = load_study(
    Path(__file__).resolve().parents[2] / "configs" / "study_s4_pit5.toml"
  )
  assert dict(config.backend_max_d) == dict(simulation.S4A_FOLDS5_MAX_D)


def test_s5_reads_an_arm_of_another_training_as_its_decomposition() -> None:
  """S5 fits its vine on 10 folds, labeled vine-folds10 in every table; read
  by that label, Figure S5 would set no vine beside the chain, and a figure
  comparing the two would have to special-case it. The vine must read as
  the vine, its training kept beside it, and its fit and evaluation summed
  apart from the margins'. The evaluation is the one at the fitted
  transforms the paper reports; adding the diagnostic one at the true
  transforms would overstate it."""
  axes = {"dgp": "vine", "d": 5, "n": 1000, "backend": TABPFN, "rep": 0}
  rows = [
    {
      **axes,
      "step": step,
      "decomposition": label,
      "seconds": seconds,
      "regressions": regressions,
    }
    for step, label, seconds, regressions in (
      ("margin_fit", None, 3.0, 5),
      ("copula_fit", "chain", 10.0, 20),
      ("copula_eval", "chain", 4.0, None),
      ("copula_eval_true", "chain", 2.0, None),
      ("structure", "vine-folds10", 6.0, 10),
      ("copula_fit", "vine-folds10", 30.0, 40),
      ("copula_eval", "vine-folds10", 8.0, None),
      ("copula_eval_true", "vine-folds10", 5.0, None),
    )
  ]
  timing = pd.DataFrame(rows).assign(cell="c", device_name="A100")
  collected = Collected(
    tables={"timing": timing},
    sources=pd.DataFrame(columns=["cell", "part", "source"]),
  )
  figure = simulation.s5_tables(collected)["figure_s5"]
  fit = figure[figure["quantity"] == "fit"].set_index("decomposition")
  assert set(fit.index) == {"chain", "vine", "margins"}
  assert fit.loc["vine", "training"] == "folds10"
  assert fit.loc["chain", "training"] == ""
  assert fit.loc["vine", "mean"] == pytest.approx(36.0)
  assert fit.loc["margins", "mean"] == pytest.approx(3.0)
  evaluation = figure[figure["quantity"] == "eval"].set_index("decomposition")
  assert evaluation.loc["chain", "mean"] == pytest.approx(4.0)
  assert evaluation.loc["vine", "mean"] == pytest.approx(8.0)


def _adopting_cells(root: Path) -> tuple[str, str]:
  """Cells at d = 5 and 20 with every training; two lack their adopted one.

  Returns the keys of the two lacking cells: replicate 1 at d = 5 holds the
  study's own vine alone, and at d = 20 the 10-fold vine alone.
  """

  def arms(**vines: float) -> dict[tuple[str, str], Ratios]:
    out = {
      ("chain", TABPFN): (_const(0.5), _const(0.2)),
      ("independence", "none"): (_const(0.9), _const(0.6)),
    }
    for label, value in vines.items():
      out[(label.replace("_", "-"), TABPFN)] = (_const(value), _const(0.1))
    return out

  five = arms(vine=9.0, vine_folds10=0.2)
  five[("vine", "tll")] = (_const(0.7), _const(0.3))
  write_cell(root, five, d=5)
  write_cell(root, arms(vine=9.0, vine_folds20=0.3, vine_folds10=8.0), d=20)
  lacking_five = write_cell(root, arms(vine=9.0), d=5, rep=1)
  lacking_twenty = write_cell(
    root, arms(vine=9.0, vine_folds10=0.2), d=20, rep=1
  )
  return lacking_five, lacking_twenty


ADOPT = (Adopted("vine-folds10"), Adopted("vine-folds20", d=20))


def test_the_vine_is_read_with_the_training_adopted_at_its_d(
  tmp_path: Path,
) -> None:
  """S1 adopts 10 folds at d <= 10 and 20 at d = 20, one vine series across
  d. Read by label alone, the two would be two arms and every table that
  spans d would split; read beside the study's own vine, a cell would hold
  two vines; and a cell without its adopted training, read with another,
  would mix trainings inside the series. The adopted arm must read as the
  vine, the others drop out, a cell lacking its adopted training must be
  left out and listed, and the TLL vine, no training of the study's vine,
  must stay."""
  runs = tmp_path / "runs"
  lacking = _adopting_cells(runs)
  with pytest.raises(ValueError, match="<decomposition>-<training>"):
    collect([runs], adopt=[Adopted("chain-folds10")])
  with pytest.raises(ValueError, match="one label per decomposition"):
    collect([runs], adopt=[*ADOPT, Adopted("vine-folds20")])
  collected = collect([runs], adopt=ADOPT)
  refused = collected.refused.set_index("cell")
  assert sorted(refused.index) == sorted(lacking)
  assert set(refused["expected"]) == {"vine-folds10", "vine-folds20"}
  assert not set(lacking) & set(collected.sources["cell"])
  scores = collected.tables["scores"]
  assert set(scores["decomposition"]) == {"chain", "independence", "vine"}
  assert set(scores["cell"]) == set(collected.sources["cell"])
  figure = simulation.s1_tables(collected)["figure_s1a"]
  kl = figure[figure["metric"] == "kl"]
  vine = kl[kl["arm"] == "vine"].set_index("d")["mean"]
  assert vine.to_dict() == pytest.approx({5: 0.2, 20: 0.3})
  tll = kl[kl["arm"] == "vine-tll"]
  assert tll["mean"].tolist() == pytest.approx([0.7])
  pairs = pointwise_pairs(collected)
  arms = set(pairs["arm_a"]) | set(pairs["arm_b"])
  assert not any("folds" in arm for arm in arms)
  adopted = {5: -0.2, 20: -0.3}
  cells = collected.tables["cells"].set_index("cell")["d"]
  for cell in collected.sources["cell"]:
    pointwise = read_table(collected.cell_dir(cell) / "pointwise", "parquet")
    read = collected.select(pointwise)
    own = read[
      (read["decomposition"] == "vine") & (read["copula_backend"] == TABPFN)
    ]
    assert not own.empty
    np.testing.assert_allclose(own["log_ratio"], adopted[int(cells[cell])])


def test_the_command_marks_the_adopted_training_by_d(tmp_path: Path) -> None:
  """A table spanning d must say which training its vine is at each d, and
  a run must say which cells it left out for lacking theirs; otherwise a
  reader cannot tell one vine series from a mix of trainings."""
  runs = tmp_path / "runs"
  lacking = _adopting_cells(runs)
  out = tmp_path / "summary"
  argv = ["s1", "--in", str(runs), "--out", str(out), "--include-incomplete-d"]
  adopt = ["--adopt", "vine-folds10", "--adopt", "20=vine-folds20"]
  assert cli.main([*argv, *adopt]) == 0
  figure = pd.read_csv(out / "figure_s1a.csv")
  trained = figure.groupby("d")["vine_training"].agg(set)
  assert trained.to_dict() == {5: {"folds10"}, 20: {"folds20"}}
  refused = pd.read_csv(out / "adoption_refused.csv")
  assert sorted(refused["cell"]) == sorted(lacking)
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["adopt"] == [
    {"label": "vine-folds10", "d": None, "part": None},
    {"label": "vine-folds20", "d": 20, "part": None},
  ]
  with pytest.raises(SystemExit):
    cli.main([*argv, "--out", str(tmp_path / "x"), "--adopt", "x=vine-a"])


def test_s5_marks_the_vine_adopted_at_each_d() -> None:
  """S5 fits 10 folds at d <= 10 and 20 at d = 20; once each reads as the
  vine, Figure S5 must still say which training each d's vine is."""
  rows = [
    {
      "d": d,
      "step": "copula_fit",
      "decomposition": label,
      "seconds": 10.0,
      "regressions": 4,
    }
    for d in (5, 20)
    for label in ("chain", "vine")
  ]
  timing = pd.DataFrame(rows).assign(
    cell=lambda f: "c" + f["d"].astype(str),
    dgp="vine",
    n=1000,
    backend=TABPFN,
    rep=0,
    device_name="A100",
  )
  collected = Collected(
    tables={"timing": timing},
    sources=pd.DataFrame(columns=["cell", "part", "source"]),
    adopt=ADOPT,
  )
  figure = simulation.s5_tables(collected)["figure_s5"]
  fit = figure[(figure["quantity"] == "fit")]
  vine = fit[fit["decomposition"] == "vine"].set_index("d")["training"]
  assert vine.to_dict() == {5: "folds10", 20: "folds20"}
  chain = fit[fit["decomposition"] == "chain"]
  assert set(chain["training"]) == {""}


def _s3_mass_cells(
  root: Path,
  *,
  spiky: dict[str, set[tuple[int, int]]],
  chain_spiky: dict[str, set[tuple[int, int]]] | None = None,
) -> dict[tuple[str, int, int], dict[str, float]]:
  """S3 cells at d = 3, two backends, five series and two lengths.

  Every arm's copula log ratio is constant, so a mass is ``exp`` of minus
  it, plain and controlled alike, except the vine's at the ``(rep, L)`` in
  ``spiky[backend]`` and the chain's at those in ``chain_spiky[backend]``,
  which rest on one test point and have no mass. Returns each cell's joint
  divergences, the vine's and the chain's copula divergences
  (``vine_copula``, ``chain_copula``) and the margins' (``margins``).
  """
  chain_spiky = chain_spiky or {}
  rng = np.random.default_rng(21)
  m = 64
  spike = _const(0.0, m=m)
  spike[0, 0] = 8.0
  values: dict[tuple[str, int, int], dict[str, float]] = {}
  for backend in ("timesfm", "tsicl"):
    for rep in range(5):
      level = float(rng.normal(0.8, 0.1))
      for length in (365, 730):
        shift = -0.1 * (length == 730) + float(rng.normal(0.0, 0.01))
        recal = level + shift
        chain, vine, indep = (recal + d for d in (-0.27, -0.30, 0.13))
        vine_copula = 0.25 + float(rng.normal(0.0, 0.02))
        chain_copula = 0.05 + float(rng.normal(0.0, 0.01))
        row = {
          "chain": chain,
          "vine": vine,
          "recal": recal,
          "independence": indep,
          "vine_copula": vine_copula,
          "chain_copula": chain_copula,
          "margins": indep - 0.3,
        }
        values[backend, rep, length] = row
        vine_ratio = (
          spike if (rep, length) in spiky[backend] else _const(vine_copula, m=m)
        )
        chain_ratio = (
          spike
          if (rep, length) in chain_spiky.get(backend, set())
          else _const(chain_copula, m=m)
        )
        arms = {
          ("chain", backend): (_const(chain, m=m), chain_ratio),
          ("vine", backend): (_const(vine, m=m), vine_ratio),
          (_RECAL, backend): (_const(recal, m=m), _const(0.0, m=m)),
          ("independence", "none"): (_const(indep, m=m), _const(0.3, m=m)),
        }
        _s3_cell(
          root, arms, d=3, context_length=length, rep=rep, backend=backend
        )
  return values


def test_s3_reads_the_vine_on_its_renormalized_density(tmp_path: Path) -> None:
  """Most of the vine's raw lead over recal and the chain at d = 3 is its
  mass, so every vine comparison must come renormalized beside raw: per L
  and pooled, with the units shown and the entry withheld below 80% of the
  raw entry's series. The control-variate version needs the chain, its
  control, to pass the ESS rule too, so a series whose chain fails drops
  out of it, and it leaves the chain, recal and independence as scored. The
  plain version is given for chain - vine alone, both arms corrected by
  their own plain masses, whose sampling errors cancel in the difference;
  correcting the vine alone would carry its error whole."""
  spiky = {"timesfm": {(0, 730)}, "tsicl": {(3, 730), (4, 730)}}
  chain_spiky = {"timesfm": {(0, 365)}}
  values = _s3_mass_cells(tmp_path, spiky=spiky, chain_spiky=chain_spiky)
  tables = simulation.s3_tables(collect([tmp_path]))

  def expected(
    backend: str, lengths: tuple[int, ...], version: str
  ) -> dict[str, list[float]]:
    """Each series' quantities, on the series the version keeps."""
    lacking = spiky[backend] | chain_spiky.get(backend, set())
    out: dict[str, list[float]] = {}
    for rep in range(5):
      if version != "raw" and any((rep, ell) in lacking for ell in lengths):
        continue
      rows = [values[backend, rep, ell] for ell in lengths]
      drop = 0.0 if version == "raw" else 1.0
      vine = float(np.mean([r["vine"] - drop * r["vine_copula"] for r in rows]))
      chain = float(np.mean([r["chain"] for r in rows]))
      if version == "plain":
        chain -= float(np.mean([r["chain_copula"] for r in rows]))
        out.setdefault("chain - vine", []).append(chain - vine)
        continue
      recal = float(np.mean([r["recal"] for r in rows]))
      indep = float(np.mean([r["independence"] for r in rows]))
      out.setdefault("vine", []).append(vine)
      out.setdefault("vine - recal", []).append(vine - recal)
      out.setdefault("chain - vine", []).append(chain - vine)
      out.setdefault("independence - vine", []).append(indep - vine)
    return out

  per_length = tables["table_s3a_stored_vine_mass"]
  per_length = per_length[per_length["metric"] == "kl"].set_index(
    ["backend", "context_length", "quantity", "version"]
  )
  pooled = tables["table_s3a_stored_vine_mass_pooled"]
  pooled = pooled[pooled["metric"] == "kl"].set_index(
    ["backend", "quantity", "version"]
  )
  for version in ("raw", "plain", "cv"):
    for length in (365, 730):
      for name, diffs in expected("timesfm", (length,), version).items():
        entry = per_length.loc[("timesfm", length, name, version)]
        assert entry["units"] == len(diffs) == (5 if version == "raw" else 4)
        assert entry["all_units"] == 5
        assert entry["mean"] == pytest.approx(np.mean(diffs))
        assert entry["se"] == pytest.approx(
          np.std(diffs, ddof=1) / np.sqrt(len(diffs))
        )
    for name, diffs in expected("timesfm", (365, 730), version).items():
      entry = pooled.loc[("timesfm", name, version)]
      assert entry["units"] == len(diffs) == (5 if version == "raw" else 4)
      assert entry["mean"] == pytest.approx(np.mean(diffs))
    assert np.isnan(pooled.loc[("tsicl", "chain - vine", version), "se"]) == (
      version != "raw"
    )
  assert ("timesfm", 365, "vine - recal", "plain") not in per_length.index
  thin = per_length.loc[("tsicl", 730, "vine - recal", "cv")]
  assert thin["units"] == 3
  assert np.isnan(thin["mean"])
  s3a = tables["table_s3a"].set_index(
    ["backend", "context_length", "arm", "metric"]
  )
  assert "plain_mean" not in s3a.columns
  chain = s3a.loc[("timesfm", 365, "chain", "kl")]
  assert chain["units"] == 5
  assert chain["cv_units"] == 4
  assert chain["cv_mean"] == pytest.approx(
    np.mean([values["timesfm", rep, 365]["chain"] for rep in range(1, 5)])
  )
  vine = s3a.loc[("timesfm", 730, "vine", "kl")]
  assert vine["cv_units"] == 4
  assert vine["cv_mean"] == pytest.approx(
    np.mean(expected("timesfm", (730,), "cv")["vine"])
  )
  for name, version in (
    ("chain_stored_vine_mass_cv_corrected", "cv"),
    ("chain_stored_vine_mass_corrected", "plain"),
  ):
    chain_vine = tables[name].set_index(["backend", "context_length", "metric"])
    entry = chain_vine.loc[("timesfm", 365, "kl")]
    diffs = expected("timesfm", (365,), version)["chain - vine"]
    assert entry["units"] == 4
    assert entry["mean"] == pytest.approx(np.mean(diffs))


def test_the_length_effect_pairs_each_series_two_lengths(
  tmp_path: Path,
) -> None:
  """The effect of the context length is L = 730 less L = 365 within one
  series and backend; unpaired, it would carry the spread between series,
  here ten times the effect. Each quantity -- every arm's joint
  divergence, the vine's also renormalized, and the margins' -- must give
  its mean, error, units and the number of series in which it is negative,
  the count a reader checks a mean against."""
  values = _s3_mass_cells(
    tmp_path, spiky={"timesfm": {(4, 730)}, "tsicl": set()}
  )
  table = simulation.s3_tables(collect([tmp_path]))["table_s3_length"]
  assert set(table["long_length"]) == {730}
  assert set(table["short_length"]) == {365}
  rows = table.set_index(["backend", "quantity", "version"])
  for quantity in ("chain", "vine", "recal", "independence", "margins"):
    diffs = np.array(
      [
        values["timesfm", rep, 730][quantity]
        - values["timesfm", rep, 365][quantity]
        for rep in range(5)
      ]
    )
    entry = rows.loc[("timesfm", quantity, "raw")]
    assert entry["units"] == 5
    assert entry["mean"] == pytest.approx(diffs.mean())
    assert entry["se"] == pytest.approx(diffs.std(ddof=1) / np.sqrt(5))
    assert entry["negative"] == int((diffs < 0).sum())
  corrected = [
    (
      values["timesfm", rep, 730]["vine"]
      - values["timesfm", rep, 730]["vine_copula"]
    )
    - (
      values["timesfm", rep, 365]["vine"]
      - values["timesfm", rep, 365]["vine_copula"]
    )
    for rep in range(4)
  ]
  entry = rows.loc[("timesfm", "vine", "cv")]
  assert entry["units"] == 4
  assert entry["all_units"] == 5
  assert entry["mean"] == pytest.approx(np.mean(corrected))
  assert ("timesfm", "chain", "cv") not in rows.index


def test_the_quantile_grid_compares_only_the_subsets(tmp_path: Path) -> None:
  """Table S3b compares each subset of the native levels with all of them;
  a row for the native levels themselves is a comparison with itself, zero
  by construction, and read beside the others it looks like a result."""
  for rep in range(2):
    for levels, value in (("native", 0.5), ("21", 0.6), ("9", 0.7)):
      write_cell(
        tmp_path,
        _arms(value + 0.01, value, value + 0.3, backend="tsicl"),
        setting="forecasting",
        dgp="seasonal",
        n=1460,
        backend="tsicl",
        pit_folds=5,
        context_length=365,
        native_levels=levels,
        rep=rep,
      )
  grid = simulation.s3_tables(collect([tmp_path]))["table_s3b_grid"]
  assert set(grid["native_levels"]) == {"21", "9"}
  kl = grid[(grid["metric"] == "kl") & (grid["arm"] == "vine")]
  assert kl.set_index("native_levels")["mean"].to_dict() == pytest.approx(
    {"21": 0.1, "9": 0.2}
  )


def test_one_direction_and_refit_vines_are_arms_of_their_own(
  tmp_path: Path,
) -> None:
  """The one-direction and refit-averaged vines are labeled as trainings of
  the vine (``vine-folds10-onedir``, ``vine-folds10-refit``). Read as the
  vine, a cell would hold several vines and chain - vine would pair the
  chain with each; dropped, an asked-for arm would vanish. Asked for, each
  must be its own arm beside the adopted vine and enter no chain - vine
  pair; the refit-averaged vine is corrected by its own mass, and the
  one-direction vine, a density, by none. Not asked for, each must be left
  out without refusing the cell. The refit is a rebuild's check, so it is
  read only as the one-direction table's averaged side, never as a row of
  its own."""
  arms = {
    ("chain", TABPFN): (_const(0.5), _const(0.0)),
    ("vine-folds10", TABPFN): (_const(0.2), _const(0.1)),
    ("vine-folds10-onedir", TABPFN): (_const(0.3), _const(0.2)),
    ("vine-folds10-refit", TABPFN): (_const(0.25), _const(0.15)),
    ("independence", "none"): (_const(0.9), _const(0.6)),
  }
  for rep in range(2):
    write_cell(tmp_path, arms, d=5, rep=rep)
  extra = ("vine-folds10-onedir", "vine-folds10-refit")
  asked = collect([tmp_path], arms=extra, adopt=[Adopted("vine-folds10")])
  assert asked.refused.empty
  tables = simulation.s1_tables(asked)
  figure = tables["figure_s1a"]
  kl = figure[figure["metric"] == "kl"].set_index("arm")
  assert set(kl.index) == {
    "chain",
    "vine",
    "vine-folds10-onedir",
    "independence",
  }
  assert kl.loc["vine", "mean"] == pytest.approx(0.2)
  assert kl.loc["vine-folds10-onedir", "cv_mean"] == pytest.approx(0.3)
  versus = tables["table_s1b_paper_vine_averaged"]
  cv = versus[(versus["metric"] == "kl") & (versus["version"] == "cv")]
  assert cv["mean"].tolist() == pytest.approx([0.3 - (0.25 - 0.15)])
  s1b = tables["table_s1b_stored_vine"]
  s1b = s1b[s1b["metric"] == "kl"]
  assert s1b["units"].tolist() == [2]
  assert s1b["mean"].tolist() == pytest.approx([0.3])
  plain = collect([tmp_path], adopt=[Adopted("vine-folds10")])
  assert plain.refused.empty
  assert set(plain.tables["scores"]["decomposition"]) == {
    "chain",
    "vine",
    "independence",
  }


def test_refit_vines_are_no_row_of_a_per_arm_table(tmp_path: Path) -> None:
  """A refit-averaged vine was its own row in every per-arm table, read on
  the few rebuilt cells that hold it (one replicate here, against two for
  every other arm), so a figure or table could report a rebuild's check as
  a result. It must be no row of any table with an ``arm`` column, and
  every other arm's rows must be those of the same cells read without it."""
  stored = {
    ("chain", TABPFN): (_const(0.5), _const(0.0)),
    ("vine-folds10", TABPFN): (_const(0.2), _const(0.1)),
    ("vine-folds10-onedir", TABPFN): (_const(0.3), _const(0.2)),
    ("independence", "none"): (_const(0.9), _const(0.6)),
  }
  rebuilt = {
    **stored,
    ("vine-folds10-refit", TABPFN): (_const(0.25), _const(0.15)),
  }
  for d in (5, 10):
    write_cell(tmp_path, rebuilt, d=d, rep=0)
    write_cell(tmp_path, stored, d=d, rep=1)
  adopt = [Adopted("vine-folds10")]
  onedir = ("vine-folds10-onedir",)
  with_refit = simulation.s1_tables(
    collect([tmp_path], arms=(*onedir, "vine-folds10-refit"), adopt=adopt)
  )
  without = simulation.s1_tables(collect([tmp_path], arms=onedir, adopt=adopt))
  per_arm = [
    name for name, frame in with_refit.items() if "arm" in frame.columns
  ]
  assert {"figure_s1a", "table_s1c", "table_s1c_gain", "mass"} <= set(per_arm)
  for name in per_arm:
    frame = with_refit[name]
    assert not frame["arm"].astype(str).str.endswith("-refit").any(), name
    if name.startswith(("table_s1b_paper_vine", "table_s1_paper_vine")):
      continue
    if name == "table_s1_unclipped":
      frame = frame[~frame["table"].str.startswith("table_s1b_paper_vine")]
      other = without[name]
      other = other[~other["table"].str.startswith("table_s1b_paper_vine")]
    else:
      other = without[name]
    pd.testing.assert_frame_equal(
      frame.reset_index(drop=True),
      other.reset_index(drop=True),
      check_dtype=False,
    )
  reporting = with_refit["mass_reporting"]
  assert not any("refit" in column for column in reporting.columns)


ONEDIR = "vine-folds10-onedir"
REFIT = "vine-folds10-refit"


def _onedir_arms(**values: float) -> dict[tuple[str, str], Ratios]:
  """Constant arms: label to joint divergence; copula divergences fixed.

  The chain's copula ratio is one (mass one); the vines' copula
  divergences are 0.1 (stored), 0.15 (refit) and 0.2 (one-direction).
  """
  copula = {"chain": 0.0, "vine-folds10": 0.1, REFIT: 0.15, ONEDIR: 0.2}
  out = {("independence", "none"): (_const(0.9), _const(0.6))}
  for label, value in values.items():
    name = label.replace("_", "-")
    out[(name, TABPFN)] = (_const(value), _const(copula[name]))
  return out


def _write_arms(root: Path, key: str, checks: dict[str, str]) -> None:
  """The cell's ``arms`` table, every scored arm done, refits checked."""
  folder = root / "cells" / key
  cell = pd.read_parquet(folder / "cells.parquet").iloc[0].to_dict()
  scores = pd.read_parquet(folder / "scores.parquet")
  axes = ("cell", "setting", "dgp", "d", "n", "backend", "pit_folds", "rep")
  arms = scores[["decomposition", "copula_backend"]].drop_duplicates()
  arms = arms.assign(
    **{k: cell[k] for k in axes},
    status="done",
    rebuild_check=arms["decomposition"].map(checks),
  )
  arms.to_parquet(folder / "arms.parquet", index=False)


def test_chain_less_onedir_is_shown_only_on_every_replicate(
  tmp_path: Path,
) -> None:
  """Chain less the one-direction vine is S1-b's main comparison, between
  two densities, so neither side may be corrected for mass, and an entry
  short of S1's ten replicates must not read as complete: it keeps its
  units and replicates and withholds its mean."""
  arms = _onedir_arms(chain=0.5, vine_folds10=0.2, vine_folds10_onedir=0.3)
  for rep in range(10):
    write_cell(tmp_path, arms, d=5, n=500, rep=rep)
    if rep < 9:
      write_cell(tmp_path, arms, d=5, n=2000, rep=rep)
  collected = collect(
    [tmp_path], arms=(ONEDIR,), adopt=[Adopted("vine-folds10")]
  )
  tables = simulation.s1_tables(collected)
  table = tables["table_s1b_paper_vine"]
  rows = table[table["metric"] == "kl"].set_index("n")
  assert set(rows["arm"]) == {ONEDIR}
  assert rows.loc[500, "units"] == 10
  assert bool(rows.loc[500, "complete"])
  assert rows.loc[500, "reps"] == "0-9"
  assert rows.loc[500, "mean"] == pytest.approx(0.5 - 0.3)
  assert rows.loc[2000, "units"] == 9
  assert rows.loc[2000, "reps"] == "0-8"
  assert not bool(rows.loc[2000, "complete"])
  assert np.isnan(rows.loc[2000, "mean"])
  copula = table[table["metric"] == "copula_kl"].set_index("n")
  assert copula.loc[500, "mean"] == pytest.approx(0.0 - 0.2)


def test_an_entry_is_complete_on_exactly_the_replicates_asked_for(
  tmp_path: Path,
) -> None:
  """An entry on more replicates than asked for is another comparison than
  the one asked for, as one on fewer is, so neither may show a mean; a d
  that ``--reps`` does not name keeps S1's 0-9. The check without the
  clipped points repeats these tables and must follow the same rule."""
  arms = _onedir_arms(chain=0.5, vine_folds10=0.2, vine_folds10_onedir=0.3)
  for d, reps in ((5, range(10)), (20, range(5, 10))):
    for rep in reps:
      write_cell(tmp_path, arms, d=d, rep=rep, points=_clip_points(1))
  collected = collect(
    [tmp_path], arms=(ONEDIR,), adopt=[Adopted("vine-folds10")]
  )
  late = range(5, 10)
  cases: tuple[tuple[dict[int | None, range] | None, set[int]], ...] = (
    (None, {5}),
    ({20: late}, {5, 20}),
    ({None: range(10), 20: late}, {5, 20}),
    ({20: range(5, 9)}, {5}),
    ({20: range(4, 10)}, {5}),
    ({None: late}, {20}),
  )
  for asked, whole in cases:
    tables = simulation.s1_tables(collected, reps=asked)
    unclipped = tables["table_s1_unclipped"]
    for name in ("table_s1b_paper_vine", "chain_vine", "chain_vine_densities"):
      for table in (tables[name], unclipped[unclipped["table"] == name]):
        assert set(table["d"]) == {5, 20}
        complete = table["complete"].astype(bool)
        assert set(table.loc[complete, "d"]) == whole, (name, asked)
        assert table.loc[complete, "mean"].notna().all()
        assert table.loc[~complete, ["mean", "se"]].isna().all(axis=None)


def test_onedir_reads_against_the_rebuilds_averaged_vine(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """A rebuilt cell holds the stored averaged vine beside the rebuild's;
  its one-direction vine comes from the rebuild, so it must be compared
  with the rebuild's averaged vine, never the stored one, here far off. A
  refit that failed its rebuild check must be left out, warned about and
  counted rather than read, or replaced by the stored vine. Corrected, the
  averaged vine is renormalized by its control-variate mass and the
  one-direction vine is not."""
  fresh = write_cell(
    tmp_path,
    _onedir_arms(chain=0.5, vine_folds10=0.2, vine_folds10_onedir=0.3),
    rep=0,
  )
  _write_arms(tmp_path, fresh, {})
  rebuilt = _onedir_arms(
    chain=0.5,
    vine_folds10=9.0,
    vine_folds10_refit=0.25,
    vine_folds10_onedir=0.3,
  )
  for rep, check in ((1, "pass"), (2, "fail")):
    key = write_cell(tmp_path, rebuilt, rep=rep)
    _write_arms(tmp_path, key, {REFIT: check, ONEDIR: check})
  collected = collect(
    [tmp_path], arms=(ONEDIR, REFIT), adopt=[Adopted("vine-folds10")]
  )
  with caplog.at_level("WARNING"):
    tables = simulation.s1_tables(collected)
  assert "failed their rebuild check" in caplog.text
  onedir = tables["table_s1b_paper_vine"]
  onedir = onedir[onedir["metric"] == "kl"].iloc[0]
  assert onedir["units"] == 2
  assert onedir["refit_failed"] == 1
  table = tables["table_s1b_paper_vine_averaged"]
  rows = table[table["metric"] == "kl"].set_index("version")
  raw = rows.loc["raw"]
  assert raw["units"] == 2
  assert raw["mean"] == pytest.approx(np.mean([0.3 - 0.2, 0.3 - 0.25]))
  assert raw["rebuilt"] == 1
  assert raw["refit_failed"] == 1
  cv = rows.loc["cv"]
  assert cv["units"] == cv["all_units"] == 2
  assert cv["mean"] == pytest.approx(np.mean([0.3 - 0.1, 0.3 - 0.1]))


def _onedir_cv_cell(
  root: Path, dgp: str, n: int, rep: int, onedir: float, *, passes: bool
) -> None:
  """A d = 5 cell whose averaged vine's mass passes the ESS rule or not.

  The averaged vine's joint divergence is 0.2 and, where its mass passes,
  its log mass -0.1, so its corrected divergence is 0.1; where it fails,
  one of 32 test points carries the whole ratio and no mass is reported.
  The one-direction vine's copula divergence is 0.2.
  """
  m = 32
  vine_copula = _const(0.1, m=m)
  if not passes:
    vine_copula = np.zeros((1, m))
    vine_copula[0, 0] = 30.0
  arms = {
    ("independence", "none"): (_const(0.9, m=m), _const(0.6, m=m)),
    ("chain", TABPFN): (_const(0.5, m=m), _const(0.0, m=m)),
    ("vine-folds10", TABPFN): (_const(0.2, m=m), vine_copula),
    (ONEDIR, TABPFN): (_const(onedir, m=m), _const(0.2, m=m)),
  }
  write_cell(root, arms, dgp=dgp, d=5, n=n, rep=rep)


def test_onedir_less_corrected_vine_pools_the_passing_entries(
  tmp_path: Path,
) -> None:
  """S1's choice of estimator reads the one-direction vine less the
  CV-corrected averaged vine, pooled by backend and d. An entry failing the
  mass rule must not enter the pool, a replicate must average only the n
  that pass, the DGPs' errors must combine as independent, and a DGP with
  no passing entry must be named rather than silently pooled as zero or
  dropped; the copula's version, at the true PITs, comes alike."""
  for rep in range(5):
    # vine: n = 500 passes on every replicate, n = 2000 on four of five.
    _onedir_cv_cell(tmp_path, "vine", 500, rep, 0.3 + 0.01 * rep, passes=True)
    _onedir_cv_cell(
      tmp_path, "vine", 2000, rep, 0.32 + 0.01 * rep, passes=rep < 4
    )
    # mixture: three of five replicates pass at either n, below 80 %.
    for n in (500, 2000):
      _onedir_cv_cell(tmp_path, "mixture", n, rep, 0.3, passes=rep < 3)
    _onedir_cv_cell(tmp_path, "nsvine", 500, rep, 0.2 + 0.01 * rep, passes=True)
  collected = collect(
    [tmp_path], arms=(ONEDIR,), adopt=[Adopted("vine-folds10")]
  )
  tables = simulation.s1_tables(collected)
  entries = tables["table_s1_paper_vine_averaged_cv"]
  entries = entries[entries["metric"] == "kl"].set_index(["dgp", "n"])
  assert entries.loc[("vine", 2000), "units"] == 4
  assert entries.loc[("vine", 2000), "all_units"] == 5
  assert bool(entries.loc[("vine", 2000), "passes"])
  assert entries.loc[("vine", 2000), "mean"] == pytest.approx(0.235)
  assert entries.loc[("mixture", 500), "units"] == 3
  assert not bool(entries.loc[("mixture", 500), "passes"])
  assert np.isnan(entries.loc[("mixture", 500), "mean"])
  pooled = tables["table_s1_paper_vine_averaged_cv_pooled"]
  kl = pooled[pooled["metric"] == "kl"].set_index("dgp")
  assert set(kl.index) == {"vine", "nsvine", "all"}
  vine = np.array([0.21, 0.22, 0.23, 0.24, 0.24])
  nsvine = np.array([0.10, 0.11, 0.12, 0.13, 0.14])
  assert kl.loc["vine", "ns"] == "500,2000"
  assert kl.loc["vine", "reps"] == 5
  assert kl.loc["vine", "mean"] == pytest.approx(vine.mean())
  se_vine = vine.std(ddof=1) / np.sqrt(5)
  se_nsvine = nsvine.std(ddof=1) / np.sqrt(5)
  assert kl.loc["vine", "se"] == pytest.approx(se_vine)
  everything = kl.loc["all"]
  assert everything["mean"] == pytest.approx((vine.mean() + nsvine.mean()) / 2)
  assert everything["se"] == pytest.approx(
    np.sqrt(se_vine**2 + se_nsvine**2) / 2
  )
  assert everything["dgps"] == "nsvine,vine"
  assert everything["dgps_left_out"] == "mixture"
  copula = pooled[(pooled["metric"] == "copula_kl") & (pooled["dgp"] == "all")]
  assert copula["mean"].to_numpy() == pytest.approx([0.2])


def _rebuilt_reps(root: Path, failing: int) -> str:
  """Ten replicates at d = 3, each rebuilt; one refit fails its check.

  Returns the failing cell's key.
  """
  arms = _onedir_arms(
    chain=0.5,
    vine_folds10=9.0,
    vine_folds10_refit=0.25,
    vine_folds10_onedir=0.3,
  )
  failed = ""
  for rep in range(10):
    key = write_cell(root, arms, rep=rep)
    check = "fail" if rep == failing else "pass"
    _write_arms(root, key, {REFIT: check, ONEDIR: check})
    if rep == failing:
      failed = key
  return failed


def test_a_failed_refit_leaves_chain_less_onedir_incomplete(
  tmp_path: Path,
) -> None:
  """A refit that failed its rebuild check leaves its one-direction vine,
  read off the same rebuild, in doubt, so the cell must leave chain -
  onedir too: the entry falls short of ten replicates, its mean stays
  blank, and ``refit_failed`` says why, rather than a complete-looking mean
  over nine."""
  _rebuilt_reps(tmp_path, failing=4)
  collected = collect(
    [tmp_path], arms=(ONEDIR, REFIT), adopt=[Adopted("vine-folds10")]
  )
  tables = simulation.s1_tables(collected)
  for name in ("table_s1b_paper_vine", "table_s1b_paper_vine_averaged"):
    table = tables[name]
    row = table[table["metric"] == "kl"].iloc[0]
    assert row["units"] == 9
    assert row["refit_failed"] == 1
  onedir = tables["table_s1b_paper_vine"]
  row = onedir[onedir["metric"] == "kl"].iloc[0]
  assert row["reps"] == "0-3,5-9"
  assert not bool(row["complete"])
  assert np.isnan(row["mean"])


def test_an_accepted_refit_enters_both_tables_and_the_manifest(
  tmp_path: Path,
) -> None:
  """Reading a failed refit must be a decision on one named cell, never a
  default, and on record: accepted, the cell enters both one-direction
  tables and the manifest lists its key; a stray key is no error but must
  not accept anything else; A1, which rebuilds nothing, refuses it."""
  runs = tmp_path / "runs"
  failed = _rebuilt_reps(runs, failing=4)
  out = tmp_path / "summary"
  argv = [
    "s1",
    "--in",
    str(runs),
    "--out",
    str(out),
    "--include-incomplete-d",
    "--adopt",
    "vine-folds10",
    "--arm",
    ONEDIR,
    "--arm",
    REFIT,
  ]
  assert cli.main([*argv, "--accept-refit", failed]) == 0
  onedir = pd.read_csv(out / "table_s1b_paper_vine.csv")
  row = onedir[onedir["metric"] == "kl"].iloc[0]
  assert row["units"] == 10
  assert bool(row["complete"])
  assert row["refit_failed"] == 0
  assert row["mean"] == pytest.approx(0.5 - 0.3)
  versus = pd.read_csv(out / "table_s1b_paper_vine_averaged.csv")
  raw = versus[(versus["metric"] == "kl") & (versus["version"] == "raw")]
  assert raw["units"].tolist() == [10]
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest["accept_refit"] == [failed]
  other = tmp_path / "other"
  argv[argv.index(str(out))] = str(other)
  assert cli.main([*argv, "--accept-refit", "no-such-cell"]) == 0
  onedir = pd.read_csv(other / "table_s1b_paper_vine.csv")
  assert onedir.loc[onedir["metric"] == "kl", "units"].tolist() == [9]
  with pytest.raises(SystemExit):
    cli.main(
      [
        "a1",
        "--in",
        str(runs),
        "--out",
        str(tmp_path / "a1"),
        "--accept-refit",
        failed,
      ]
    )


def _commit_arms(
  root: Path, key: str, commit: str, added: dict[str, str] | None = None
) -> None:
  """The cell's ``arms`` table: every arm done at ``commit``, except those
  in ``added``, added later at the commit they map to."""
  added = added or {}
  folder = root / "cells" / key
  cell = pd.read_parquet(folder / "cells.parquet").iloc[0].to_dict()
  scores = pd.read_parquet(folder / "scores.parquet")
  axes = ("cell", "setting", "dgp", "d", "n", "backend", "pit_folds", "rep")
  arms = scores[["decomposition", "copula_backend"]].drop_duplicates()
  labels = arms["decomposition"]
  arms = arms.assign(
    **{k: cell[k] for k in axes},
    status="done",
    added=labels.isin(list(added)),
    commit=labels.map(added).fillna(commit),
  )
  arms.to_parquet(folder / "arms.parquet", index=False)


def test_the_manifest_lists_the_commits_behind_each_backend_d_and_n(
  tmp_path: Path,
) -> None:
  """TabICL's S1 cells at d = 10 come from two commits of one signature,
  which the summary reads alike, by key. Unrecorded, a table mixing them
  would read as one run; refused, the study could not be summarized. Every
  backend x d x n must list the commits that computed its cells and those
  that added arms, with cell counts, in the manifest and a table."""
  runs = tmp_path / "runs"
  arms = {
    **_arms(0.5, 0.2, 0.9, backend="tabicl"),
    ("recal", "tabicl"): (_const(0.7), _const(0.3)),
  }
  for rep in range(3):
    for n, commit in ((1000, "ae70f98"), (500, "d5d48f8")):
      if n == 500 and rep == 2:
        commit = "ae70f98"
      key = write_cell(runs, arms, backend="tabicl", d=10, n=n, rep=rep)
      _commit_arms(runs, key, commit, {"recal": "e419b68"} if rep else None)
  out = tmp_path / "summary"
  argv = ["s1", "--in", str(runs), "--out", str(out), "--include-incomplete-d"]
  assert cli.main(argv) == 0
  table = pd.read_csv(out / "cell_commits.csv")
  rows = table.set_index(["n", "source", "commit"])["cells"]
  assert rows.to_dict() == {
    (500, "cell", "ae70f98"): 1,
    (500, "cell", "d5d48f8"): 2,
    (500, "added", "e419b68"): 2,
    (1000, "cell", "ae70f98"): 3,
    (1000, "added", "e419b68"): 2,
  }
  manifest = json.loads((out / "manifest.json").read_text())
  groups = {entry["n"]: entry for entry in manifest["commits"]}
  assert groups[500]["backend"] == "tabicl"
  assert groups[500]["d"] == 10
  assert groups[500]["cell"] == {"ae70f98": 1, "d5d48f8": 2}
  assert groups[500]["added"] == {"e419b68": 2}
  assert groups[1000]["cell"] == {"ae70f98": 3}
  figure = pd.read_csv(out / "figure_s1a.csv")
  units = figure[(figure["metric"] == "kl") & (figure["arm"] == "vine")]
  assert units.set_index("n")["units"].to_dict() == {500: 3, 1000: 3}


def test_cell_commits_lists_an_adopted_training_by_its_stored_label(
  tmp_path: Path,
) -> None:
  """The summary reads an adopted training under its decomposition's name.
  Listed that way, a commit that added ``vine-folds10`` to a cell would read
  as the commit of the study's own vine, which the cell may never have
  computed, and the TLL vine, stored as ``vine``, would merge with it. Each
  commit must list the labels its cells store."""
  arms = {
    ("chain", TABPFN): (_const(0.3), _const(0.1)),
    ("vine-folds10", TABPFN): (_const(0.2), _const(0.1)),
    ("vine", "tll"): (_const(0.7), _const(0.3)),
    ("independence", "none"): (_const(0.9), _const(0.4)),
  }
  key = write_cell(tmp_path, arms, d=5, n=1000, rep=0)
  _commit_arms(tmp_path, key, "ae70f98", {"vine-folds10": "a763113"})
  collected = collect([tmp_path], adopt=[Adopted("vine-folds10")])
  table = cell_commits(collected).set_index(["source", "commit"])["arms"]
  assert table.to_dict() == {
    ("added", "a763113"): "vine-folds10",
    ("cell", "ae70f98"): "chain,independence,vine",
  }


def _clipped_cell(
  root: Path,
  rep: int,
  rng: np.random.Generator,
  clipped: int,
  *,
  arms: dict[tuple[str, str], Ratios] | None = None,
  dgp: str = "vine",
) -> tuple[str, dict[tuple[str, str], Ratios], np.ndarray]:
  """A cell whose test point ``clipped`` has a fitted transform at 1e-8.

  One other point sits at 2e-6, just inside the clamp, and stays. Returns
  the key, the arms (S1's five unless given) and the mask of the points
  kept.
  """
  if arms is None:
    arms = {
      ("chain", TABPFN): (_noisy(rng, 0.3, m=M, sd=0.2), _noisy(rng, 0.0, m=M)),
      ("vine", TABPFN): (_noisy(rng, 0.2, m=M, sd=0.2), _noisy(rng, 0.1, m=M)),
      ("vine-onedir", TABPFN): (
        _noisy(rng, 0.25, m=M, sd=0.2),
        _noisy(rng, 0.0, m=M),
      ),
      ("constant", "vine"): (
        _noisy(rng, 0.35, m=M, sd=0.2),
        _noisy(rng, 0.05, m=M),
      ),
      ("independence", "none"): (
        _noisy(rng, 0.6, m=M, sd=0.2),
        _noisy(rng, 0.4, m=M),
      ),
    }
  u = np.full((M, 3), 0.5)
  u[clipped, rep % 3] = 1e-8 if rep % 2 == 0 else 1.0 - 1e-8
  u[(clipped + 1) % M, 0] = 2e-6
  points = {f"u_{j}": u[:, j] for j in range(3)}
  key = write_cell(root, arms, rep=rep, points=points, dgp=dgp)
  kept = np.ones(M, dtype=bool)
  kept[clipped] = False
  return key, arms, kept


def _trimmed(ratios: np.ndarray, kept: np.ndarray) -> float:
  """The joint divergence of a full mixture over the points kept."""
  top = ratios.max(axis=0)
  mixture = top + np.log(np.exp(ratios - top).mean(axis=0))
  return float(-mixture[kept].mean())


def test_s1_repeats_every_joint_comparison_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """The sensitivity check must drop a cell's clipped test points -- a
  fitted transform outside [1e-6, 1 - 1e-6] in any coordinate -- for every
  arm of the cell alike, chain, vines and constant copulas, so that each
  comparison stays paired on one design; dropping each arm's own points,
  or none, or reading the copula divergence at the true transforms, would
  give another number. The main tables must keep every point, and the
  clip share must count the fitted points and, where the arms rows count
  them, the true ones."""
  rng = np.random.default_rng(11)
  cells = [_clipped_cell(tmp_path, rep, rng, clipped=rep + 2) for rep in (0, 1)]
  key0 = cells[0][0]
  arms_table = pd.DataFrame(
    {
      "cell": key0,
      "decomposition": ["constant", "chain"],
      "copula_backend": ["vine", TABPFN],
      "status": "done",
      "clipped_fitted": [1, None],
      "clipped_true": [3, None],
    }
  )
  arms_table.to_parquet(tmp_path / "cells" / key0 / "arms.parquet")
  read = collect([tmp_path], arms=["vine-onedir", "constant"])
  tables = simulation.s1_tables(read)
  unclipped = tables["table_s1_unclipped"]
  assert set(unclipped["metric"]) == {"kl"}
  expected = {
    name: np.mean([_trimmed(arms[arm][0], kept) for _, arms, kept in cells])
    for name, arm in (
      ("chain", ("chain", TABPFN)),
      ("vine", ("vine", TABPFN)),
      ("constant", ("constant", "vine")),
      ("onedir", ("vine-onedir", TABPFN)),
    )
  }
  s1b = unclipped[unclipped["table"] == "table_s1b_stored_vine"]
  assert s1b["mean"].iloc[0] == pytest.approx(
    expected["chain"] - expected["vine"]
  )
  main = tables["table_s1b_stored_vine"].set_index("metric")
  every = np.ones(M, dtype=bool)
  full = np.mean(
    [
      _trimmed(arms[("chain", TABPFN)][0], every)
      - _trimmed(arms[("vine", TABPFN)][0], every)
      for _, arms, _ in cells
    ]
  )
  assert main.loc["kl", "mean"] == pytest.approx(full)
  assert main.loc["kl", "mean"] != pytest.approx(s1b["mean"].iloc[0])
  s1c = unclipped[
    (unclipped["table"] == "table_s1c")
    & (unclipped["dgp"] == "all")
    & (unclipped["arm"] == "constant-vine")
  ]
  assert s1c["mean"].iloc[0] == pytest.approx(
    expected["constant"] - expected["onedir"]
  )
  onedir = unclipped[
    (unclipped["table"] == "table_s1b_paper_vine_averaged")
    & (unclipped["version"] == "raw")
  ]
  assert onedir["mean"].iloc[0] == pytest.approx(
    expected["onedir"] - expected["vine"]
  )
  # A mass is the density's, so the corrected rows add the same log masses
  # to the trimmed divergences as the main table adds to the full ones.
  units = tables["mass_units"]
  mixture = units[units["member"] == "mixture"].set_index(["cell", "arm"])
  log_gap = np.mean(
    [
      np.log(mixture.loc[(c[0], "chain"), "mass"])
      - np.log(mixture.loc[(c[0], "vine"), "mass"])
      for c in cells
    ]
  )
  corrected = unclipped[
    unclipped["table"] == "table_s1b_stored_vine_mass_corrected"
  ]
  assert corrected["mean"].iloc[0] == pytest.approx(
    expected["chain"] - expected["vine"] + log_gap
  )
  share = tables["s1_clip_share"].iloc[0]
  assert (share["cells"], share["points"]) == (2, 2 * M)
  assert share["clipped_fitted"] == 2
  assert share["share_fitted"] == pytest.approx(1 / M)
  assert (share["true_cells"], share["clipped_true"]) == (1, 3)
  assert share["share_true"] == pytest.approx(3 / M)


def test_s1_pools_the_vines_differences_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """Each version less the paper's vine must be paired in a cell on the
  points kept, averaged over a replicate's processes, and judged on the
  replicates: read with the clamped points, or judged on the cells as if
  they were units, it would support another verdict than the one cited. An
  entry without the paper's vine must stay blank and say so, not be read
  against another vine."""
  rng = np.random.default_rng(3)
  reps, dgps = range(3), ("vine", "mixture")
  cells = {
    (rep, dgp): _clipped_cell(tmp_path, rep, rng, clipped=rep + 2, dgp=dgp)
    for rep in reps
    for dgp in dgps
  }
  rest = {
    label: ratios
    for label, ratios in cells[0, "vine"][1].items()
    if label[0] in ("chain", "vine")
  }
  write_cell(tmp_path, rest, d=10, points=_clip_points(1))
  tables = simulation.s1_tables(
    collect([tmp_path], arms=["vine-onedir", "constant"])
  )
  unclipped = tables["table_s1_unclipped"]
  rows = unclipped[unclipped["table"] == "table_s1_vines"]
  assert set(rows["metric"]) == {"kl"}
  assert "onedir" not in set(rows["vine_version"])
  held = rows[rows["d"] != 10].set_index("vine_version")
  for version, arm in (("chain", "chain"), ("averaged", "vine")):
    gaps = [
      np.mean(
        [
          _trimmed(arms[arm, TABPFN][0], kept)
          - _trimmed(arms["vine-onedir", TABPFN][0], kept)
          for _, arms, kept in (cells[rep, dgp] for dgp in dgps)
        ]
      )
      for rep in reps
    ]
    row = held.loc[version]
    se = np.std(gaps, ddof=1) / np.sqrt(3)
    assert (row["units"], row["cells"]) == (3, 6)
    assert (row["mean"], row["se"]) == pytest.approx((np.mean(gaps), se))
    # The 0.975 quantile of Student's t on two degrees of freedom.
    assert row["clear"] == (abs(np.mean(gaps)) > 4.302652729911275 * se)
  main = tables["table_s1_vines"]
  main = main[(main["d"] != 10) & (main["metric"] == "kl")]
  every = main.set_index("vine_version").loc["chain", "diff_mean"]
  assert every != pytest.approx(held.loc["chain", "mean"])
  ten = rows[rows["d"] == 10].set_index("vine_version")
  assert ten.loc["chain", "note"] == simulation.NO_PAPER_VINE
  assert ten["mean"].isna().all()
  assert (ten["units"] == 0).all()
  assert not ten["clear"].any()


def test_s2_repeats_its_comparisons_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """S2's arms are read against the TLL vine on the same transforms; its
  sensitivity check must pair them on the points kept in the cell, and a
  study without the transforms in its points tables must get an empty
  check rather than the full-design numbers under the check's name."""
  rng = np.random.default_rng(5)
  cells = []
  for rep in (0, 1):
    arms = {
      ("chain", TABPFN): (_noisy(rng, 0.3, m=M, sd=0.2), _noisy(rng, 0.0, m=M)),
      ("vine", TABPFN): (_noisy(rng, 0.2, m=M, sd=0.2), _noisy(rng, 0.1, m=M)),
      ("constant", "tll-vine"): (
        _noisy(rng, 0.4, m=M, sd=0.2),
        _noisy(rng, 0.1, m=M),
      ),
    }
    cells.append(
      _clipped_cell(tmp_path, rep, rng, clipped=5 - rep, arms=arms, dgp="gauss")
    )
  tables = simulation.s2_tables(collect([tmp_path], arms=["constant"]))
  unclipped = tables["table_s2_unclipped"]
  rows = unclipped[
    (unclipped["table"] == "table_s2") & (unclipped["arm"] == "chain")
  ]
  expected = np.mean(
    [
      _trimmed(c[1][("chain", TABPFN)][0], c[2])
      - _trimmed(c[1][("constant", "tll-vine")][0], c[2])
      for c in cells
    ]
  )
  assert rows["diff_mean"].iloc[0] == pytest.approx(expected)
  assert "chain_stored_vine" in set(unclipped["table"])
  assert tables["s2_clip_share"]["clipped_fitted"].tolist() == [2]
  bare = tmp_path / "bare"
  write_cell(bare, cells[0][1], dgp="gauss")
  tables = simulation.s2_tables(collect([bare], arms=["constant"]))
  assert tables["table_s2_unclipped"].empty
  assert tables["s2_clip_share"].empty


def test_a_constant_copula_is_a_density_and_no_mass_is_estimated(
  tmp_path: Path,
) -> None:
  """A constant copula integrates to one; estimating its mass from the test
  points would move its divergence by sampling noise, or drop it where the
  estimate fails the ESS rule or has no control. Every corrected table must
  read it as scored, on every replicate, and the mass table must not list
  it. Its constant pass also flags the clipped points, and the sensitivity
  check must read those flags where the points table has no transforms."""
  arms = {
    ("chain", TABPFN): (_const(0.3), _const(0.0)),
    ("vine", TABPFN): (_const(0.2), _const(0.25)),
    ("constant", "vine"): (_const(0.4), _const(0.3)),
    ("independence", "none"): (_const(0.6), _const(0.4)),
  }
  key = write_cell(tmp_path, arms)
  folder = tmp_path / "cells" / key
  pointwise = pd.read_parquet(folder / "pointwise.parquet")
  clipped = pointwise["test_index"] == 0
  pointwise["clipped"] = pd.array(
    clipped.where(pointwise["decomposition"] == "constant"), dtype="boolean"
  )
  pointwise.loc[pointwise["decomposition"] == "chain", "log_ratio"] = np.where(
    clipped[pointwise["decomposition"] == "chain"], -5.0, -0.3
  )
  pointwise.to_parquet(folder / "pointwise.parquet", index=False)
  tables = simulation.s1_tables(collect([tmp_path], arms=["constant"]))
  figure = tables["figure_s1a"].set_index(["arm", "metric"])
  constant = figure.loc[("constant-vine", "kl")]
  assert constant["cv_mean"] == pytest.approx(constant["mean"])
  assert constant["cv_units"] == 1
  assert "constant-vine" not in set(tables["mass"]["arm"])
  unclipped = tables["table_s1_unclipped"]
  s1b = unclipped[
    (unclipped["table"] == "table_s1b_stored_vine")
    & (unclipped["metric"] == "kl")
  ]
  # Point 0 is dropped by the flags, so the chain's outlier there is too.
  assert s1b["mean"].iloc[0] == pytest.approx(0.3 - 0.2)


def _spiked(value: float, at: int, spike: float = 5.0) -> np.ndarray:
  """Log ratios of divergence ``value`` at every test point but ``at``."""
  ratios = _const(value)
  ratios[0, at] = -spike
  return ratios


def _clip_points(at: int) -> dict[str, np.ndarray]:
  """Fitted transforms with test point ``at`` outside the clamp."""
  u = np.full((M, 3), 0.5)
  u[at, 0] = 1e-8
  return {f"u_{j}": u[:, j] for j in range(3)}


def test_table_s1d_reads_each_constant_copula_against_the_read_vines(
  tmp_path: Path,
) -> None:
  """Table S1-d is each constant copula less the chain and less the
  one-direction vine, paired within a replicate on the same margins. The
  one-direction vine must be that of the training read as the vine at
  each d: a cell at d = 20 that also holds the 10-fold one-direction vine
  would otherwise pair twice or with the wrong vine. Table S1-c's
  reference must move to the one-direction vine with TabPFN as the plan
  fixes for S1, not stay on the averaged vine."""
  for rep in range(3):
    for d, label in ((5, "vine-folds10"), (20, "vine-folds20")):
      arms = {
        ("chain", TABPFN): (_const(0.3), _const(0.1)),
        (label, TABPFN): (_const(0.2), _const(0.05)),
        (f"{label}-onedir", TABPFN): (_const(0.25), _const(0.08)),
        ("constant", "vine"): (_const(0.35 + 0.01 * rep), _const(0.2)),
        ("constant", "gaussian"): (_const(0.4), _const(0.25)),
        ("independence", "none"): (_const(0.6), _const(0.4)),
      }
      if d == 20:
        arms[("vine-folds10-onedir", TABPFN)] = (_const(9.0), _const(9.0))
      write_cell(tmp_path, arms, d=d, rep=rep)
  read = collect(
    [tmp_path],
    arms=["vine-folds10-onedir", "vine-folds20-onedir", "constant"],
    adopt=[Adopted("vine-folds10"), Adopted("vine-folds20", d=20)],
  )
  tables = simulation.s1_tables(read)
  s1d = tables["table_s1d"]
  kl = s1d[s1d["metric"] == "kl"].set_index(["d", "arm", "versus"])
  assert {"chain", "onedir"} <= set(s1d["versus"])
  row = kl.loc[(5, "constant-vine", "onedir")]
  assert row["versus_arm"] == "vine-folds10-onedir"
  assert row["units"] == 3
  assert row["mean"] == pytest.approx(0.36 - 0.25)
  assert row["se"] == pytest.approx(0.01 / np.sqrt(3))
  assert bool(row["beyond_2se"])
  far = kl.loc[(20, "constant-vine", "onedir")]
  assert far["versus_arm"] == "vine-folds20-onedir"
  assert far["mean"] == pytest.approx(0.36 - 0.25)
  assert kl.loc[(5, "constant-gaussian", "chain"), "mean"] == pytest.approx(0.1)
  s1c = tables["table_s1c"]
  chain = s1c[
    (s1c["dgp"] == "all")
    & (s1c["arm"] == "chain")
    & (s1c["metric"] == "kl")
    & (s1c["reference"] == "onedir")
  ].set_index("d")
  assert chain.loc[5, "mean"] == pytest.approx(0.3 - 0.25)
  assert chain.loc[20, "mean"] == pytest.approx(0.3 - 0.25)


def _cv_vine(tables: dict[str, pd.DataFrame]) -> pd.Series:
  """Each cell's averaged vine on its control-variate-renormalized density."""
  units = tables["mass_units"]
  vine = units[
    (units["member"] == "mixture")
    & (units["arm"] == "vine")
    & units["cv_estimable"].astype(bool)
  ]
  return pd.Series(
    vine["mass_cv"].to_numpy(dtype=float), index=vine["cell"].to_numpy()
  )


def test_s1d_sets_s1_beside_s2_with_combined_errors(tmp_path: Path) -> None:
  """S2 is the control of Table S1-d at d = 5: S1's difference less S2's,
  with the two errors combined as independent, since the studies are not
  paired. S2 holds no one-direction vine yet, so the vine is compared on
  the one basis both studies hold, the averaged vine renormalized by its
  control-variate mass; setting S1's one-direction vine against S2's
  averaged vine would mix two estimators into the control, and reading the
  averaged vine raw would leave its mass in the difference. The check
  without the clipped points must repeat S2's differences and the control
  on the points kept in each cell."""
  rng = np.random.default_rng(3)
  s1_dir, s2_dir = tmp_path / "s1", tmp_path / "s2"
  levels = {"s1": [0.35, 0.37, 0.4], "s2": [0.3, 0.33, 0.31]}
  cells: dict[str, list[tuple[str, dict[tuple[str, str], Ratios]]]] = {
    "s1": [],
    "s2": [],
  }
  for study, root, at in (("s1", s1_dir, 1), ("s2", s2_dir, 2)):
    for rep in range(3):
      arms = {
        ("chain", TABPFN): (_const(0.3), _noisy(rng, 0.0, m=M, sd=0.05)),
        ("vine", TABPFN): (_const(0.2), _noisy(rng, 0.05, m=M, sd=0.05)),
        ("constant", "vine"): (_spiked(levels[study][rep], at), _const(0.2)),
        ("independence", "none"): (_const(0.6), _const(0.4)),
      }
      if study == "s1":
        arms[("vine-onedir", TABPFN)] = (_const(0.25), _const(0.08))
      key = write_cell(
        root,
        arms,
        setting="iid" if study == "s1" else "unconditional",
        d=5,
        rep=rep,
        points=_clip_points(at),
      )
      cells[study].append((key, arms))
  s2 = simulation.s2_tables(collect([s2_dir], arms=["constant"]))
  s2_constant = s2["table_s2_constant"]
  assert set(s2_constant["versus"]) == {"chain", "averaged_cv"}
  s1 = simulation.s1_tables(
    collect([s1_dir], arms=["vine-onedir", "constant"]), s2=s2
  )
  every = np.ones(M, dtype=bool)
  diffs = {}
  for study, tables in (("s1", s1), ("s2", s2)):
    masses = _cv_vine(tables)
    diffs[study] = np.array(
      [
        _trimmed(arms[("constant", "vine")][0], every)
        - (0.2 + np.log(masses[key]))
        for key, arms in cells[study]
      ]
    )
  s1d = s1["table_s1d"]
  s1d = s1d[s1d["metric"] == "kl"].set_index("versus")
  assert set(s1d.index) == {"chain", "onedir", "averaged_cv"}
  assert s1d.loc["averaged_cv", "versus_arm"] == "vine"
  assert s1d.loc["averaged_cv", "mean"] == pytest.approx(diffs["s1"].mean())
  control = s1["table_s1d_s2"]
  control = control[control["metric"] == "kl"]
  assert set(zip(control["s1_versus"], control["s2_versus"], strict=True)) == {
    ("chain", "chain"),
    ("averaged_cv", "averaged_cv"),
  }
  row = control.set_index("s1_versus").loc["averaged_cv"]
  assert row["mean"] == pytest.approx(diffs["s1"].mean() - diffs["s2"].mean())
  assert row["se"] == pytest.approx(
    np.sqrt(diffs["s1"].var(ddof=1) / 3 + diffs["s2"].var(ddof=1) / 3)
  )
  assert row["beyond_2se"] == (abs(row["mean"]) > 2 * row["se"])
  unclipped = s1["table_s1_unclipped"]
  trimmed = unclipped[
    (unclipped["table"] == "table_s1d_s2") & (unclipped["s1_versus"] == "chain")
  ]
  # Without the spiked points, each constant copula is at its level.
  expected = np.mean(levels["s1"]) - np.mean(levels["s2"])
  assert trimmed["mean"].iloc[0] == pytest.approx(expected)
  s2_trimmed = s2["table_s2_unclipped"]
  s2_trimmed = s2_trimmed[
    (s2_trimmed["table"] == "table_s2_constant")
    & (s2_trimmed["versus"] == "chain")
  ]
  assert s2_trimmed["mean"].iloc[0] == pytest.approx(
    np.mean(levels["s2"]) - 0.3
  )


def test_the_vine_control_is_repeated_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """The check without the clipped points repeats every control. S2's
  committed summary of 2026-12-28 has rows under ``chain_vine`` that read
  the stored averaged vine; taken for the paper's, they would set two
  vines against each other. The control must read the rows that name their
  vine, and have none where S2's summary has none of them."""
  arms = {
    ("vine", TABPFN): (_const(0.9), _const(0.9)),
    ("vine-onedir", TABPFN): (_const(0.25), _const(0.08)),
    ("constant", "vine"): (_const(0.4), _const(0.2)),
  }
  tables = {}
  for study, setting, chain in (("s2", "unconditional", 0.3), ("s1", "iid", 1)):
    for rep in range(2):
      write_cell(
        tmp_path / study,
        {**arms, ("chain", TABPFN): (_spiked(chain, 1), _const(0.1))},
        setting=setting,
        d=5,
        rep=rep,
        points=_clip_points(1),
      )
    read = collect([tmp_path / study], arms=["vine-onedir", "constant"])
    if study == "s2":
      tables["s2"] = simulation.s2_tables(read)
      continue
    s2 = tables["s2"]
    reps = {None: (0, 1)}
    tables["s1"] = simulation.s1_tables(read, s2=s2, reps=reps)
    old = s2["table_s2_unclipped"]
    old = old[~old["table"].str.startswith("chain_vine")]
    tables["old"] = simulation.s1_tables(
      read, s2={**s2, "table_s2_unclipped": old}, reps=reps
    )
  unclipped = tables["s1"]["table_s1_unclipped"]
  rows = unclipped[unclipped["table"] == "table_s1b_s2"]
  assert rows["vine"].tolist() == ["vine-onedir"]
  assert rows["s1_mean"].tolist() == pytest.approx([1 - 0.25])
  assert rows["s2_mean"].tolist() == pytest.approx([0.3 - 0.25])
  assert rows["mean"].tolist() == pytest.approx([0.7])
  # The main table keeps the spiked point.
  main = tables["s1"]["table_s1b_s2"].set_index("metric")
  assert main.loc["kl", "s1_mean"] != pytest.approx(1 - 0.25)
  assert "table_s1b_s2" not in set(tables["old"]["table_s1_unclipped"]["table"])


def test_clear_is_the_t_interval_and_beyond_2se_stays_two_se(
  tmp_path: Path,
) -> None:
  """Two standard errors are a 95% interval for many replicates only: at ten
  the t quantile is 2.26, so a mean at 2.1 standard errors is beyond two
  and its interval holds zero. Read off ``beyond_2se`` alone, it would
  count as clear; ``beyond_2se`` itself must keep the two-error rule the
  committed tables were written with. An entry of one replicate has no
  error, so neither may say it is away from zero."""
  sign = [1.0, -1.0] * 5
  for rep, z in enumerate(sign):
    # The error is a tenth over three, so 0.07 is 2.1 of them, 0.08 is 2.4.
    arms = {
      ("chain", TABPFN): (_const(0.3), _const(0.1)),
      ("constant", "vine"): (_const(0.37 + 0.1 * z), _const(0.2)),
      ("constant", "gaussian"): (_const(0.38 + 0.1 * z), _const(0.2)),
      ("independence", "none"): (_const(0.36 + 0.1 * z), _const(0.4)),
    }
    write_cell(tmp_path, arms, setting="unconditional", d=5, rep=rep)
    if rep == 0:
      write_cell(tmp_path, arms, setting="unconditional", d=5, n=2000, rep=0)
  read = collect([tmp_path], arms=["constant"])
  table = simulation.s2_tables(read)["table_s2_constant"]
  chain = table[(table["metric"] == "kl") & (table["versus"] == "chain")]
  ten = chain[chain["units"] == 10].set_index("arm")
  ratio = ten["mean"] / ten["se"]
  assert ratio["constant-vine"] == pytest.approx(2.1)
  assert ratio["constant-gaussian"] == pytest.approx(2.4)
  assert ratio["independence"] == pytest.approx(1.8)
  assert ten["beyond_2se"].to_dict() == {
    "constant-vine": True,
    "constant-gaussian": True,
    "independence": False,
  }
  assert ten["clear"].to_dict() == {
    "constant-vine": False,
    "constant-gaussian": True,
    "independence": False,
  }
  one = chain[chain["units"] == 1]
  assert len(one) == 3
  assert not one[["beyond_2se", "clear"]].to_numpy(dtype=bool).any()


def test_constant_copulas_are_read_beside_the_cell_never_in_its_place(
  tmp_path: Path,
) -> None:
  """A constant pass's copy of a cell is a snapshot: an arm added to the
  cell afterwards, such as a one-direction vine from a later refit, is not
  in it. Read in the cell's place (a supersede pair), the copy silently
  drops that replicate from every one-direction table. Read beside the
  cell, only its constant rows may come from the copy and every other arm
  from the cell; a copy made from other margins must not be read; and a
  supersede that hides an asked-for arm must be listed."""
  runs, copies = tmp_path / "runs", tmp_path / "constant"
  base = {
    ("chain", TABPFN): (_const(0.3), _const(0.1)),
    ("vine-folds10", TABPFN): (_const(0.2), _const(0.05)),
    ("independence", "none"): (_const(0.6), _const(0.4)),
  }
  constant = {("constant", "vine"): (_spiked(0.35, 1), _const(0.2))}
  for rep in range(3):
    raw = {**base, ("vine-folds10-onedir", TABPFN): (_const(0.25), _const(0.1))}
    write_cell(runs, raw, d=5, rep=rep, points=_clip_points(1))
    copy = {**base, **constant}
    if rep == 2:
      # Made from other margins: its chain differs from the cell's.
      copy[("chain", TABPFN)] = (_const(0.31), _const(0.1))
    write_cell(copies, copy, d=5, rep=rep)
  asked = ["vine-folds10-onedir", "constant"]
  adopt = [Adopted("vine-folds10")]
  read = collect([runs], arms=asked, adopt=adopt, constant=[copies])
  assert read.overlays["status"].tolist() == ["read", "read", "stale"]
  tables = simulation.s1_tables(read)
  figure = tables["figure_s1a"]
  kl = figure[figure["metric"] == "kl"].set_index("arm")
  assert kl.loc["vine-folds10-onedir", "units"] == 3
  assert kl.loc["constant-vine", "units"] == 2
  s1d = tables["table_s1d"]
  row = s1d[(s1d["metric"] == "kl") & (s1d["versus"] == "onedir")].iloc[0]
  assert row["units"] == 2
  unclipped = tables["table_s1_unclipped"]
  trimmed = unclipped[
    (unclipped["table"] == "table_s1d") & (unclipped["versus"] == "onedir")
  ]
  assert trimmed["mean"].iloc[0] == pytest.approx(0.35 - 0.25)
  replaced = collect(
    [runs, copies], arms=asked, adopt=adopt, supersede=[(runs, copies)]
  )
  hidden = replaced.hidden
  assert set(hidden["arm"]) == {f"vine-folds10-onedir:{TABPFN}"}
  assert len(hidden) == 3


def test_a_superseded_copys_unasked_arm_is_listed_as_hidden(
  tmp_path: Path,
) -> None:
  """A superseded copy's recal was dropped silently: recal is read without
  being asked for, so a rerun copy that lacks it, read in place of a copy
  that holds it, left the replicate out of every recal entry while
  ``hidden_arms`` listed nothing. Every arm read unasked must be checked
  as an asked-for one is, except the study's own vine where an adopted
  training is read in its place; the comparisons themselves do not
  change."""
  first, rerun = tmp_path / "first", tmp_path / "rerun"
  base = {
    ("chain", TABPFN): (_const(0.3), _const(0.1)),
    ("vine-folds10", TABPFN): (_const(0.2), _const(0.1)),
    ("independence", "none"): (_const(0.6), _const(0.3)),
  }
  write_cell(
    first,
    {
      **base,
      ("vine", TABPFN): (_const(0.25), _const(0.1)),
      ("recal", TABPFN): (_const(0.5), _const(0.3)),
    },
  )
  write_cell(rerun, base)
  read = collect(
    [first, rerun],
    supersede=[(first, rerun)],
    adopt=[Adopted("vine-folds10")],
  )
  assert read.hidden["arm"].tolist() == [f"recal:{TABPFN}"]
  assert read.hidden["new"].tolist() == [str(rerun)]
  figure = simulation.s1_tables(read)["figure_s1a"]
  assert "recal" not in set(figure["arm"])


def test_s3_repeats_its_comparisons_without_the_clipped_points(
  tmp_path: Path,
) -> None:
  """The plan's check on the clip applies to S3 where points are clipped:
  every paired comparison of the joint divergence must be computed again
  without each cell's clipped test points, the same for every arm, while
  the main tables keep every point."""
  for rep in range(2):
    for length in (365, 730):
      write_cell(
        tmp_path,
        {
          ("chain", "timesfm"): (_spiked(0.3, 3), _const(0.1)),
          ("vine", "timesfm"): (_const(0.2), _const(0.05)),
          ("independence", "none"): (_const(0.6), _const(0.4)),
        },
        setting="forecasting",
        dgp="seasonal",
        d=3,
        n=1460,
        backend="timesfm",
        pit_folds=5,
        context_length=length,
        native_levels="native",
        rep=rep,
        points=_clip_points(3),
      )
  tables = simulation.s3_tables(collect([tmp_path]))
  every = np.ones(M, dtype=bool)
  main = tables["table_s3a_chain_stored_vine"]
  main = main[main["metric"] == "kl"]
  assert main["mean"].tolist() == pytest.approx(
    [_trimmed(_spiked(0.3, 3), every) - 0.2] * 2
  )
  unclipped = tables["table_s3_unclipped"]
  trimmed = unclipped[unclipped["table"] == "table_s3a_chain_stored_vine"]
  assert trimmed["mean"].tolist() == pytest.approx([0.3 - 0.2] * 2)
  gain = unclipped[
    (unclipped["table"] == "table_s3a") & (unclipped["arm"] == "chain")
  ]
  assert gain["gain_mean"].tolist() == pytest.approx([0.6 - 0.3] * 2)
  share = tables["s3_clip_share"]
  assert share["context_length"].tolist() == [365, 730]
  assert share["clipped_fitted"].tolist() == [2, 2]


def test_s3_clip_share_counts_only_the_cells_of_its_own_entry(
  tmp_path: Path,
) -> None:
  """Read with S3b's folder beside S3's, as the committed d = 3 summary
  is, a clip share grouped by ``d`` and backend alone pools TS-ICL's S3
  cells with S3b's: 40 cells under one row where S3 holds 20 and S3b 20,
  so that S3's share is over the wrong points and S3b's has no row. Each
  share must count the cells of the table entry it describes, by ``d``,
  ``L``, native levels and backend, as the S3 tables do."""
  s3, s3b = tmp_path / "s3", tmp_path / "s3b"
  arms = {
    ("chain", "tsicl"): (_const(0.3), _const(0.1)),
    ("vine", "tsicl"): (_const(0.2), _const(0.05)),
    ("independence", "none"): (_const(0.6), _const(0.4)),
  }
  inside = {f"u_{j}": np.full(M, 0.5) for j in range(3)}
  reps = range(3, 13)
  entries = [(s3, 365, "native"), (s3, 730, "native")]
  entries += [(s3b, 730, "timestral21"), (s3b, 730, "timesfm9")]
  for root, length, levels in entries:
    for rep in reps:
      write_cell(
        root,
        arms,
        setting="forecasting",
        dgp="seasonal",
        d=3,
        n=1460,
        backend="tsicl",
        pit_folds=5,
        context_length=length,
        native_levels=levels,
        rep=rep,
        points=_clip_points(1) if root == s3 else inside,
      )
  share = simulation.s3_tables(collect([s3, s3b]))["s3_clip_share"]
  share = share.set_index(["context_length", "native_levels"]).sort_index()
  expected = [
    (365, "native"),
    (730, "native"),
    (730, "timesfm9"),
    (730, "timestral21"),
  ]
  assert share.index.tolist() == expected
  assert share["cells"].tolist() == [len(reps)] * 4
  assert share["points"].tolist() == [len(reps) * M] * 4
  native = share.xs("native", level="native_levels")
  assert native["cells"].sum() == 2 * len(reps)
  assert native["clipped_fitted"].tolist() == [len(reps)] * 2
  assert share.loc[(730, "timestral21"), "clipped_fitted"] == 0
  assert share.loc[(730, "timesfm9"), "clipped_fitted"] == 0


def test_s3_reads_the_constant_copulas_against_the_chain_and_onedir_vine(
  tmp_path: Path,
) -> None:
  """S3 has no design where the covariates carry nothing, so the plan reads
  each constant copula, on the fitted and on the recalibrated transforms,
  against the chain and the one-direction vine, paired within a series,
  and the chain against the one-direction vine. Without these rows no
  table holds the comparison the S3 sentence rests on."""
  for rep in range(3):
    for length in (365, 730):
      shift = 0.01 * rep + (0.02 if length == 365 else 0.0)
      _s3_cell(
        tmp_path,
        {
          ("chain", "timesfm"): (_const(0.3 + shift), _const(0.1)),
          ("vine", "timesfm"): (_const(0.2), _const(0.05)),
          ("vine-onedir", "timesfm"): (_const(0.25), _const(0.08)),
          (_RECAL, "timesfm"): (_const(0.5), _const(0.3)),
          ("constant", "vine"): (_const(0.4), _const(0.2)),
          ("constant", "recal-vine"): (_const(0.35), _const(0.15)),
          ("independence", "none"): (_const(0.6), _const(0.4)),
        },
        d=3,
        context_length=length,
        rep=rep,
      )
  tables = simulation.s3_tables(
    collect([tmp_path], arms=["vine-onedir", "constant"])
  )
  table = tables["table_s3a_constant"]
  kl = table[table["metric"] == "kl"].set_index(["context_length", "quantity"])
  assert kl.loc[(730, "chain - vine-onedir"), "mean"] == pytest.approx(0.06)
  assert kl.loc[(730, "chain - vine-onedir"), "units"] == 3
  row = kl.loc[(365, "constant-recal-vine - chain")]
  assert row["mean"] == pytest.approx(0.35 - 0.33)
  assert row["se"] == pytest.approx(0.01 / np.sqrt(3))
  assert bool(row["beyond_2se"])
  assert kl.loc[(730, "constant-vine - vine-onedir"), "mean"] == pytest.approx(
    0.4 - 0.25
  )
  pooled = tables["table_s3a_constant_pooled"]
  pooled = pooled[pooled["metric"] == "kl"].set_index("quantity")
  assert pooled.loc["constant-vine - chain", "mean"] == pytest.approx(
    0.4 - 0.32
  )
