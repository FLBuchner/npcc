"""S4-d's constant copulas read against the chain and against the true vine.

Hermetic: the truths are drawn vines, S4-d's with constant dependence and S1's
with the shapes it drew from the same seeds; the cells are written by hand on
the true margins, and the constant copulas come from the constant pass itself.
The scripts are no package modules, so they are loaded with :mod:`runpy`.
"""

from __future__ import annotations

import json
import runpy
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
import torch

from npcc.experiments.constant import (
  fit_mixture,
  structure_from_json,
  structure_json,
)
from npcc.experiments.dgps import VineDGP, sobol_test_points
from npcc.experiments.study import constant as study_constant
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import (
  DGPS,
  cell_seeds,
  draw_truth,
  resolve_cells,
)

if TYPE_CHECKING:
  from collections.abc import Callable

  from npcc.experiments.study.config import Cell, StudyConfig

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/paper"
SEED = 317
TABPFN = "tabpfn-quantiles"
SEEDS = ("truth", "train", "test", "torch")
_D = 3
_STUDY = """
[study]
name = "{name}"
seed_name = "s1"
settings = ["iid"]
d = [3]
n = [1000]
reps = 3
backends = ["tabpfn-quantiles"]
decompositions = ["chain", "vine"]
k_max = 3
test_points = 256

[[study.dgps]]
label = "{label}"
kind = "vine"
"""
_CONSTANT = """params = { constant_dependence = true }
seeds_from = { label = "vine", kind = "vine" }
"""


@pytest.fixture(autouse=True)
def _beside(monkeypatch: pytest.MonkeyPatch) -> None:
  """The scripts' own folder importable, as it is when one is run."""
  monkeypatch.syspath_prepend(str(SCRIPTS))


def _main(name: str = "s4d_constant") -> Callable[[list[str]], int]:
  main = runpy.run_path(str(SCRIPTS / f"{name}.py"))["main"]
  return cast("Callable[[list[str]], int]", main)


def _path(truth: VineDGP) -> list[int]:
  """The true first tree as a path; every vine on 3 variables is one."""
  order = [int(v) for v in truth.structure.order]
  ends = [{order[e], int(truth.structure.struct_array(0, e))} for e in range(2)]
  (middle,) = ends[0] & ends[1]
  return [*(ends[0] - {middle}), middle, *(ends[1] - {middle})]


def _structures(truth: VineDGP) -> list[pv.RVineStructure]:
  """The true vine, itself with every pair turned round, and another vine."""
  a, b, c = _path(truth)
  return [pv.DVineStructure(o) for o in ([a, b, c], [c, b, a], [b, a, c])]


def _scores(
  cell: Cell, label: str, backend: str, values: dict[str, float]
) -> pd.DataFrame:
  return pd.DataFrame(
    [
      {
        **cell.axes(),
        "decomposition": label,
        "copula_backend": backend,
        "k": 1,
        "metric": metric,
        "n_test": 256,
        "value": value,
        "se": 0.0,
      }
      for metric, value in values.items()
    ]
  )


def _write_cell(run: Path, noz: Path, config: StudyConfig, cell: Cell) -> None:
  """A finished cell on the true margins, and its chain-noz beside it."""
  seeds = cell_seeds(cell, config, SEED)
  truth = draw_truth(cell, seeds["truth"], DGPS)
  assert isinstance(truth, VineDGP)
  x, y = sobol_test_points(truth, m=256, seed=seeds["test"])
  u = truth.margin_cdf(y, x).clamp(1e-10, 1.0 - 1e-10)
  generator = torch.Generator().manual_seed(seeds["train"])
  at = truth.sample_x(cell.n, generator)
  train = truth.margin_cdf(truth.sample(at, generator), at).numpy()
  folder = run / "cells" / cell.key
  folder.mkdir(parents=True)
  np.savez(
    folder / "copula_data.npz",
    allow_pickle=False,
    x=at.numpy(),
    u=train,
    u_test=u.numpy(),
    test_rows=np.array([], dtype=np.int64),
  )
  points = {
    "cell": cell.key,
    "test_index": np.arange(256),
    "margin_logpdf": truth.margin_logpdf(y, x).sum(dim=1).numpy(),
    "true_logpdf": truth.logpdf(y, x).numpy(),
    "true_copula_logpdf": truth.copula_logpdf(u, x).numpy(),
    **{f"u_{j}": u[:, j].numpy() for j in range(_D)},
    **{f"x{j + 1}": x[:, j].numpy() for j in range(truth.p)},
  }
  pd.DataFrame(points).to_parquet(folder / "points.parquet", index=False)
  chain = {"kl": 0.02 + 0.01 * cell.rep, "copula_kl": 0.01 * cell.rep}
  scores = [
    _scores(cell, "chain", TABPFN, chain),
    _scores(cell, "independence", "none", {"kl": 1.0, "copula_kl": 1.0}),
  ]
  pd.concat(scores).to_parquet(folder / "scores.parquet", index=False)
  arm = {"cell": cell.key, "copula_backend": TABPFN}
  members = [
    {
      **arm,
      "decomposition": "vine",
      "member": j,
      "structure": structure_json(s),
    }
    for j, s in enumerate(_structures(truth))
  ]
  members.append(
    {**arm, "decomposition": "chain", "member": 0, "order": "[0, 1, 2]"}
  )
  pd.DataFrame(members).to_parquet(folder / "members.parquet", index=False)
  row = {**cell.axes(), **{f"{k}_seed": seeds[k] for k in SEEDS}}
  pd.DataFrame([row]).to_parquet(folder / "cells.parquet", index=False)
  empty = pd.DataFrame({"cell": [cell.key], "decomposition": ["chain"]})
  for name in ("pointwise", "timing", "arms"):
    empty.to_parquet(folder / f"{name}.parquet", index=False)
  (folder / "DONE").touch()
  added = noz / "cells" / cell.key
  added.mkdir(parents=True)
  values = {metric: value + 0.5 for metric, value in chain.items()}
  frame = _scores(cell, "chain-noz", TABPFN, values)
  frame.to_parquet(added / "scores.parquet", index=False)
  (added / "DONE").touch()


def _study(root: Path, name: str, label: str, dgp: str = "") -> dict[str, Path]:
  """A study of three cells, its constant pass and its chain-noz."""
  root.mkdir()
  path = root / "study.toml"
  path.write_text(_STUDY.format(name=name, label=label) + dgp)
  config = load_study(path)
  run, noz, constant = root / "run", root / "noz", root / "constant"
  for cell in resolve_cells(config, SEED):
    _write_cell(run, noz, config, cell)
  (noz / "manifest.json").write_text(json.dumps({"source": str(run)}))
  made = study_constant.main(
    ["--in", str(run), "--out", str(constant), "--config", str(path)]
    + ["--base-seed", str(SEED)]
  )
  assert made == 0
  return {"config": path, "run": run, "noz": noz, "constant": constant}


@pytest.fixture(scope="module")
def s4d(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
  """S4-d in small: three vines that do not move with the covariates."""
  root = tmp_path_factory.mktemp("s4d") / "study"
  return _study(root, "s4d", "cvine", _CONSTANT)


@pytest.fixture(scope="module")
def s1(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
  """S1 in small: the same vines from the same seeds, moving with them."""
  return _study(tmp_path_factory.mktemp("s1") / "study", "s1", "vine")


@pytest.fixture
def argv(s4d: dict[str, Path]) -> list[str]:
  """``s4d_constant.py``'s arguments but the output folder."""
  return ["--constant", str(s4d["constant"]), "--noz", str(s4d["noz"])] + [
    *("--config", str(s4d["config"]), "--base-seed", str(SEED), "--out")
  ]


def _tables(argv: list[str], out: Path) -> dict[str, pd.DataFrame]:
  assert _main()([*argv, str(out)]) == 0
  return {p.stem: pd.read_csv(p) for p in out.glob("*.csv")}


def test_a_member_on_the_true_vine_shares_every_pair_either_way_round(
  argv: list[str], tmp_path: Path
) -> None:
  """The true vine written the other way round must still be the true vine.

  A structure's arrays name each pair in one of two orders. Pairs matched by
  position, or a 90 degree copula not read as 270 once its variables swap,
  would report a recovered vine as a wrong one, and the table would blame
  the structure or the families for a divergence they do not cause.
  """
  tables = _tables(argv, tmp_path / "out")
  members = tables["members"].set_index(["rep", "member"])
  for rep in range(3):
    for member in (0, 1):
      row = members.loc[(rep, member)]
      assert row["pairs_shared"] == row["pairs"] == 3
      assert row["first_tree_shared"] == row["first_tree_edges"] == 2
      assert row["rotations_same"] == row["families_same"]
    # The path b - a - c keeps the edge a - b alone.
    assert members.loc[(rep, 2), "first_tree_shared"] == 1
    assert members.loc[(rep, 2), "pairs_shared"] == 1
  assert (tables["structure"]["members_true"] == 2).all()
  edges = tables["edges"]
  turned = edges[(edges["member"] == 1) & edges["family_same"]]
  assert turned["true_rotation"].isin([90, 270]).any()
  gap = (edges["tau"] - edges["true_tau"]).abs()
  assert gap.max() < 0.15


def test_the_arms_are_paired_with_the_chain_of_their_cell(
  argv: list[str], tmp_path: Path
) -> None:
  """Each difference must be the constant copula's less its own cell's chain.

  A chain read from another replicate would leave the mean as it is and move
  the SE, which no reader of the table could notice. The true copula on the
  true margins has no divergence: a value there would be the script's own.
  """
  out = tmp_path / "out"
  tables = _tables(argv, out)
  constant = Path(argv[1])
  diffs = []
  for cell in sorted((constant / "cells").iterdir()):
    scores = pd.read_parquet(cell / "scores.parquet")
    at = scores[(scores["metric"] == "kl") & (scores["n_test"] == 256)]
    vine = at[at["copula_backend"] == "vine"]
    assert vine["k"].max() == 3
    chain = at.loc[at["decomposition"] == "chain", "value"].iloc[0]
    diffs.append(float(vine.loc[vine["k"].idxmax(), "value"]) - chain)
  paired = tables["paired"]
  mine = paired[(paired["metric"] == "kl") & (paired["versus"] == "chain")]
  row = mine.set_index("arm").loc["constant-vine"]
  assert row["units"] == 3
  assert row["mean"] == pytest.approx(np.mean(diffs))
  assert row["se"] == pytest.approx(np.std(diffs, ddof=1) / np.sqrt(3))
  assert row["versus_closer"] == sum(d > 0 for d in diffs)
  assert row["same_sign"] == sum(
    np.sign(d) == np.sign(row["mean"]) for d in diffs
  )
  true = paired[paired["arm"] == "reference-true-copula"]
  assert set(true["metric"]) == {"kl"}
  assert set(true["versus"]) == {"chain", "chain-noz", "constant-vine"}
  levels = tables["levels"].set_index(["metric", "arm"])["mean"]
  gap = levels["kl", "chain-noz"] - levels["kl", "chain"]
  assert gap == pytest.approx(0.5)
  assert levels["kl", "reference-true-copula"] == pytest.approx(0.0, abs=1e-6)
  assert ("copula_kl", "reference-true-copula") not in levels.index
  with pytest.raises(SystemExit, match="new folder"):
    _main()([*argv, str(out)])


def test_clear_is_the_t_interval_and_beyond_2se_stays_two_se(
  argv: list[str], tmp_path: Path
) -> None:
  """``clear`` must use the t quantile of the replicates it rests on.

  Two SE is a 95% interval for many replicates only. At three, the quantile
  is 4.30, and a mean at three SE read as clear would be a result the tables'
  own rule denies; ``beyond_2se`` keeps its meaning for the tables that have
  it alone.
  """
  assert _main()([*argv, str(tmp_path / "out")]) == 0
  clear = runpy.run_path(str(SCRIPTS / "s4d_constant.py"))["clear"]
  table = pd.DataFrame(
    {"units": [3, 3, 10, 10], "mean": [3.0, -4.4, 2.1, 2.3], "se": 1.0}
  )
  assert clear(table).tolist() == [False, True, False, True]
  paired = pd.read_csv(tmp_path / "out" / "paired.csv")
  ratio = (paired["mean"] / paired["se"]).abs()
  assert (paired["beyond_2se"] == (ratio > 2.0)).all()
  assert (paired["clear"] == (ratio > 4.302652729911275)).all()


def test_the_checks_rebuild_every_stored_fit(
  argv: list[str], tmp_path: Path
) -> None:
  """A member rebuilt from its stored pairs must give its stored densities.

  The families and taus reported are read from that table. If its rows did
  not describe the copulas that were scored, the table would explain a
  divergence by fits that never produced it.
  """
  checks = _tables(argv, tmp_path / "out")["checks"]
  assert (checks["members_rebuilt"] >= 1).all()
  assert checks["rebuilt_gap"].max() < 1e-9
  assert checks["true_vine_gap_loose"].max() < 1e-9


def test_another_runs_chain_noz_is_refused(
  argv: list[str], tmp_path: Path
) -> None:
  """chain-noz added beside another chain must not enter the table.

  Its folder names the root it was added from; if that root's chain is not
  the one the constant copies hold, the two arms were read on other margins.
  """
  noz = Path(argv[3])
  run = Path(json.loads((noz / "manifest.json").read_text())["source"])
  key = min(p.name for p in (run / "cells").iterdir())
  other = tmp_path / "run"
  for cell in (run / "cells").iterdir():
    scores = pd.read_parquet(cell / "scores.parquet")
    if cell.name == key:
      scores["value"] += 0.1
    (other / "cells" / cell.name).mkdir(parents=True)
    scores.to_parquet(
      other / "cells" / cell.name / "scores.parquet", index=False
    )
  copy = tmp_path / "noz"
  copy.mkdir()
  (copy / "cells").symlink_to(noz / "cells")
  (copy / "manifest.json").write_text(json.dumps({"source": str(other)}))
  changed = [str(copy) if a == str(noz) else a for a in argv]
  with pytest.raises(SystemExit, match="must be the same"):
    _main()([*changed, str(tmp_path / "out")])


def _fit_argv(s4d: dict[str, Path], constant: Path, out: Path) -> list[str]:
  return ["fit", "--constant", str(constant), "--run", str(s4d["run"])] + [
    *("--config", str(s4d["config"]), "--base-seed", str(SEED)),
    *("--out", str(out)),
  ]


def test_the_reference_is_the_true_structure_fitted_as_a_member_is(
  s4d: dict[str, Path], argv: list[str], tmp_path: Path
) -> None:
  """The reference must be a member's own fit, on the true structure alone.

  Member 0 of these cells already is on the true vine, so the reference must
  give its divergence; another selection, clamp or training sample would
  charge the arms read against it for a difference of method. It is read
  against the arms of its own cell, and never enters the arms' own tables.
  """
  out, made = tmp_path / "sum", tmp_path / "fit"
  assert _main()([*argv, str(out)]) == 0
  script = _main("s4d_true_structure")
  assert script(_fit_argv(s4d, s4d["constant"], made)) == 0
  units = pd.read_csv(out / "units.csv")
  summing = ["table", "--fit", str(made), "--units", str(out / "units.csv")]
  assert script([*summing, "--out", str(out)]) == 0
  assert not units["arm"].str.contains("true-structure").any()
  mine = pd.read_csv(out / "true_structure_units.csv")
  assert set(mine["arm"]) == {"constant-vine-true-structure"}
  wide = units.pivot(index=["cell", "metric"], columns="arm", values="value")
  value = mine.set_index(["cell", "metric"])["value"].sort_index()
  first = wide["constant-vine-member-0"].sort_index()
  assert value.to_numpy() == pytest.approx(first.to_numpy(), abs=1e-3)
  paired = pd.read_csv(out / "true_structure_paired.csv")
  against = {"chain", "chain-noz", "constant-vine", "constant-vine-member-0"}
  assert set(paired["versus"]) == against
  for versus, frame in paired.groupby("versus"):
    diff = (value - wide[str(versus)]).groupby("metric")
    mean = frame.set_index("metric")["mean"]
    assert mean.to_dict() == pytest.approx(diff.mean().to_dict())
  edges = pd.read_csv(out / "true_structure_edges.csv")
  assert len(edges) == 3 * 3
  # Refitted from what is stored alone, the reference must come out the same.
  row = pd.read_csv(out / "true_structure_matrices.csv").iloc[0]
  with np.load(s4d["run"] / "cells" / row["cell"] / "copula_data.npz") as data:
    u, u_test = data["u"], data["u_test"]
  structure = structure_from_json(row["structure"])
  (vine,) = fit_mixture(u, [structure], criterion="aic")
  points = pd.read_parquet(
    s4d["run"] / "cells" / row["cell"] / "points.parquet"
  )
  margin = (points["margin_logpdf"] - points["true_logpdf"]).to_numpy()
  stored = pd.read_parquet(made / "cells" / row["cell"] / "pointwise.parquet")
  assert np.array_equal(stored["log_ratio"], vine.logpdf(u_test) + margin)
  with pytest.raises(SystemExit, match="already"):
    script([*summing, "--out", str(out)])


def test_a_refit_that_is_not_the_stored_member_stops_the_reference(
  s4d: dict[str, Path], tmp_path: Path
) -> None:
  """The reference must not be fitted by code that no longer refits member 0.

  It is compared with the stored constant vine. Fitted by another version of
  the library, the two would differ by more than their structures.
  """
  constant = tmp_path / "constant"
  shutil.copytree(s4d["constant"], constant)
  cell = min((constant / "cells").iterdir())
  pairs = pd.read_parquet(cell / "constant_pairs.parquet")
  first = (pairs["copula_backend"] == "vine") & (pairs["member"] == 0)
  pairs.loc[first, "p1"] = pairs.loc[first, "p1"] * 1.001
  pairs.to_parquet(cell / "constant_pairs.parquet", index=False)
  out = tmp_path / "fit"
  with pytest.raises(SystemExit, match="must be the stored first member"):
    _main("s4d_true_structure")(_fit_argv(s4d, constant, out))
  assert not (out / "cells" / cell.name).exists()


def _contrast_argv(
  s4d: dict[str, Path], s1: dict[str, Path], run: Path, out: Path
) -> list[str]:
  return ["--s4d", str(run), "--s4d-constant", str(s4d["constant"])] + [
    *("--s1", str(s1["run"]), "--s1-constant", str(s1["constant"])),
    *("--s4d-config", str(s4d["config"]), "--s1-config", str(s1["config"])),
    *("--base-seed", str(SEED), "--out", str(out)),
  ]


def test_the_contrast_pairs_the_two_designs_by_replicate(
  s4d: dict[str, Path], s1: dict[str, Path], tmp_path: Path
) -> None:
  """S1's difference less S4-d's must be taken within a replicate.

  Its SE rests on the pairing, and the pairing on what the two cells share:
  margins, structure, families, covariates and uniforms, with other taus and
  so other responses. A pair that shared less would be two unrelated truths.
  """
  out = tmp_path / "out"
  argv = _contrast_argv(s4d, s1, s4d["run"], out)
  assert _main("s4d_contrast")(argv) == 0
  diffs: dict[str, dict[int, float]] = {}
  for name, study in (("s4d", s4d), ("s1", s1)):
    diffs[name] = {}
    for cell in (study["constant"] / "cells").iterdir():
      scores = pd.read_parquet(cell / "scores.parquet")
      at = scores[(scores["metric"] == "kl") & (scores["n_test"] == 256)]
      vine = at[at["copula_backend"] == "vine"]
      chain = at.loc[at["decomposition"] == "chain", "value"].iloc[0]
      value = float(vine.loc[vine["k"].idxmax(), "value"]) - chain
      diffs[name][int(at["rep"].iloc[0])] = value
  gains = [diffs["s1"][rep] - diffs["s4d"][rep] for rep in range(3)]
  table = pd.read_csv(out / "contrast.csv")
  rows = table[(table["metric"] == "kl") & (table["arm"] == "constant-vine")]
  rows = rows.set_index("quantity")
  assert rows.loc["s1 - s4d", "mean"] == pytest.approx(np.mean(gains))
  se = np.std(gains, ddof=1) / np.sqrt(3)
  assert rows.loc["s1 - s4d", "se"] == pytest.approx(se)
  assert rows.loc["s4d", "mean"] == pytest.approx(
    np.mean(list(diffs["s4d"].values()))
  )
  pairs = pd.read_csv(out / "contrast_pairs.csv")
  same = [c for c in pairs.columns if c.endswith("_same") and c != "taus_same"]
  assert pairs[[c for c in same if c != "torch_seed_same"]].all(axis=None)
  assert not pairs["torch_seed_same"].any()
  assert (pairs[["x_test_gap", "x_train_gap"]] == 0.0).all(axis=None)
  assert pairs[["w_test_gap", "w_train_gap"]].max(axis=None) < 1e-6
  assert (pairs[["w_test_off", "w_train_off"]] == 0).all(axis=None)
  assert (pairs["taus_same"] < pairs["pairs"]).any()
  assert (pairs["y_test_moved"] > 0.5).any()
  assert set(pairs["s1_root"]) == {str(s1["run"])}


def test_a_pair_of_other_seeds_is_refused(
  s4d: dict[str, Path], s1: dict[str, Path], tmp_path: Path
) -> None:
  """A replicate drawn from another training seed must stop the contrast.

  Paired all the same, it would set two unrelated samples against each other
  and call their difference the covariates' part.
  """
  run = tmp_path / "run"
  shutil.copytree(s4d["run"], run)
  cell = min((run / "cells").iterdir())
  cells = pd.read_parquet(cell / "cells.parquet")
  cells["train_seed"] += 1
  cells.to_parquet(cell / "cells.parquet", index=False)
  out = tmp_path / "out"
  with pytest.raises(ValueError, match="their S1 cell's seeds"):
    _main("s4d_contrast")(_contrast_argv(s4d, s1, run, out))
  assert not out.exists()
