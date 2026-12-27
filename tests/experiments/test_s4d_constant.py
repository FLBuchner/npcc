"""S4-d's constant copulas read against the chain and against the true vine.

Hermetic: the truth is a drawn vine with constant dependence, the cells are
written by hand on its own margins, and the constant copulas come from the
constant pass itself. The script is not a package module, so it is loaded
with :mod:`runpy`.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
import torch

from npcc.experiments.constant import structure_json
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

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper/s4d_constant.py"
SEED = 317
TABPFN = "tabpfn-quantiles"
_D = 3
_STUDY = """
[study]
name = "tiny"
settings = ["iid"]
d = [3]
n = [1000]
reps = 3
backends = ["tabpfn-quantiles"]
decompositions = ["chain", "vine"]
k_max = 3
test_points = 256

[[study.dgps]]
label = "cvine"
kind = "vine"
params = { constant_dependence = true }
"""


def _main() -> Callable[[list[str]], int]:
  main = runpy.run_path(str(SCRIPT))["main"]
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
  }
  pd.DataFrame(points).to_parquet(folder / "points.parquet", index=False)
  chain = {"kl": 0.02 + 0.01 * cell.rep, "copula_kl": 0.01 * cell.rep}
  scores = [
    _scores(cell, "chain", TABPFN, chain),
    _scores(cell, "independence", "none", {"kl": 1.0, "copula_kl": 1.0}),
  ]
  pd.concat(scores).to_parquet(folder / "scores.parquet", index=False)
  members = pd.DataFrame(
    [
      {
        "cell": cell.key,
        "decomposition": "vine",
        "copula_backend": TABPFN,
        "member": j,
        "structure": structure_json(s),
      }
      for j, s in enumerate(_structures(truth))
    ]
  )
  members.to_parquet(folder / "members.parquet", index=False)
  empty = pd.DataFrame({"cell": [cell.key], "decomposition": ["chain"]})
  for name in ("pointwise", "timing", "arms", "cells"):
    empty.to_parquet(folder / f"{name}.parquet", index=False)
  (folder / "DONE").touch()
  added = noz / "cells" / cell.key
  added.mkdir(parents=True)
  values = {metric: value + 0.5 for metric, value in chain.items()}
  frame = _scores(cell, "chain-noz", TABPFN, values)
  frame.to_parquet(added / "scores.parquet", index=False)
  (added / "DONE").touch()


@pytest.fixture(scope="module")
def argv(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
  """A run of three cells, its constant pass and its chain-noz, as inputs."""
  root = tmp_path_factory.mktemp("s4d")
  path = root / "study.toml"
  path.write_text(_STUDY)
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
  return ["--constant", str(constant), "--noz", str(noz)] + [
    *("--config", str(path), "--base-seed", str(SEED), "--out")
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
  paired = tables["paired"].set_index(["metric", "arm"])
  row = paired.loc[("kl", "constant-vine")]
  assert row["units"] == 3
  assert row["mean"] == pytest.approx(np.mean(diffs))
  assert row["se"] == pytest.approx(np.std(diffs, ddof=1) / np.sqrt(3))
  assert row["versus_closer"] == sum(d > 0 for d in diffs)
  levels = tables["levels"].set_index(["metric", "arm"])["mean"]
  gap = levels["kl", "chain-noz"] - levels["kl", "chain"]
  assert gap == pytest.approx(0.5)
  assert levels["kl", "reference-true-copula"] == pytest.approx(0.0, abs=1e-6)
  assert ("copula_kl", "reference-true-copula") not in levels.index
  with pytest.raises(SystemExit, match="new folder"):
    _main()([*argv, str(out)])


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
