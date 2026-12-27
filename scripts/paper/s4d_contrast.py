r"""S1's constant copulas less its chain, less the same on S4-d, by replicate.

S1's simplified vine moves with the covariates and S4-d's does not. Each S4-d
cell is paired with S1's simplified-vine cell of its ``d``, ``n``, margin
backend and replicate by :func:`~npcc.experiments.summary.simulation.s4d_tables`,
the summary's own pairing, which refuses a pair whose recorded truth, training
or test seed differs, and a replicate S1 lacks. ``--s1`` and ``--s1-constant``
name S1's roots and its constant passes, ``--supersede OLD=NEW`` which copy of
a cell is read, as ``npcc-summary`` takes them; ``--s4d`` and
``--s4d-constant`` name S4-d's.

It writes into ``--out``:

- ``contrast.csv``: by ``d`` and metric, each constant copula less the chain
  on S4-d (``quantity`` ``s4d``), on S1 (``s1``), and the second less the
  first within a replicate (``s1 - s4d``): mean, SE, ``beyond_2se``,
  ``t``, the mean over its SE, and ``clear``, whether the mean's 95% t
  interval leaves zero out.
- ``contrast_pairs.csv``: per pair of cells, the root S1's cell and its
  constant copulas are read from, the seeds, and what the two designs share.
  The truths are drawn again from ``--s4d-config``, ``--s1-config`` and
  ``--base-seed``, and must give the copula log densities the cells stored.
  ``margins_same``, ``structure_same``, ``families_same`` and
  ``rotations_same`` compare the two truths' own records;
  ``taus_same`` counts the pairs of S1's truth whose Kendall's tau is S4-d's
  at every test point, of ``pairs``. ``x_test_gap`` and ``x_train_gap`` are
  the largest differences between the stored covariates, and ``w_test_gap``
  and ``w_train_gap`` those between the uniforms the responses are drawn
  from, the true Rosenblatt transforms of the true transforms;
  ``w_test_off`` and ``w_train_off`` count the rows where that gap passes
  ``1e-6``, since the transform and its inverse are numerical. The training
  responses are drawn again, on the stored covariates' own seed.
  ``y_test_moved`` is the share of test points whose true transforms differ,
  ``chain_orders_same`` compares the chain's stored orders, and
  ``structures_shared`` counts the structures of S4-d's constant vine that
  S1's holds too, ``first_structure_same`` saying whether Dissmann's is one.

Usage::

    python scripts/paper/s4d_contrast.py --s4d $R/s4d \
      --s4d-constant $R/constant-s4d-20261227 \
      --s1 $R/s1 --s1 $R/s1-folds10-rerun --s1 $R/s1-vm2 \
      --s1 $R/s1-vm2-folds10-rerun \
      --supersede $R/s1=$R/s1-folds10-rerun \
      --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun \
      --s1-constant $R/constant-20261226/s1 \
      --s1-constant $R/constant-20261226-s1vm2 \
      --s1-constant $R/constant-20261226-s1vm2-b \
      --s4d-config configs/study_s4d.toml \
      --s1-config configs/study_s1_tabpfn_nori.toml --base-seed 317 \
      --out summaries/s4d_constant
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from s4d_constant import (
  CONSTANTS,
  TRUTH_TOL,
  VERSUS,
  any_table,
  clear,
  pairs_of,
)

from npcc.experiments.constant import structure_from_json
from npcc.experiments.dgps import VineDGP
from npcc.experiments.study.config import Cell, StudyConfig, load_study
from npcc.experiments.study.constant import true_design
from npcc.experiments.study.runner import (
  DGPS,
  cell_seeds,
  draw_truth,
  resolve_cells,
)
from npcc.experiments.summary.collect import Collected, collect
from npcc.experiments.summary.simulation import S4D_DGPS, s4d_tables

#: The parts the two studies are read under, as the summary labels them.
S1, S4D = "s1", "s4d"
#: The seeds a pair must share.
SEEDS = ("truth_seed", "train_seed", "test_seed")
#: The gap between two uniforms past which a row is counted.
W_TOL = 1e-6
#: What a pair is matched on, beside the DGP.
UNIT = ("d", "n", "backend", "rep")


@dataclass(frozen=True)
class Design:
  """One cell's truth and samples, stored or drawn again.

  Attributes
  ----------
  truth : VineDGP
      The truth.
  x_test, x_train : numpy.ndarray
      The stored covariates.
  u_test, u_train : numpy.ndarray
      The true transforms of the responses, drawn again.
  members : pandas.DataFrame
      The cell's ``members`` table.
  """

  truth: VineDGP
  x_test: np.ndarray
  x_train: np.ndarray
  u_test: np.ndarray
  u_train: np.ndarray
  members: pd.DataFrame

  def uniforms(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The uniforms the true transforms ``u`` were drawn from."""
    w = self.truth.rosenblatt(torch.tensor(u), torch.tensor(x))
    return w.numpy()

  def taus(self) -> np.ndarray:
    """Every true pair's Kendall's tau at the test points, one column each."""
    s = 0.5 * (self.x_test[:, 1] + self.x_test[:, 2])
    columns = [
      self.truth.edge_tau(t, e, s, np.zeros((len(s), t)))
      for t, row in enumerate(self.truth.edges)
      for e in range(len(row))
    ]
    return np.column_stack(columns)

  def orders(self) -> list[str]:
    """The chain's stored orders."""
    chain = self.members[self.members["decomposition"] == VERSUS]
    return chain.sort_values("member")["order"].astype(str).tolist()


def read_design(
  folder: Path, config: StudyConfig, cell: Cell, base_seed: int
) -> Design:
  """A cell's design; refused where the truth drawn again is not its own."""
  seeds = cell_seeds(cell, config, base_seed)
  truth = draw_truth(cell, seeds["truth"], DGPS)
  if not isinstance(truth, VineDGP):
    raise SystemExit(
      f"the truth of cell {cell.key} must be a vine; got {type(truth).__name__}"
    )
  points = any_table(folder, "points").sort_values("test_index")
  u_test, redrawn = true_design(config, cell, base_seed)
  stored = points["true_copula_logpdf"].to_numpy(dtype=np.float64)
  gap = np.abs(redrawn - stored) / (1.0 + np.abs(stored))
  if not gap.max() <= TRUTH_TOL:
    raise SystemExit(
      f"the truth of cell {cell.key}, drawn again, must give the copula log "
      f"densities the cell stored; got a relative gap of {gap.max()}"
    )
  x_test = points[[f"x{j + 1}" for j in range(truth.p)]].to_numpy(np.float64)
  with np.load(folder / "copula_data.npz", allow_pickle=False) as arrays:
    x_train = np.asarray(arrays["x"], dtype=np.float64)
  generator = torch.Generator().manual_seed(seeds["train"])
  x = truth.sample_x(cell.n, generator)
  if not np.array_equal(x.numpy(), x_train):
    raise SystemExit(
      f"the training covariates of cell {cell.key}, drawn again, must be the "
      "ones it stored; got others"
    )
  u_train = truth.margin_cdf(truth.sample(x, generator), x).numpy()
  return Design(
    truth, x_test, x_train, u_test, u_train, any_table(folder, "members")
  )


def structures(constant: Path) -> list[frozenset[object]]:
  """The constant vine's structures in one copy, as sets of pairs."""
  members = any_table(constant, "members")
  mine = members[
    (members["decomposition"] == "constant")
    & (members["copula_backend"] == "vine")
  ].sort_values("member")
  return [
    frozenset(pairs_of(structure_from_json(str(text))))
    for text in mine["structure"]
  ]


def compared(s4d: Design, s1: Design) -> dict[str, object]:
  """What two cells' designs share."""
  mine, theirs = s4d.truth.to_dict(), s1.truth.to_dict()
  margins = ("location_slopes", "log_scale_slopes", "noises")
  edges = [
    (a, b)
    for row_a, row_b in zip(s4d.truth.edges, s1.truth.edges, strict=True)
    for a, b in zip(row_a, row_b, strict=True)
  ]
  taus = np.abs(s4d.taus() - s1.taus()).max(axis=0)
  moved = np.abs(s4d.u_test - s1.u_test).max(axis=1) > 0.0
  w_test = s4d.uniforms(s4d.u_test, s4d.x_test) - s1.uniforms(
    s1.u_test, s1.x_test
  )
  w_train = s4d.uniforms(s4d.u_train, s4d.x_train) - s1.uniforms(
    s1.u_train, s1.x_train
  )
  return {
    "margins_same": all(mine[k] == theirs[k] for k in margins),
    "structure_same": mine["matrix"] == theirs["matrix"],
    "families_same": all(a.family == b.family for a, b in edges),
    "rotations_same": all(a.rotation == b.rotation for a, b in edges),
    "taus_same": int((taus == 0.0).sum()),
    "pairs": len(edges),
    "x_test_gap": float(np.abs(s4d.x_test - s1.x_test).max()),
    "x_train_gap": float(np.abs(s4d.x_train - s1.x_train).max()),
    "w_test_gap": float(np.abs(w_test).max()),
    "w_train_gap": float(np.abs(w_train).max()),
    "w_test_off": int((np.abs(w_test).max(axis=1) > W_TOL).sum()),
    "w_train_off": int((np.abs(w_train).max(axis=1) > W_TOL).sum()),
    "y_test_moved": float(moved.mean()),
    "chain_orders_same": s4d.orders() == s1.orders(),
  }


def read_from(frame: pd.DataFrame, part: str, key: str) -> Path:
  """The folder a cell is read from, by the summary's choice."""
  mine = frame[(frame["part"] == part) & (frame["cell"] == key)]
  if "status" in mine.columns:
    mine = mine[mine["status"] == "read"]
  if len(mine) != 1:
    raise SystemExit(
      f"cell {key} of {part} must be read from one folder; got "
      f"{sorted(mine['source'].astype(str))}"
    )
  return Path(str(mine["source"].iloc[0]))


def pair_rows(
  collected: Collected,
  studies: dict[str, tuple[StudyConfig, dict[str, Cell]]],
  base_seed: int,
) -> pd.DataFrame:
  """Each pair of cells: where S1's is read from, and what the two share."""
  cells = collected.tables["cells"]
  theirs = cells[cells["part"] == S1]
  rows = []
  for cell in cells[cells["part"] == S4D].to_dict("records"):
    at = theirs["dgp"] == S4D_DGPS[str(cell["dgp"])]
    for name in UNIT:
      at &= theirs[name] == cell[name]
    (other,) = theirs[at].to_dict("records")
    designs, held = [], []
    sources: dict[str, Path] = {}
    for part, row in ((S4D, cell), (S1, other)):
      key = str(row["cell"])
      config, known = studies[part]
      root = read_from(collected.sources, part, key)
      layer = read_from(collected.overlays, part, key)
      designs.append(
        read_design(root / "cells" / key, config, known[key], base_seed)
      )
      held.append(structures(layer / "cells" / key))
      sources[f"{part}_root"] = root
      sources[f"{part}_constant_root"] = layer
    rows.append(
      {
        "cell": cell["cell"],
        "s1_cell": other["cell"],
        "d": cell["d"],
        "rep": cell["rep"],
        "s1_root": sources["s1_root"],
        "s1_constant_root": sources["s1_constant_root"],
        **{name: cell[name] for name in SEEDS},
        "seeds_same": all(cell[name] == other[name] for name in SEEDS),
        "torch_seed_same": cell["torch_seed"] == other["torch_seed"],
        **compared(*designs),
        "first_structure_same": held[0][0] == held[1][0],
        "structures_shared": len(set(held[0]) & set(held[1])),
        "structures": len(held[0]),
      }
    )
  return pd.DataFrame(rows).sort_values(["d", "rep"], ignore_index=True)


def contrast(collected: Collected) -> pd.DataFrame:
  """The constant copulas' rows of the summary's S4-d table."""
  table = s4d_tables(collected).get("table_s4d", pd.DataFrame())
  names = {f"{arm} - {VERSUS}": arm for arm in CONSTANTS}
  if table.empty or not set(names) <= set(table["comparison"]):
    raise SystemExit(
      f"both studies must hold {[*CONSTANTS, VERSUS]}; got the comparisons "
      f"{sorted(set(table.get('comparison', [])))}"
    )
  kept = table[table["comparison"].isin(list(names))]
  arms = kept["comparison"].map(names)
  kept = kept.assign(arm=arms, versus=VERSUS).drop(columns="comparison")
  kept["t"] = kept["mean"] / kept["se"]
  kept["clear"] = clear(kept)
  first = ["d", "n", "backend", "metric", "arm", "versus", "quantity"]
  return kept[[*first, *(c for c in kept.columns if c not in first)]]


def _pair(text: str) -> tuple[Path, Path]:
  """Parse ``OLD=NEW``."""
  old, sign, new = text.partition("=")
  if not (old and sign and new):
    raise argparse.ArgumentTypeError(
      f"--supersede must read OLD=NEW; got {text!r}"
    )
  return Path(old), Path(new)


def main(argv: list[str] | None = None) -> int:
  """Write the contrast and its pairs into ``--out``; print counts alone."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--s4d", type=Path, required=True)
  parser.add_argument("--s4d-constant", type=Path, required=True)
  parser.add_argument("--s1", type=Path, action="append", required=True)
  parser.add_argument(
    "--s1-constant", type=Path, action="append", required=True
  )
  parser.add_argument("--supersede", type=_pair, action="append", default=[])
  parser.add_argument("--s4d-config", type=Path, required=True)
  parser.add_argument("--s1-config", type=Path, required=True)
  parser.add_argument("--base-seed", type=int, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  target = args.out / "contrast.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a contrast.csv already; got {target}"
    )
  collected = collect(
    [*args.s1, args.s4d],
    ("cells", "scores"),
    labels=[*(S1 for _ in args.s1), S4D],
    supersede=args.supersede,
    constant=[*args.s1_constant, args.s4d_constant],
    constant_labels=[*(S1 for _ in args.s1_constant), S4D],
    arms=("constant",),
  )
  table = contrast(collected)
  studies = {}
  for part, path in ((S4D, args.s4d_config), (S1, args.s1_config)):
    config = load_study(path)
    known = {c.key: c for c in resolve_cells(config, args.base_seed)}
    studies[part] = (config, known)
  pairs = pair_rows(collected, studies, args.base_seed)
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(target, index=False)
  pairs.to_csv(args.out / "contrast_pairs.csv", index=False)
  print(f"{len(pairs)} pairs of cells read; tables written to {args.out}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
