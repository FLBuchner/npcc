r"""S4-d's constant copulas against the chain, and against the true vine.

S4-d's truth is a simplified vine whose pair copulas do not move with the
covariates. ``--constant`` names the folder the constant pass wrote for its
cells (``python -m npcc.experiments.study.constant --out``,
``scripts/paper/constant_copulas/s4d_vm2.sh``), whose cells hold the run's
arms and the constant copulas; ``--noz`` the folder ``chain-noz`` was added
into, whose ``manifest.json`` names the run. Nothing is fitted: every number
is read from the stored tables, or evaluated from a stored fit or from the
truth, which is drawn again from ``--config`` and ``--base-seed`` and must
give the copula log densities the cells stored.

It writes into ``--out``, a folder that must not hold ``levels.csv``:

- ``levels.csv``: by ``d``, metric and arm, the mean divergence over the
  replicates and its SE, at the full mixture and test design. The metric is
  ``kl`` (joint, every arm on the same fitted margins) or ``copula_kl`` (the
  copula's alone at the true transforms). ``constant-vine`` is the
  equal-weight mixture of its members; ``constant-vine-member-<j>`` is member
  ``j`` alone, ``0`` on Dissmann's structure and the others on the weighted
  random ones. ``reference-true-copula`` is no estimator: it is the true
  copula evaluated at the fitted transforms, every argument clamped as the
  constant vine's are (``kl`` alone, since at the true transforms its
  divergence is zero).
- ``paired.csv``: ``arm`` less ``versus``, paired within a replicate, so that a
  positive value says ``versus`` is the closer to the truth: each constant
  copula, and Dissmann's member alone, less the chain; and, in ``kl``, the true
  copula at the fitted transforms less the chain, less ``chain-noz`` and less
  the constant vine. ``beyond_2se`` says whether the mean is more than two SE
  from zero; ``t`` is the mean over its SE, and ``clear`` whether the 95% t
  interval, with ``units - 1`` degrees of freedom, leaves zero out;
  ``versus_closer`` counts the replicates where ``versus`` is the closer, and
  ``same_sign`` those whose difference has the mean's sign.
- ``units.csv``: each cell's divergence, by arm and metric.
- ``structure.csv``: per cell, the true first tree's sum of absolute
  Kendall's taus at the true transforms of the test points, that of the
  spanning tree with the largest one, and the edges the two share
  (``heaviest_shared``); then the constant vine's Dissmann member's columns of
  ``members.csv``, and in how many of its members the whole structure is the
  true one (``members_true``).
- ``members.csv``: per member of the constant vine, the first-tree edges and
  the pairs (of every tree, with the same conditioning set) it shares with
  the true vine; on the shared pairs, how many have the true family and, of
  those, the true rotation; on the shared first-tree pairs, the mean absolute
  Kendall's tau, fitted and true; and the member's own divergences.
- ``edges.csv``: per shared pair, the true family, rotation and Kendall's
  tau, and the fitted ones; ``rotation`` is given in the variable order of
  the true pair. ``rotation_same`` is missing where the families differ, and
  for the Frank and Gaussian copulas, which have no rotation, it compares the
  sign of the dependence.
- ``checks.csv``: per cell, the members rebuilt from their stored pair
  copulas (one with a TLL pair cannot be: its values are not stored) and the
  largest gap between their log densities and the stored ones; the largest gap
  between the truth's copula log density and the true vine's through the
  constant vine's own recursion, with its clamp (``true_vine_gap``) and with
  one at ``1e-10`` (``true_vine_gap_loose``); the points where the first gap
  passes ``1e-9`` (``true_vine_points``); and the test points with a transform
  the clamp moves, fitted and true.

Usage::

    python scripts/paper/s4d_constant.py \
      --constant $R/constant-s4d-20261227 \
      --noz $R/chain-noz-s4d-20261227/s4d \
      --config configs/study_s4d.toml --base-seed 317 \
      --out summaries/s4d_constant
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyvinecopulib as pv
from scipy import stats
from scipy.sparse.csgraph import minimum_spanning_tree

from npcc.experiments._study import read_table
from npcc.experiments.constant import TreeVine, structure_from_json
from npcc.experiments.dgps import VineDGP
from npcc.experiments.dgps._pairs import bicop_and_sign, tau_to_parameter
from npcc.experiments.study.config import Cell, StudyConfig, load_study
from npcc.experiments.study.constant import clipped_points, true_design
from npcc.experiments.study.runner import (
  DGPS,
  cell_seeds,
  draw_truth,
  resolve_cells,
)
from npcc.experiments.summary.simulation import describe, full_scores

#: The constant copulas, each read against :data:`VERSUS`.
CONSTANTS = ("constant-vine", "constant-gaussian", "constant-tll-vine")
#: A constant vine's member alone, by its index; ``0`` is Dissmann's.
MEMBER = "constant-vine-member-"
#: The arm every constant copula is read against.
VERSUS = "chain"
#: The arm read from ``--noz``.
NOZ = "chain-noz"
#: The true copula at the fitted transforms, a reference and no estimator.
TRUE = "reference-true-copula"
#: The families without a rotation: a negated parameter stands for one.
ROTATIONLESS = ("frank", "gaussian")
#: How far the truth drawn again may put a copula log density from the
#: stored one, relative to ``1 + |stored|``.
TRUTH_TOL = 1e-6
#: A clamp that moves no argument the study's points reach.
LOOSE = 1e-10
#: The gap past which a point's log density counts as moved by the clamp.
MOVED = 1e-9
#: The pointwise column of each metric.
RATIOS = {"kl": "log_ratio", "copula_kl": "copula_log_ratio"}

#: A pair of a vine: its two variables and its conditioning set.
Pair = tuple[frozenset[int], frozenset[int]]


def any_table(folder: Path, name: str) -> pd.DataFrame:
  """A cell's table, parquet or CSV."""
  fmt = "parquet" if (folder / f"{name}.parquet").exists() else "csv"
  return read_table(folder / name, fmt)


def pairs_of(
  structure: pv.RVineStructure,
) -> dict[Pair, tuple[int, int, int, int]]:
  """Each pair's tree, edge and two variables in their stored order."""
  order = [int(v) for v in structure.order]
  out: dict[Pair, tuple[int, int, int, int]] = {}
  for tree in range(int(structure.trunc_lvl)):
    for edge in range(len(order) - 1 - tree):
      a, b = order[edge], int(structure.struct_array(tree, edge))
      given = frozenset(
        int(structure.struct_array(t, edge)) for t in range(tree)
      )
      out[frozenset({a, b}), given] = (tree, edge, a, b)
  return out


def first_tree(structure: pv.RVineStructure) -> set[frozenset[int]]:
  """The variable pairs of a structure's first tree."""
  return {variables for variables, given in pairs_of(structure) if not given}


def turned(rotation: int) -> int:
  """The rotation of a pair copula once its two variables are swapped."""
  return {90: 270, 270: 90}.get(rotation, rotation)


def tau_matrix(u: np.ndarray) -> np.ndarray:
  """The absolute Kendall's taus of the columns of ``u``, zero diagonal."""
  d = u.shape[1]
  out = np.zeros((d, d))
  for i in range(d):
    for j in range(i):
      out[i, j] = out[j, i] = abs(float(stats.kendalltau(u[:, i], u[:, j])[0]))
  return out


def heaviest_tree(weights: np.ndarray) -> set[frozenset[int]]:
  """The spanning tree of the largest total weight, on variables 1 to d."""
  rows, columns = minimum_spanning_tree(1.0 - weights).nonzero()
  return {
    frozenset({int(i) + 1, int(j) + 1})
    for i, j in zip(rows, columns, strict=True)
  }


def weight(tree: set[frozenset[int]], weights: np.ndarray) -> float:
  """The total weight of a tree's edges."""
  return float(sum(weights[min(e) - 1, max(e) - 1] for e in tree))


def vine_truth(config: StudyConfig, cell: Cell, base_seed: int) -> VineDGP:
  """A cell's true vine, drawn again; refused if it moves with ``x``."""
  seed = cell_seeds(cell, config, base_seed)["truth"]
  truth = draw_truth(cell, seed, DGPS)
  if not isinstance(truth, VineDGP) or any(
    edge.shape != "constant" for row in truth.edges for edge in row
  ):
    raise SystemExit(
      f"the truth of cell {cell.key} must be a vine with constant dependence; "
      f"got {type(truth).__name__} of kind {cell.dgp.kind!r}"
    )
  return truth


def true_tau(truth: VineDGP, tree: int, edge: int) -> float:
  """The Kendall's tau of a true pair, the same at every covariate value."""
  return float(truth.edge_tau(tree, edge, np.zeros(1), np.zeros((1, tree)))[0])


def true_copulas(truth: VineDGP) -> tuple[tuple[pv.Bicop, ...], ...]:
  """The true pair copulas, by tree and edge."""
  out = []
  for tree, row in enumerate(truth.edges):
    copulas = []
    for edge, spec in enumerate(row):
      bicop, sign = bicop_and_sign(spec.family, spec.rotation)
      size = np.array(abs(true_tau(truth, tree, edge)))
      theta = sign * float(tau_to_parameter(spec.family, size))
      bicop.parameters = np.array([[theta]])
      copulas.append(bicop)
    out.append(tuple(copulas))
  return tuple(out)


def stored_copula(row: pd.Series) -> pv.Bicop | None:
  """A stored pair copula; ``None`` for TLL, whose values are not stored."""
  family = str(row["family"])
  if family == "tll":
    return None
  if family == "indep":
    return pv.Bicop()
  values = [float(row[c]) for c in ("p1", "p2", "p3") if pd.notna(row[c])]
  return pv.Bicop(
    pv.BicopFamily.__members__[family],
    rotation=int(row["rotation"]),
    parameters=np.array(values).reshape(-1, 1),
  )


def read_noz(noz: Path, key: str, chain: pd.DataFrame) -> pd.DataFrame:
  """The ``chain-noz`` scores of a cell, added beside this very chain."""
  added = noz / "cells" / key
  if not (added / "DONE").exists():
    raise SystemExit(f"--noz must hold cell {key}, finished; got none in {noz}")
  source = Path(json.loads((noz / "manifest.json").read_text())["source"])
  stored = full_scores(any_table(source / "cells" / key, "scores"))
  stored = stored[stored["arm"] == VERSUS].set_index("metric")["value"]
  mine = chain.set_index("metric")["value"]
  if not stored.sort_index().equals(mine.sort_index()):
    raise SystemExit(
      f"the chain of cell {key} must be the same in --constant and in the "
      f"root --noz was added from; got {mine.to_dict()} against "
      f"{stored.to_dict()}"
    )
  frame = full_scores(any_table(added, "scores"))
  return frame[frame["arm"] == NOZ]


def shared_pairs(
  truth: VineDGP,
  structures: Mapping[int, pv.RVineStructure],
  pairs: pd.DataFrame,
) -> pd.DataFrame:
  """Every pair each fitted vine shares with the true one, fitted and true.

  ``structures`` gives each member's structure and ``pairs`` the members'
  stored pair copulas, by ``member``, ``tree`` and ``edge``.
  """
  true_pairs = pairs_of(truth.structure)
  out: list[dict[str, object]] = []
  for member, structure in sorted(structures.items()):
    mine = pairs_of(structure)
    rows = pairs[pairs["member"] == member]
    stored = rows.set_index(["tree", "edge"])
    for pair, (tree, edge, a, b) in true_pairs.items():
      if pair not in mine:
        continue
      my_tree, my_edge, my_a, _ = mine[pair]
      row = stored.loc[(my_tree, my_edge)]
      spec = truth.edges[tree][edge]
      size = true_tau(truth, tree, edge)
      bicop, family = stored_copula(row), str(row["family"])
      tau = float("nan") if bicop is None else float(bicop.tau)
      rotation = None if pd.isna(row["rotation"]) else int(row["rotation"])
      if rotation is not None and my_a != a:
        rotation = turned(rotation)
      same = family == spec.family
      agrees = (
        bool(np.sign(tau) == np.sign(size))
        if family in ROTATIONLESS
        else rotation == spec.rotation
      )
      out.append(
        {
          "member": member,
          "tree": tree + 1,
          "variables": f"{a},{b}",
          "given": ",".join(str(v) for v in sorted(pair[1])),
          "true_family": spec.family,
          "true_rotation": spec.rotation,
          "true_tau": size,
          "family": family,
          "rotation": rotation,
          "tau": tau,
          "family_same": same,
          "rotation_same": agrees if same else None,
        }
      )
  return pd.DataFrame(out)


class CellRead:
  """One cell's stored tables and its truth, drawn again.

  Parameters
  ----------
  folder : pathlib.Path
      The cell's folder in ``--constant``.
  config : StudyConfig
      Its study.
  cell : Cell
      The cell, its truth resolved.
  base_seed : int
      The run's base seed.
  """

  def __init__(
    self, folder: Path, config: StudyConfig, cell: Cell, base_seed: int
  ) -> None:
    self.folder, self.cell = folder, cell
    self.truth = vine_truth(config, cell, base_seed)
    points = any_table(folder, "points").sort_values("test_index")
    self.u_true, redrawn = true_design(config, cell, base_seed)
    stored = points["true_copula_logpdf"].to_numpy(dtype=np.float64)
    gap = np.abs(redrawn - stored) / (1.0 + np.abs(stored))
    if not gap.max() <= TRUTH_TOL:
      raise SystemExit(
        f"the truth of cell {cell.key}, drawn again, must give the copula log "
        f"densities the cell stored; got a relative gap of {gap.max()}"
      )
    self.true_logs = stored
    u = points[[f"u_{j}" for j in range(cell.d)]]
    self.u_fit = u.to_numpy(dtype=np.float64)
    margin = points["margin_logpdf"] - points["true_logpdf"]
    self.margin_ratio = margin.to_numpy(dtype=np.float64)
    pointwise = any_table(folder, "pointwise")
    self.ratios = pointwise[
      (pointwise["decomposition"] == "constant")
      & (pointwise["copula_backend"] == "vine")
    ]
    pairs = any_table(folder, "constant_pairs")
    self.pairs = pairs[pairs["copula_backend"] == "vine"]
    members = any_table(folder, "members")
    members = members[
      (members["decomposition"] == "constant")
      & (members["copula_backend"] == "vine")
    ]
    self.structures = {
      int(member): structure_from_json(str(text))
      for member, text in zip(
        members["member"], members["structure"], strict=True
      )
    }

  def member_ratios(self, member: int, column: str) -> np.ndarray:
    """A member's stored log ratios to the truth, by test point."""
    mine = self.ratios[self.ratios["member"] == member]
    values = mine.sort_values("test_index")[column]
    return values.to_numpy(dtype=np.float64)

  def rebuilt(self, member: int) -> TreeVine | None:
    """A member from its stored pairs; ``None`` where one is TLL."""
    rows = self.pairs[self.pairs["member"] == member]
    stored = rows.set_index(["tree", "edge"])
    trees = []
    for tree in range(self.cell.d - 1):
      copulas = []
      for edge in range(self.cell.d - 1 - tree):
        bicop = stored_copula(stored.loc[(tree, edge)])
        if bicop is None:
          return None
        copulas.append(bicop)
      trees.append(tuple(copulas))
    return TreeVine(self.structures[member], tuple(trees))

  def units(self, noz: Path) -> pd.DataFrame:
    """The divergence of every arm, by metric."""
    full = full_scores(any_table(self.folder, "scores"))
    kept = full[full["arm"].isin([VERSUS, *CONSTANTS, "independence"])]
    added = read_noz(noz, self.cell.key, full[full["arm"] == VERSUS])
    rows = [
      {
        "arm": f"{MEMBER}{member}",
        "metric": metric,
        "value": -float(self.member_ratios(member, column).mean()),
      }
      for member in sorted(self.structures)
      for metric, column in RATIOS.items()
    ]
    vine = TreeVine(self.truth.structure, true_copulas(self.truth))
    joint = vine.logpdf(self.u_fit) + self.margin_ratio
    rows.append({"arm": TRUE, "metric": "kl", "value": -float(joint.mean())})
    columns = ["arm", "metric", "value"]
    return pd.concat(
      [kept[columns], added[columns], pd.DataFrame(rows)], ignore_index=True
    )

  def edges(self) -> pd.DataFrame:
    """Every pair a member shares with the true vine, fitted against true."""
    return shared_pairs(self.truth, self.structures, self.pairs)

  def members(self, edges: pd.DataFrame) -> pd.DataFrame:
    """Each member's agreement with the true vine, and its divergences."""
    d = self.cell.d
    rows = []
    for member in sorted(self.structures):
      mine = edges[edges["member"] == member]
      first = mine[mine["tree"] == 1]
      rows.append(
        {
          "member": member,
          "first_tree_shared": len(first),
          "first_tree_edges": d - 1,
          "pairs_shared": len(mine),
          "pairs": d * (d - 1) // 2,
          "families_same": int(mine["family_same"].sum()),
          "rotations_same": int(
            mine["rotation_same"].dropna().astype(bool).sum()
          ),
          "first_tree_tau": float(first["tau"].abs().mean()),
          "first_tree_true_tau": float(first["true_tau"].abs().mean()),
          **{
            metric: -float(self.member_ratios(member, column).mean())
            for metric, column in RATIOS.items()
          },
        }
      )
    return pd.DataFrame(rows)

  def structure(self, members: pd.DataFrame) -> pd.DataFrame:
    """The true first tree against the heaviest one, and Dissmann's."""
    weights = tau_matrix(self.u_true)
    true, heaviest = first_tree(self.truth.structure), heaviest_tree(weights)
    first = members.drop(columns=["member", *RATIOS]).to_dict("records")[0]
    row = {
      "tau_sum_true_tree": weight(true, weights),
      "tau_sum_heaviest_tree": weight(heaviest, weights),
      "heaviest_shared": len(true & heaviest),
      **first,
      "members_true": int((members["pairs_shared"] == members["pairs"]).sum()),
    }
    return pd.DataFrame([row])

  def checks(self) -> pd.DataFrame:
    """The stored fits and the true vine through the one recursion."""
    gaps = [0.0]
    count = 0
    for member in sorted(self.structures):
      vine = self.rebuilt(member)
      if vine is None:
        continue
      count += 1
      joint = vine.logpdf(self.u_fit) + self.margin_ratio
      copula = vine.logpdf(self.u_true) - self.true_logs
      for logs, column in ((joint, "log_ratio"), (copula, "copula_log_ratio")):
        gaps.append(
          float(np.abs(logs - self.member_ratios(member, column)).max())
        )
    copulas = true_copulas(self.truth)
    clamped = TreeVine(self.truth.structure, copulas).logpdf(self.u_true)
    loose = TreeVine(self.truth.structure, copulas, eps=LOOSE)
    gap = np.abs(clamped - self.true_logs)
    row = {
      "members_rebuilt": count,
      "rebuilt_gap": max(gaps),
      "true_vine_gap": float(gap.max()),
      "true_vine_gap_loose": float(
        np.abs(loose.logpdf(self.u_true) - self.true_logs).max()
      ),
      "true_vine_points": int((gap > MOVED).sum()),
      "test_points": len(self.u_fit),
      "clipped_fitted": clipped_points(self.u_fit),
      "clipped_true": clipped_points(self.u_true),
    }
    return pd.DataFrame([row])


def read_cell(
  folder: Path, noz: Path, config: StudyConfig, cell: Cell, base_seed: int
) -> dict[str, pd.DataFrame]:
  """One cell's rows of every table but the summaries over replicates."""
  read = CellRead(folder, config, cell, base_seed)
  edges = read.edges()
  members = read.members(edges)
  out = {
    "units": read.units(noz),
    "structure": read.structure(members),
    "members": members,
    "edges": edges,
    "checks": read.checks(),
  }
  for frame in out.values():
    keys = (("cell", cell.key), ("d", cell.d), ("rep", cell.rep))
    for at, (name, value) in enumerate(keys):
      frame.insert(at, name, value)
  return out


def clear(table: pd.DataFrame) -> pd.Series:
  """Whether each mean's 95% t interval, on ``units - 1`` df, omits zero."""
  quantile = stats.t.ppf(0.975, table["units"] - 1)
  return table["mean"].abs() > quantile * table["se"]


def paired(
  units: pd.DataFrame, comparisons: Sequence[tuple[str, str]]
) -> pd.DataFrame:
  """Each arm less the one it is read against, over the replicates.

  A metric enters a comparison where some cell holds both arms in it, and
  must then hold both in every cell.
  """
  wide = units.pivot(
    index=["d", "metric", "cell"], columns="arm", values="value"
  )
  frames = []
  for arm, versus in comparisons:
    both = wide.reindex(columns=[arm, versus])
    held = both.notna().all(axis=1).groupby(level="metric").agg(["any", "all"])
    metrics = held.index[held["any"]]
    if not len(metrics) or not held.loc[metrics, "all"].all():
      raise SystemExit(
        f"every cell must hold {arm} and {versus} in the metrics they are "
        f"compared in; got some that lack one"
      )
    kept = both[both.index.get_level_values("metric").isin(metrics)]
    diff = (kept[arm] - kept[versus]).rename("diff").reset_index()
    frames.append(diff.assign(arm=arm, versus=versus))
  rows = pd.concat(frames, ignore_index=True)
  by = ["d", "metric", "arm", "versus"]
  table = describe(rows, by, "diff")
  table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  table["t"] = table["mean"] / table["se"]
  table["clear"] = clear(table)
  closer = rows.assign(versus_closer=rows["diff"] > 0.0)
  counts = closer.groupby(by, as_index=False)["versus_closer"].sum()
  table = table.merge(counts, on=by, validate="one_to_one")
  ahead = table["versus_closer"]
  table["same_sign"] = ahead.where(table["mean"] > 0.0, table["units"] - ahead)
  return table


def finished_cells(
  constant: Path, config_path: Path, base_seed: int
) -> tuple[StudyConfig, list[tuple[Path, Cell]]]:
  """The study, and each finished cell's folder with the cell itself."""
  config = load_study(config_path)
  cells = {c.key: c for c in resolve_cells(config, base_seed)}
  done = sorted(p.parent for p in (constant / "cells").glob("*/DONE"))
  unknown = [p.name for p in done if p.name not in cells]
  if not done or unknown:
    raise SystemExit(
      f"--constant must hold finished cells of {config_path}; got "
      f"{len(done)}, of which not its own: {unknown}"
    )
  return config, [(p, cells[p.name]) for p in done]


def main(argv: list[str] | None = None) -> int:
  """Write the tables into ``--out``; print counts alone."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--constant", type=Path, required=True)
  parser.add_argument("--noz", type=Path, required=True)
  parser.add_argument("--config", type=Path, required=True)
  parser.add_argument("--base-seed", type=int, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  target = args.out / "levels.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a levels.csv already; got {target}. Write into a "
      "new folder."
    )
  config, done = finished_cells(args.constant, args.config, args.base_seed)
  parts = [
    read_cell(folder, args.noz, config, cell, args.base_seed)
    for folder, cell in done
  ]
  tables = {
    name: pd.concat(
      [part[name] for part in parts], ignore_index=True
    ).sort_values(["d", "rep"], kind="stable")
    for name in parts[0]
  }
  tables["levels"] = describe(tables["units"], ["d", "metric", "arm"])
  comparisons = [(arm, VERSUS) for arm in (*CONSTANTS, f"{MEMBER}0")]
  comparisons += [(TRUE, arm) for arm in (VERSUS, NOZ, CONSTANTS[0])]
  tables["paired"] = paired(tables["units"], comparisons)
  args.out.mkdir(parents=True, exist_ok=True)
  for name, table in tables.items():
    table.to_csv(args.out / f"{name}.csv", index=False)
  print(f"{len(done)} cells read; tables written to {args.out}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
