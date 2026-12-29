r"""The chain without covariates less the chain, paired, as Table S1-d reads.

``chain-noz`` is the cell's chain with the covariates left out of its
factors alone: the same orders, seeds and transforms. It is added to
finished cells with ``npcc-study --add-arm chain:noz --into <NEW>``, so
each ``--into`` folder holds that arm alone, and its ``manifest.json``
names the root it was added from, which holds the cell's chain. Every cell
finished (``DONE``) in an ``--into`` folder is paired with the chain of the
same key in that root; a cell the root has not finished, or whose two arms
were drawn in other orders, is refused.

It writes ``chain_noz.csv`` into ``--out``, a folder that must not hold
one: by DGP, ``d``, ``n``, margin backend and metric (``kl``, the joint
divergence, and ``copula_kl``, the copula's alone at the true transforms),
the mean over replicates of ``chain-noz``'s divergence less the chain's,
then pooled over ``n`` and the DGPs by ``d`` (``dgp = n = all``), then over
``d`` as well (:func:`~npcc.experiments.summary.simulation.paired_arm_table`).
A positive value says the covariates help the chain: it is their gain.
``beyond_2se`` says whether the mean is more than two standard errors from
zero, ``clear`` whether its 95% t interval on ``units - 1`` degrees of
freedom leaves zero out. Where the replicates do not all hold the same ``d``,
as in S1, whose ``d = 20`` has replicates 5-9 alone, the row pooled over
``d`` mixes the ``d`` with the replicates and is not to be read.
``cells.csv`` lists each cell paired and the root its chain was read from,
and ``units.csv`` each cell's gain by metric.

**A refitted chain.** Where an ``--into`` folder also holds the chain,
fitted again beside chain-noz in the same job (``--add-arm chain:noz
--add-arm chain``), the table reads chain-noz less the stored chain as
before, and adds chain-noz less that refit as ``refit_units``,
``refit_mean``, ``refit_se`` and ``refit_beyond_2se``; ``units.csv`` adds
``gain_refit``; and ``refit.csv`` gives, per cell and metric, how far the
refit's full-mixture log ratio is from the stored chain's over the test
points (``mean``, ``mean_abs``, ``max_abs``), with both chains' cards.

**Another design.** ``--compare`` names the ``--into`` folders of a study
whose cells share the seeds of these, such as S1's beside S4-d's: each cell
here is paired with that study's cell of the DGP ``--compare-dgp``, the same
``d``, ``n``, backend and replicate, and its recorded truth, training and
test seeds must be the same. ``design.csv`` then gives, by ``d``, ``n``,
backend and metric and pooled over ``d``, the mean over replicates of the
other study's gain less this one's.

Only counts are printed, so the tables of a study not yet read can be
written unseen.

Usage::

    python scripts/paper/chain_noz.py --into $R/chain-noz-s1-20261227/s1 \
      --into $R/chain-noz-s1-20261227/s1-vm2 --out summaries/s1_chain_noz
    python scripts/paper/chain_noz.py --into $R/chain-noz-s4d-20261227/s4d \
      --compare $R/chain-noz-s1-20261227/s1 \
      --compare $R/chain-noz-s1-20261227/s1-vm2 --compare-dgp vine \
      --out summaries/s4d_chain_noz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from npcc.experiments.summary.collect import log_mean_exp
from npcc.experiments.summary.simulation import (
  describe,
  full_scores,
  paired_arm_table,
  pool,
)

#: The arm read, and the arm it is read against.
ARM, VERSUS = "chain-noz", "chain"
#: The label the chain refitted beside chain-noz in an ``--into`` folder is
#: read under, apart from the stored chain.
REFIT = "chain-refit"
#: The pointwise column of each metric.
RATIOS = {"kl": "log_ratio", "copula_kl": "copula_log_ratio"}
#: What pairs a cell with its other design's: all but the DGP.
PAIR = ("d", "n", "backend", "rep", "metric")
#: The seeds two paired cells must share, from their ``cells`` tables.
SEEDS = ("truth_seed", "train_seed", "test_seed")


def read_table(cell: Path, name: str) -> pd.DataFrame:
  """A cell's table, parquet or CSV; empty where it holds neither."""
  if (cell / f"{name}.parquet").exists():
    return pd.read_parquet(cell / f"{name}.parquet")
  if (cell / f"{name}.csv").exists():
    return pd.read_csv(cell / f"{name}.csv")
  return pd.DataFrame()


def source_of(into: Path) -> Path:
  """The root an ``--into`` folder's arms were added from."""
  manifest = into / "manifest.json"
  if not manifest.exists():
    raise SystemExit(
      f"--into must name a folder written by npcc-study --into, holding "
      f"manifest.json; got {into}"
    )
  return Path(json.loads(manifest.read_text())["source"])


def orders(members: pd.DataFrame, label: str) -> dict[str, list[str]]:
  """Each copula backend's member orders of the arm ``label``, in order."""
  mine = members[members["decomposition"] == label].sort_values("member")
  return {
    str(backend): frame["order"].astype(str).tolist()
    for backend, frame in mine.groupby("copula_backend", sort=True)
  }


def pair_cell(added: Path, stored: Path) -> pd.DataFrame:
  """Both arms' ``scores`` rows of one cell, the chain's from ``stored``."""
  if not (stored / "DONE").exists():
    raise SystemExit(
      f"the chain of {added.name} must be finished in its source root; "
      f"got no DONE in {stored}"
    )
  noz = orders(read_table(added, "members"), ARM)
  chain = orders(read_table(stored, "members"), VERSUS)
  if not noz or noz != {b: chain.get(b) for b in noz}:
    raise SystemExit(
      f"{ARM} of cell {added.name} must draw the chain's orders; got "
      f"{noz} against {chain}"
    )
  mine = read_table(added, "scores")
  theirs = read_table(stored, "scores")
  refit = mine[mine["decomposition"] == VERSUS].assign(decomposition=REFIT)
  frame = pd.concat(
    [
      mine[mine["decomposition"] == ARM],
      refit,
      theirs[
        (theirs["decomposition"] == VERSUS)
        & theirs["copula_backend"].isin(list(noz))
      ],
    ],
    ignore_index=True,
  )
  return frame


def mixture(pointwise: pd.DataFrame, label: str, column: str) -> np.ndarray:
  """The full mixture's log ratio of the arm ``label`` at each test point."""
  mine = pointwise[pointwise["decomposition"] == label]
  wide = mine.pivot(index="member", columns="test_index", values=column)
  return log_mean_exp(wide.sort_index().to_numpy(dtype=np.float64))


def refit_record(added: Path, stored: Path) -> list[dict[str, object]]:
  """How far the chain refitted beside chain-noz is from the stored one.

  Per metric, over the test points, the mean, mean absolute and largest
  absolute change of the full mixture's log ratio, with both chains' cards;
  empty where the folder holds no refitted chain.
  """
  mine = read_table(added, "pointwise")
  if mine.empty or not (mine["decomposition"] == VERSUS).any():
    return []
  theirs = read_table(stored, "pointwise")
  cards = {}
  for name, cell in (("refit", added), ("stored", stored)):
    timing = read_table(cell, "timing")
    chain = timing.loc[timing["decomposition"] == VERSUS, "device_name"]
    cards[name] = ",".join(sorted(set(chain.astype(str))))
  rows: list[dict[str, object]] = []
  for metric, column in RATIOS.items():
    shift = mixture(mine, VERSUS, column) - mixture(theirs, VERSUS, column)
    rows.append(
      {
        "cell": added.name,
        "metric": metric,
        "points": int(shift.size),
        "mean": float(shift.mean()),
        "mean_abs": float(np.abs(shift).mean()),
        "max_abs": float(np.abs(shift).max()),
        "card_refit": cards["refit"],
        "card_stored": cards["stored"],
      }
    )
  return rows


def collect(
  intos: list[Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Both arms' scores over the ``--into`` folders, the cells, the refits."""
  frames: list[pd.DataFrame] = []
  cells: list[dict[str, str]] = []
  refits: list[dict[str, object]] = []
  for into in intos:
    source = source_of(into)
    for added in sorted((into / "cells").glob("*")):
      if not (added / "DONE").exists():
        continue
      if added.name in {c["cell"] for c in cells}:
        raise SystemExit(
          f"cell {added.name} must be in one --into folder; got another copy "
          f"in {into}"
        )
      stored = source / "cells" / added.name
      frames.append(pair_cell(added, stored))
      refits.extend(refit_record(added, stored))
      cells.append(
        {"cell": added.name, "into": str(into), "source": str(source)}
      )
  if not frames:
    raise SystemExit("--into must hold a finished cell; got none")
  scores = pd.concat(frames, ignore_index=True)
  return scores, pd.DataFrame(cells), pd.DataFrame(refits)


def units(scores: pd.DataFrame) -> pd.DataFrame:
  """Each cell's gain, chain-noz's divergence less the chain's, by metric."""
  full = full_scores(scores)
  keys = ["cell", "dgp", *PAIR]
  wide = full.pivot_table(
    index=keys, columns="arm", values="value", aggfunc="first"
  ).reset_index()
  wide["gain"] = wide[ARM] - wide[VERSUS]
  if REFIT in wide.columns:
    wide["gain_refit"] = wide[ARM] - wide[REFIT]
  extra = ["gain_refit"] if "gain_refit" in wide.columns else []
  return wide[[*keys, "gain", *extra]].dropna(subset=["gain"])


def seeds(cells: pd.DataFrame) -> pd.DataFrame:
  """Each paired cell's recorded seeds, from its source root."""
  rows = []
  for cell, source in zip(cells["cell"], cells["source"], strict=True):
    table = read_table(Path(source) / "cells" / cell, "cells")
    if table.empty or not set(SEEDS) <= set(table.columns):
      raise SystemExit(
        f"cell {cell} must record its seeds {list(SEEDS)} in its cells "
        f"table to be paired across designs; got none in {source}"
      )
    rows.append({"cell": cell, **table.iloc[0][list(SEEDS)].to_dict()})
  return pd.DataFrame(rows)


def design(
  mine: pd.DataFrame,
  theirs: pd.DataFrame,
  my_cells: pd.DataFrame,
  their_cells: pd.DataFrame,
  dgp: str,
) -> pd.DataFrame:
  """The other design's gain less this one's, paired by replicate."""
  mine = mine[["cell", "dgp", *PAIR, "gain"]]
  theirs = theirs.loc[theirs["dgp"] == dgp, ["cell", "dgp", *PAIR, "gain"]]
  paired = mine.merge(
    theirs, on=list(PAIR), suffixes=("", "_other"), validate="one_to_one"
  )
  if paired.empty:
    raise SystemExit(
      f"--compare must hold cells of DGP {dgp!r} pairing these; got none"
    )
  mine_seeds = seeds(my_cells).set_index("cell")
  their_seeds = seeds(their_cells).set_index("cell")
  for cell, other in zip(paired["cell"], paired["cell_other"], strict=True):
    a, b = mine_seeds.loc[cell], their_seeds.loc[other]
    if not a.equals(b):
      raise SystemExit(
        f"cell {cell} must share its seeds with {other}; got "
        f"{a.to_dict()} against {b.to_dict()}"
      )
  paired["diff"] = paired["gain_other"] - paired["gain"]
  paired = paired.assign(design=dgp)
  by = ["d", "n", "backend", "metric", "design"]
  entries = describe(paired, by, "diff")
  pooled = pool(paired, [c for c in by if c != "d"], "diff").assign(d="all")
  table = pd.concat(
    [entries.assign(cells=entries["units"]), pooled], ignore_index=True
  )
  table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  return table


def with_clear(table: pd.DataFrame) -> pd.DataFrame:
  """``table`` with ``clear``, its 95% t interval's verdict, by the 2-SE one."""
  quantile = stats.t.ppf(0.975, table["units"] - 1)
  table = table.copy()
  after = list(table.columns).index("beyond_2se") + 1
  table.insert(after, "clear", table["mean"].abs() > quantile * table["se"])
  return table


def with_refit(table: pd.DataFrame, refit: pd.DataFrame) -> pd.DataFrame:
  """``table`` with chain-noz less the refitted chain as ``refit_*`` columns."""
  keys = ["dgp", "d", "n", "backend", "metric", "arm"]
  columns = ["units", "mean", "se", "beyond_2se"]
  block = refit[[*keys, *columns]].rename(
    columns={c: f"refit_{c}" for c in columns}
  )
  for frame in (table, block):
    for column in ("d", "n"):
      frame[column] = frame[column].astype(str)
  return table.merge(block, on=keys, how="left", validate="one_to_one")


def main(argv: list[str] | None = None) -> int:
  """Write the tables into ``--out``; print counts alone."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--into", type=Path, action="append", required=True)
  parser.add_argument("--compare", type=Path, action="append", default=[])
  parser.add_argument("--compare-dgp", default=None)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  if bool(args.compare) != (args.compare_dgp is not None):
    parser.error("--compare and --compare-dgp must be given together")
  target = args.out / "chain_noz.csv"
  if target.exists():
    raise SystemExit(
      f"--out must not hold a chain_noz.csv already; got {target}. Write "
      "into a new folder."
    )
  scores, cells, refits = collect(args.into)
  full = full_scores(scores)
  table = with_clear(paired_arm_table(full, ARM, VERSUS))
  entries = table[table["dgp"] != "all"]
  if entries.empty:
    raise SystemExit("--into must hold a cell whose chain-noz pairs; got none")
  if (full["decomposition"] == REFIT).any():
    table = with_refit(table, paired_arm_table(full, ARM, REFIT))
  gains = units(scores)
  compared = None
  if args.compare:
    their_scores, their_cells, _ = collect(args.compare)
    compared = design(
      gains, units(their_scores), cells, their_cells, args.compare_dgp
    )
  args.out.mkdir(parents=True, exist_ok=True)
  table.to_csv(target, index=False)
  cells.to_csv(args.out / "cells.csv", index=False)
  gains.to_csv(args.out / "units.csv", index=False)
  if not refits.empty:
    refits.to_csv(args.out / "refit.csv", index=False)
    print(f"refit record of {refits['cell'].nunique()} cells: refit.csv")
  print(
    f"{len(cells)} cells paired; {len(entries)} entries of "
    f"{int(entries['units'].min())} to {int(entries['units'].max())} "
    f"replicates; written to {target}"
  )
  if compared is not None:
    compared.to_csv(args.out / "design.csv", index=False)
    rows = compared[compared["d"] != "all"]
    print(
      f"design: {len(rows)} entries of {int(rows['units'].min())} to "
      f"{int(rows['units'].max())} replicates paired with "
      f"{args.compare_dgp}; written to {args.out / 'design.csv'}"
    )
  return 0


if __name__ == "__main__":
  sys.exit(main())
