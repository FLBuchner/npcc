"""What evaluating the vine along all its orders adds to S5's averaged vine.

One evaluation of a fitted vine gives its averaged density and every edge's
two directional densities (``RosenblattVinecop.logpdf_by_direction``, whose
first value is ``logpdf`` itself: one cascade, one backend pass). The
density averaged over the removal orders is then ``mix_orders`` of the two
directions, tensor arithmetic that reads no regression. What the orders add
to an evaluation S5 timed is therefore that arithmetic, with the stacking
and logarithm of the directions the recording keeps: it does not depend on
the learner, and is timed here on the card S5 used, on each cell's own vine
structures and at its test size, for every member of the cell's mixture.

For each cell (``--cell``, under ``--s5``), the script reads the vine arm's
structures (``members``), its member count and test size (``pointwise``)
and the seconds S5 timed for evaluating the averaged mixture at the test
points (``timing``, step ``copula_eval``), then times the extra work
``--reps`` times on directional densities of the test size and writes, per
cell, the extra seconds of the mixture (members times the median per
member) and their share of S5's evaluation, to ``--out`` (CSV).

Usage::

    python scripts/paper/orders_timing/time_orders.py --s5 $R/s5-6e1ffd2 \\
      --cell KEY [--cell KEY ...] --out orders_timing.csv
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from npcc.core import RosenblattVinecop
from npcc.experiments.constant import structure_from_json


def read(cell: Path, name: str) -> pd.DataFrame:
  """A cell's table, parquet or CSV."""
  for suffix in (".parquet", ".csv"):
    path = cell / f"{name}{suffix}"
    if path.exists():
      if suffix == ".parquet":
        return pd.read_parquet(path)
      return pd.read_csv(path)
  raise FileNotFoundError(f"no {name} table in {cell}")


def extra_seconds(
  vine: RosenblattVinecop, n: int, reps: int, device: torch.device
) -> float:
  """The median seconds of the orders' extra work on one member, ``n`` points.

  The directions are recorded as one ``(n,)`` density per edge and
  direction; the work is stacking them, their logarithm and ``mix_orders``.
  """
  edges = len(vine._edges())
  gen = torch.Generator(device=device).manual_seed(0)
  forward = [
    torch.rand(n, generator=gen, device=device, dtype=torch.float64) + 0.5
    for _ in range(edges)
  ]
  reverse = [
    torch.rand(n, generator=gen, device=device, dtype=torch.float64) + 0.5
    for _ in range(edges)
  ]
  seconds = []
  for _ in range(reps + 1):
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    start = time.perf_counter()
    v_given_u = torch.log(torch.stack(forward))
    u_given_v = torch.log(torch.stack(reverse))
    vine.mix_orders(v_given_u, u_given_v)
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    seconds.append(time.perf_counter() - start)
  # The first pass warms the kernels up.
  return statistics.median(seconds[1:])


def main() -> None:
  """Time every cell and write the table."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--s5", type=Path, required=True)
  parser.add_argument("--cell", action="append", required=True)
  parser.add_argument("--reps", type=int, default=50)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.exists():
    parser.error(f"--out must be a new file; {args.out} exists")
  device = torch.device(args.device)
  card = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
  rows = []
  for key in args.cell:
    cell = args.s5 / "cells" / key
    members = read(cell, "members")
    vines = members[members["decomposition"].str.startswith("vine")]
    label = str(vines["decomposition"].iloc[0])
    vines = vines[vines["decomposition"] == label]
    timing = read(cell, "timing")
    mine = timing[timing["decomposition"] == label]
    averaged = float(mine.loc[mine["step"] == "copula_eval", "seconds"].sum())
    stored_on = sorted(set(mine["device_name"].dropna().astype(str)))
    pointwise = read(cell, "pointwise")
    pointwise = pointwise[pointwise["decomposition"] == label]
    k = int(pointwise["member"].nunique())
    n = int(pointwise["test_index"].nunique())
    per_member = []
    for text in vines["structure"]:
      vine = RosenblattVinecop(None, structure_from_json(text), device=device)
      per_member.append(extra_seconds(vine, n, args.reps, device))
    extra = statistics.median(per_member) * k
    rows.append(
      {
        "cell": key,
        "d": int(key.split("__d")[1].split("__")[0]),
        "arm": label,
        "members": k,
        "n_test": n,
        "averaged_eval_seconds": averaged,
        "stored_on": ";".join(stored_on),
        "orders_extra_seconds": extra,
        "share": extra / averaged,
        "timed_on": card,
        "reps": args.reps,
      }
    )
    print(rows[-1], flush=True)
  pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
  main()
