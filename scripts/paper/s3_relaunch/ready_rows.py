"""How many observed responses the first forecast of each regression reads.

A check on S3's forecasting cells under ``min_history = 64``: every
regression of a cell -- each margin, each chain factor, both directions of
each vine pair -- forecasts a fitted row only once its window holds at least
``min_history`` observed responses, its own earlier responses that are not
missing. A regression's responses are missing where the regressions below it
were still warming up, so the first ready row moves up the cascade.

For one cell this refits the margins, the chain members and the vine members
as the runner does (same seeds, orders, structures and controls), without
scoring them, and reports per regression: the number of finite responses,
the ready rows, the first ready row and its count, and the smallest count
among the ready rows.

Usage::

    python ready_rows.py --config <study.toml> --backend tsicl --rep 3 --out <csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from npcc.core import RosenblattChaincop, RosenblattVinecop, draw_orders
from npcc.core._placement import resolve_device
from npcc.core.backends._history import OneStepMargin
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import (
  DGPS,
  _draw_structures,
  _fit_series,
  cell_seeds,
  copula_controls,
  member_seed,
  resolve_cells,
)

BASE_SEED = 317


def _ready(margin: object) -> dict[str, object]:
  """A one-step regression's ready rows and their observed-response counts."""
  assert isinstance(margin, OneStepMargin)
  target = margin._target
  rows = torch.arange(len(target), device=target.device)
  seen = margin._observed_before(rows)
  ready = target.isfinite() & (seen >= margin.min_history)
  first = int(rows[ready][0])
  return {
    "min_history": margin.min_history,
    "context_length": margin.context_length,
    "rows": len(target),
    "finite_responses": int(target.isfinite().sum()),
    "ready_rows": int(ready.sum()),
    "first_ready_row": first,
    "count_at_first_ready": int(seen[first]),
    "min_count_ready": int(seen[ready].min()),
  }


def main() -> None:
  """Refit one cell's regressions and write their ready-row counts."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--config", type=Path, required=True)
  parser.add_argument("--backend", required=True)
  parser.add_argument("--rep", type=int, required=True)
  parser.add_argument("--context-length", type=int, default=365)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  config = load_study(args.config)
  [cell] = [
    c
    for c in resolve_cells(config, BASE_SEED, reps=[args.rep])
    if c.backend == args.backend
    and c.d == 3
    and c.context_length == args.context_length
  ]
  device = resolve_device(None)
  seeds = cell_seeds(cell, config, BASE_SEED)
  timer = StepTimer(device, cell.axes())
  torch.manual_seed(seeds["torch"])
  fitted = _fit_series(cell, config, seeds, timer, device, DGPS)
  controls = copula_controls(config, cell, cell.backend, device)
  x = fitted.on_device(fitted.x)
  records: list[dict[str, object]] = []
  for j, margin in enumerate(fitted.margins):
    records.append({"regression": f"margin {j}", **_ready(margin)})
  seed = member_seed(cell, config, BASE_SEED, "chain")
  orders = draw_orders(cell.d, [seed + j for j in range(config.k_max)])
  for j, order in enumerate(orders):
    chain = RosenblattChaincop(order, device=device).fit(
      fitted.u, controls, x=x
    )
    for k, factor in enumerate(chain.factors_, start=2):
      name = f"chain {j} {list(order)} factor {k}"
      records.append({"regression": name, **_ready(factor)})
  seed = member_seed(cell, config, BASE_SEED, "vine")
  structures = _draw_structures(
    fitted.u_train, config.k_max, seed, timer, cell.backend, "vine"
  )
  for j, structure in enumerate(structures):
    vine = RosenblattVinecop(None, structure, device=device)
    vine.fit(fitted.u, controls, x=x)
    for tree, row in enumerate(vine.pair_copulas):
      for edge, pair in enumerate(row):
        for name, margin in (
          ("v|u", pair.v_given_ux_),
          ("u|v", pair.u_given_vx_),
        ):
          label = f"vine {j} tree {tree + 1} edge {edge} {name}"
          records.append({"regression": label, **_ready(margin)})
  table = pd.DataFrame(records).assign(cell=cell.key)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  table.to_csv(args.out, index=False)
  print(cell.key)
  print(table.drop(columns="cell").to_string(index=False))


if __name__ == "__main__":
  main()
