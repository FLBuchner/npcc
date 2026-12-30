r"""The spread of a d = 3 vine's tree-2 arguments, training against test.

A check on S3's forecasting cells, asked before the vine fix is chosen: the
one pair of tree 2 is fitted on the tree-1 h-values the fit cascade hands it,
each forecast prequentially, and scored at the test days on what the
evaluation hands it. If the two differed in spread, the pair would be
queried off the scale it was fitted on.

For one cell (a study config, a backend, a replicate, L), this refits the
cell's margins and its vine arm exactly as the runner does (same seeds,
members and controls) and reports, per vine member and per argument of the
tree-2 pair, the standard deviation of ``Phi^{-1}(h)``:

- ``train``: the h-values the pair was fitted on, at the training rows,
  all of them and with the first 365 rows left out (the warm-up);
- ``test_fitted``: the same prequential h-values at the test rows, the ones
  the cell's test density reads (``fitted_logpdf``);
- ``test_cascade``: the evaluation cascade's arguments at the test rows,
  each test step's own forecast (``forecast_at``), at the margins' test
  transforms and at the true ones.

Usage::

    python tree2_spread.py --config <study.toml> --backend tsicl --rep 3 \
      --context-length 365 --out <csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from npcc.core import RosenblattBicop, RosenblattVinecop, forecast_at
from npcc.core._placement import resolve_device
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import (
  DGPS,
  _fit_members,
  _fit_series,
  cell_seeds,
  member_seed,
  resolve_cells,
)

BASE_SEED = 317
WARM_UP = 365
EPS = 1e-6

_fit = RosenblattBicop.fit


def _recording_fit(
  self: RosenblattBicop,
  u: torch.Tensor,
  /,
  *args: Any,  # noqa: ANN401 - forwarded to fit untouched
  **kwargs: Any,  # noqa: ANN401 - forwarded to fit untouched
) -> RosenblattBicop:
  """Fit as usual, keeping the arguments the pair was fitted on."""
  self.train_args = torch.as_tensor(u).detach().clone()
  return _fit(self, u, *args, **kwargs)


def _sd(h: torch.Tensor) -> list[float]:
  """Per column, the sd of ``Phi^{-1}(h)`` over the finite rows."""
  z = torch.special.ndtri(h.double().clamp(EPS, 1 - EPS)).cpu().numpy()
  return [float(np.nanstd(z[:, j], ddof=1)) for j in range(z.shape[1])]


def _cascade_args(
  vine: RosenblattVinecop, u: torch.Tensor, x: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
  """The tree-2 pair's arguments as the evaluation cascade hands them."""
  pair = vine.pair_copulas[1][0]
  seen: list[torch.Tensor] = []
  prep = pair._prep_args

  def record(v: torch.Tensor) -> torch.Tensor:
    out = prep(v)
    seen.append(out.detach().clone())
    return out

  pair._prep_args = record
  try:
    with forecast_at(rows):
      vine.pair_average_logpdf(u, x=x)
  finally:
    del pair._prep_args
  return seen[0]


def main() -> None:
  """Refit one cell's vine arm and print its tree-2 argument spreads."""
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
  RosenblattBicop.fit = _recording_fit
  fitted = _fit_series(cell, config, seeds, timer, device, DGPS)
  seed = member_seed(cell, config, BASE_SEED, "vine")
  arm = _fit_members(fitted, config, "vine", cell.backend, seed)
  RosenblattBicop.fit = _fit
  rows = fitted.test_rows
  assert rows is not None
  n = cell.n
  x_test = fitted.on_device(fitted.test.x)
  u_test = fitted.u_test
  u_true = fitted.test.u_true.to(device)
  records: list[dict[str, object]] = []
  for j, vine in enumerate(arm.members):
    assert isinstance(vine, RosenblattVinecop)
    train = vine.pair_copulas[1][0].train_args
    views = {
      "train_all": train[:n],
      "train_after_warm_up": train[WARM_UP:n],
      "test_fitted": train[rows.to(train.device)],
      "test_cascade_margins": _cascade_args(vine, u_test, x_test, rows),
      "test_cascade_true": _cascade_args(vine, u_true, x_test, rows),
    }
    for view, h in views.items():
      finite = int(torch.isfinite(h).all(dim=1).sum())
      for arg, sd in enumerate(_sd(h)):
        records.append(
          {
            "cell": cell.key,
            "member": j,
            "structure": str(vine.structure),
            "argument": arg,
            "view": view,
            "rows": finite,
            "sd_normal": sd,
          }
        )
  table = pd.DataFrame(records)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  table.to_csv(args.out, index=False)
  wide = table.pivot_table(
    index=["member", "argument"], columns="view", values="sd_normal"
  )
  print(cell.key)
  print(wide.round(4).to_string())
  vine_kl = (
    -arm.true_pit_logs.mean(dim=1) + fitted.test.true_copula_logpdf.mean()
  )
  print("vine members' copula KL at the true PITs:", vine_kl.numpy().round(4))


if __name__ == "__main__":
  main()
