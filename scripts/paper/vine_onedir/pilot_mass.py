"""Pilot: the averaged vine's mass from its own sampler, on one stored cell.

usage: pilot_mass.py --config CFG --cells DIR --key KEY --arm vine:folds10
                     --out RESULT.csv [--draws 2048] [--device cuda]
                     [--refit-margins] [--seed 0]

Rebuilds the arm's members from DIR/cells/KEY/copula_data.npz exactly as
``npcc-study --add-arm`` fits them, and estimates each member's and the
mixture's mass with ``npcc.experiments.study._mass.sampler_mass``: one draw
of the mixture's sampler at each of the first ``--draws`` test covariate
rows, the averaged density over the one-direction density, beside the
control (the alternate order's density over the one-direction density,
whose mean is one). The mass is also estimated under the truth, from the
same members' averaged density at the true transforms of the same test
points, as the study's summaries estimate it.

Only the first ``--draws`` test points are evaluated. Nothing is written
under DIR, which may be a read-only copy; a cell computed before copula
data were stored needs ``--refit-margins``, which fits its margins again
from its seeds.

Pass rule (Experiments, 2026-12-24), on the mixture: ESS share >= 0.10,
control in [0.95, 1.05], and at d = 5 the log mass within 0.03 of the one
under the truth.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import torch

from npcc.core import RosenblattVinecop, mixture_log_density
from npcc.core._placement import resolve_device
from npcc.experiments.study import runner
from npcc.experiments.study._mass import sampler_mass, truth_mass
from npcc.experiments.study.config import load_study


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  p.add_argument("--config", type=Path, required=True)
  p.add_argument("--cells", type=Path, required=True)
  p.add_argument("--key", required=True)
  p.add_argument("--arm", required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--draws", type=int, default=2048)
  p.add_argument("--device", default=None)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--base-seed", type=int, default=317)
  p.add_argument("--refit-margins", action="store_true")
  args = p.parse_args()

  config = load_study(args.config)
  device = resolve_device(args.device)
  (cell,) = [
    c for c in runner.resolve_cells(config, args.base_seed) if c.key == args.key
  ]
  cell_dir = args.cells / "cells" / cell.key
  data = runner.read_copula_data(cell_dir)
  start = time.perf_counter()
  if data is None:
    if not args.refit_margins:
      raise SystemExit(f"{cell_dir} stores no copula data: --refit-margins")
    fitted = runner._refit_margins(
      cell, config, args.base_seed, device, runner.DGPS
    )
    margins = "refit"
  else:
    fitted = runner._refit_inputs(
      cell, config, args.base_seed, device, runner.DGPS, data
    )
    margins = "stored"
  margin_seconds = time.perf_counter() - start
  m = args.draws
  test = fitted.test
  fitted.test = replace(
    test,
    x=test.x[:m],
    y=test.y[:m],
    true_logpdf=test.true_logpdf[:m],
    u_true=test.u_true[:m],
    true_copula_logpdf=test.true_copula_logpdf[:m],
    true_margin_logpdf=test.true_margin_logpdf[:m],
  )
  fitted.u_test = fitted.u_test[:m]
  fitted.margin_logs = fitted.margin_logs[:m]

  spec = runner.parse_arm(args.arm)
  start = time.perf_counter()
  (arm,) = runner._fit_arm(fitted, config, args.base_seed, spec)[:1]
  arm_seconds = time.perf_counter() - start
  steps = pd.DataFrame(fitted.timer.rows)
  steps = steps[steps["decomposition"] == spec.label]
  seconds = steps.groupby("step")["seconds"].sum().to_dict()

  start = time.perf_counter()
  x = fitted.on_device(fitted.test.x)
  members = cast("list[RosenblattVinecop]", arm.members)
  frame = sampler_mass(members, m, x=x, seed=args.seed)
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  sampler_seconds = time.perf_counter() - start

  ratio = arm.true_pit_logs - fitted.test.true_copula_logpdf
  truths = [truth_mass(ratio[j]) for j in range(int(ratio.shape[0]))]
  truths.append(truth_mass(mixture_log_density(ratio)))
  frame["truth_mass"] = [t["mean"] for t in truths]
  frame["truth_mass_se"] = [t["se"] for t in truths]
  frame["truth_log_mass"] = [t["log_mean"] for t in truths]
  frame["truth_ess_share"] = [t["ess_share"] for t in truths]
  frame.insert(0, "key", cell.key)
  frame.insert(1, "d", cell.d)
  frame.insert(2, "arm", spec.label)
  frame["margins"] = margins
  frame["device_name"] = fitted.timer.device_name
  frame["margin_seconds"] = margin_seconds
  frame["arm_seconds"] = arm_seconds
  frame["fit_seconds"] = seconds.get("copula_fit", float("nan"))
  frame["eval_seconds"] = seconds.get("copula_eval", 0.0) + seconds.get(
    "copula_eval_true", 0.0
  )
  frame["sampler_seconds"] = sampler_seconds

  mixture = frame[frame["member"] == "mixture"].iloc[0]
  checks = {
    "ess": mixture["mass_ess_share"] >= 0.10,
    "control": 0.95 <= mixture["control"] <= 1.05,
  }
  if cell.d == 5:
    gap = abs(mixture["log_mass"] - mixture["truth_log_mass"])
    checks["truth"] = gap <= 0.03
  frame["pass"] = all(checks.values())
  frame["checks"] = ",".join(
    f"{k}={'ok' if v else 'FAIL'}" for k, v in checks.items()
  )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  frame.to_csv(args.out, index=False)
  with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(frame.round(4).to_string(index=False))
  print("PASS" if all(checks.values()) else "FAIL", checks)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
