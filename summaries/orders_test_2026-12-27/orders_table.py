"""The 30-cell table of the orders evaluation: orders against onedir (same fit) and the chain.

For every cell of plan.tsv, the added arms (vine-folds10-refit, -onedir, -orders) are read
from INTO's copy and the stored chain from the source copy. Each arm's full mixture
(log-mean-exp over its members) gives, as the S1 summary computes them:
  joint KL   = -mean over the test points of the mixture's joint log ratio,
  copula KL  = -mean of the mixture's copula log ratio (at the true transforms),
  joint KL without the clipped points: a point is dropped where a coordinate of its
  margins' transform lies outside [eps, 1 - eps], eps = FitControlsRosenblattBicop.eps,
  the same points for every arm of the cell (the summary's unclipped convention);
  mass = mean of exp(mixture copula log ratio), kept only where the ESS share of those
  ratios is >= 0.1 (the summary's pointwise_masses rule), and the same with the cell's
  chain as control variate.
Decision line: per d, orders minus onedir, averaged over the three processes within each
repetition, then mean and SE (sd / sqrt(5)) over the repetitions.

  orders_table.py PLAN EVAL OUT
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from npcc.core import FitControlsRosenblattBicop

R = Path(
  os.environ.get("NPCC_RUNS", "/srv/beegfs/scratch/users/v/vattert/npcc-runs")
)
EPS = FitControlsRosenblattBicop.eps
LABELS = {
  "orders": "vine-folds10-orders",
  "onedir": "vine-folds10-onedir",
  "refit": "vine-folds10-refit",
}
MIN_ESS_SHARE = 0.1


def table(cell: Path, name: str) -> pd.DataFrame:
  files = sorted(cell.glob(f"{name}.*"))
  if not files:
    raise FileNotFoundError(f"{cell}/{name}.*")
  return (
    pd.read_parquet(files[0])
    if files[0].suffix == ".parquet"
    else pd.read_csv(files[0])
  )


def log_mean_exp(a: np.ndarray) -> np.ndarray:
  top = a.max(axis=0)
  return top + np.log(np.exp(a - top).mean(axis=0))


def mixture(
  pointwise: pd.DataFrame, label: str, backend: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  f = pointwise[
    (pointwise["decomposition"] == label)
    & (pointwise["copula_backend"] == backend)
  ]
  f = f.sort_values(["member", "test_index"])
  k = int(f["member"].max()) + 1
  index = f.loc[f["member"] == 0, "test_index"].to_numpy(dtype=int)
  joint = log_mean_exp(f["log_ratio"].to_numpy(float).reshape(k, -1))
  copula = log_mean_exp(f["copula_log_ratio"].to_numpy(float).reshape(k, -1))
  return index, joint, copula


def mass(log_ratio: np.ndarray, control: np.ndarray) -> dict[str, float]:
  w, v = np.exp(log_ratio), np.exp(control)
  m = w.shape[0]
  ess = float(w.sum() ** 2 / (m * np.square(w).sum()))
  var = float(v.var(ddof=1)) if np.ptp(v) > 0 else 0.0
  beta = float(np.cov(w, v, ddof=1)[0, 1] / var) if var > 0 else 0.0
  adjusted = w - beta * (v - 1.0)
  ok = ess >= MIN_ESS_SHARE
  return {
    "mass": float(w.mean()) if ok else math.nan,
    "ess_share": ess,
    "mass_cv": float(adjusted.mean()) if ok else math.nan,
    "mass_cv_se": float(adjusted.std(ddof=1) / math.sqrt(m))
    if ok
    else math.nan,
  }


plan = pd.read_csv(sys.argv[1], sep="\t")
E, out = Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
rows = []
for c in plan.itertuples(index=False):
  src = R / c.root / "cells" / c.key
  new = E / f"into-{c.root}" / "cells" / c.key
  if not (new / "DONE").exists():
    raise SystemExit(f"not done: {new}")
  backend = c.key.split("__")[4]
  added, stored = table(new, "pointwise"), table(src, "pointwise")
  points = table(src, "points")
  u = points[
    sorted(
      (x for x in points.columns if x.startswith("u_")),
      key=lambda x: int(x[2:]),
    )
  ]
  clipped_at = dict(
    zip(
      points["test_index"].astype(int), ((u < EPS) | (u > 1 - EPS)).any(axis=1)
    )
  )
  arms = {
    name: mixture(added, label, backend) for name, label in LABELS.items()
  }
  arms["chain"] = mixture(stored, "chain", backend)
  index = arms["orders"][0]
  for name, (ix, _, _) in arms.items():
    assert np.array_equal(ix, index), (
      f"{c.key}: {name} is not on the same test points"
    )
  keep = ~np.array([clipped_at[i] for i in index])
  arms_ref = table(new, "arms").set_index("decomposition")
  refit = arms_ref.loc[LABELS["refit"]]
  row = {
    "key": c.key,
    "d": c.d,
    "rep": c.rep,
    "process": c.key.split("__")[1].split("-")[0],
    "n_test": len(index),
    "n_clipped": int((~keep).sum()),
    "card": refit["device_name"],
    "stored_card": c.card,
    "rebuild_max_abs_diff": refit["rebuild_max_abs_diff"],
    "rebuild_joint_mean_diff": refit["rebuild_joint_mean_diff"],
    "rebuild_copula_mean_diff": refit["rebuild_copula_mean_diff"],
  }
  for name, (_, joint, copula) in arms.items():
    row[f"{name}_joint_kl"] = float(-joint.mean())
    row[f"{name}_joint_kl_unclipped"] = float(-joint[keep].mean())
    row[f"{name}_copula_kl"] = float(-copula.mean())
  for name in ("orders", "onedir", "refit"):
    for key, value in mass(arms[name][2], arms["chain"][2]).items():
      row[f"{name}_{key}"] = value
  rows.append(row)
cells = pd.DataFrame(rows).sort_values(["d", "process", "rep"])
cells.to_csv(out / "cells.csv", index=False)
METRICS = ["joint_kl", "joint_kl_unclipped", "copula_kl"]
lines = []
for other in ("onedir", "chain"):
  for metric in METRICS:
    cells[f"diff_{other}_{metric}"] = (
      cells[f"orders_{metric}"] - cells[f"{other}_{metric}"]
    )
diffs = [c for c in cells.columns if c.startswith("diff_")]
per_rep = cells.groupby(["d", "rep"])[diffs].mean()
first = per_rep.groupby("d").agg(
  ["mean", lambda s: s.std(ddof=1) / math.sqrt(len(s))]
)
first.columns = [
  f"{a}_{'mean' if b == 'mean' else 'se'}" for a, b in first.columns
]
first.to_csv(out / "by_d.csv")
by_proc = cells.groupby(["d", "process"])[diffs].agg(
  ["mean", lambda s: s.std(ddof=1) / math.sqrt(len(s))]
)
by_proc.columns = [
  f"{a}_{'mean' if b == 'mean' else 'se'}" for a, b in by_proc.columns
]
by_proc.to_csv(out / "by_d_process.csv")
masses = cells.groupby("d")[
  [
    f"{n}_{k}"
    for n in ("orders", "onedir", "refit")
    for k in ("mass", "mass_cv", "ess_share")
  ]
].agg(["mean", "min", "max", "count"])
masses.to_csv(out / "mass_by_d.csv")


def fmt(frame: pd.DataFrame, other: str, metric: str) -> str:
  m, s = (
    frame[f"diff_{other}_{metric}_mean"],
    frame[f"diff_{other}_{metric}_se"],
  )
  return "  ".join(
    f"{i}: {a:+.4f} ({b:.4f})" for i, a, b in zip(frame.index, m, s)
  )


with open(out / "table.txt", "w") as f:
  print(
    "ORDERS EVALUATION: 30 cells, TabPFN-3, n = 1000, reps 5-9; mean (SE over 5 reps)",
    file=f,
  )
  print(
    "FIRST LINE, orders - onedir (same fit), process-averaged within each rep:",
    file=f,
  )
  for metric in METRICS:
    print(
      f"  {metric:20s} "
      + "  ".join(
        f"d={d}: {first.loc[d, f'diff_onedir_{metric}_mean']:+.4f} ({first.loc[d, f'diff_onedir_{metric}_se']:.4f})"
        for d in first.index
      ),
      file=f,
    )
  print("By process, orders - onedir:", file=f)
  for metric in METRICS:
    print(f"  {metric}: " + fmt(by_proc, "onedir", metric), file=f)
  print("For information, orders - stored chain rule:", file=f)
  for metric in METRICS:
    print(
      f"  {metric:20s} "
      + "  ".join(
        f"d={d}: {first.loc[d, f'diff_chain_{metric}_mean']:+.4f} ({first.loc[d, f'diff_chain_{metric}_se']:.4f})"
        for d in first.index
      ),
      file=f,
    )
  print(
    "  by process: "
    + "; ".join(
      f"{metric}: " + fmt(by_proc, "chain", metric) for metric in METRICS
    ),
    file=f,
  )
  print(
    "Mass (summary rule: mean exp(copula log ratio) at the true draws, ESS share >= 0.1; cv = chain control):",
    file=f,
  )
  print(masses.T.round(4).to_string(), file=f)
  print(
    f"Clipped test points per cell: {cells['n_clipped'].describe().round(1).to_dict()}",
    file=f,
  )
  print(
    "Rebuild of the stored vine (refit vs stored vine-folds10): max |diff| "
    f"{cells['rebuild_max_abs_diff'].max():.3g}, cells over 1e-6: {(cells['rebuild_max_abs_diff'] > 1e-6).sum()}, "
    f"|mean diff| max joint {cells['rebuild_joint_mean_diff'].abs().max():.3g} copula {cells['rebuild_copula_mean_diff'].abs().max():.3g}",
    file=f,
  )
print((out / "table.txt").read_text())
