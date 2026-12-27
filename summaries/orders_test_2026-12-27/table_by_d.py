"""The 30-cell table by d, from cells.csv beside this script.

For each d: orders - onedir, orders - averaged and orders - chain, in joint KL
and in copula KL (at the true PITs). Each difference is averaged over the three
processes within a repetition; mean, SE (sd / sqrt(n)) and n are over the
repetitions. `averaged` is the averaged vine of the same fit
(vine-folds10-refit); `chain` is the cell's stored chain rule.

  python table_by_d.py      writes table_by_d.csv beside this script
"""

import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OTHERS = {"onedir": "onedir", "averaged": "refit", "chain": "chain"}
METRICS = ["joint_kl", "copula_kl"]

cells = pd.read_csv(HERE / "cells.csv")
rows = []
for name, column in OTHERS.items():
  for metric in METRICS:
    diff = cells[f"orders_{metric}"] - cells[f"{column}_{metric}"]
    per_rep = diff.groupby([cells["d"], cells["rep"]]).mean()
    for d, s in per_rep.groupby(level="d"):
      rows.append(
        {
          "d": d,
          "comparison": f"orders - {name}",
          "metric": metric,
          "mean": s.mean(),
          "se": s.std(ddof=1) / math.sqrt(len(s)),
          "n": len(s),
        }
      )
table = pd.DataFrame(rows).sort_values(["d", "comparison", "metric"])
table.to_csv(HERE / "table_by_d.csv", index=False, float_format="%.6f")
print(table.to_string(index=False))
