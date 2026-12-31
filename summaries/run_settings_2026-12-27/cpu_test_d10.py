"""One S1 cell at d = 10 refitted with 3 CPUs against its stored vine (2 CPUs).

python cpu_test_d10.py RUNS > cpu_test_d10.csv

RUNS is the folder of the runs ($R in COMMIT), which is only read. One row per
vine and score, over the member rows of the two pointwise tables; ``mean`` is
the refit less the stored vine.
"""

import sys
from pathlib import Path

import pandas as pd

CELL = "iid__vine-b30df83c.31588dac__d10__n1000__tabpfn-quantiles__pf5__r9"
VINES = {
  "averaged": ("vine-folds10", "vine-folds10-refit"),
  "one-direction": ("vine-folds10-onedir", "vine-folds10-onedir"),
}
SCORES = {"joint": "log_ratio", "copula": "copula_log_ratio"}


def main() -> None:
  runs = Path(sys.argv[1])
  refit_root = runs / "ws-orders-samecard-20261227/into-s1"
  tables = [
    pd.read_parquet(root / "cells" / CELL / "pointwise.parquet")
    for root in (runs / "s1", refit_root)
  ]
  rows = []
  for vine, labels in VINES.items():
    stored, refit = (
      table[table["decomposition"] == label]
      .set_index(["member", "test_index"])
      .sort_index()
      for table, label in zip(tables, labels, strict=True)
    )
    if stored.empty or not stored.index.equals(refit.index):
      raise ValueError(f"{vine}: the two tables must hold the same rows")
    for score, column in SCORES.items():
      moved = refit[column] - stored[column]
      rows.append(
        {
          "first": "stored",
          "second": "cpu3",
          "vine": vine,
          "score": score,
          "rows": len(moved),
          "identical": int((moved == 0).sum()),
          "median_abs": moved.abs().median(),
          "mean_abs": moved.abs().mean(),
          "max_abs": moved.abs().max(),
          "mean": moved.mean(),
        }
      )
  pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
  main()
