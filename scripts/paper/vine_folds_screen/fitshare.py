"""Copula-fit share of S1 cells, by backend, d, n (vine arm)."""

import glob
import pandas as pd

rows = []
for c in glob.glob(
  "/srv/beegfs/scratch/users/v/vattert/npcc-runs/s1/cells/iid__*"
):
  try:
    t = pd.read_parquet(f"{c}/timing.parquet")
  except FileNotFoundError:
    continue
  tot = t.seconds.sum()
  v = t[(t.decomposition == "vine")]
  rows.append(
    dict(
      backend=t.backend.iloc[0],
      d=int(t.d.iloc[0]),
      n=int(t.n.iloc[0]),
      share_fit=v[v.step == "copula_fit"].seconds.sum() / tot,
      share_vine=v.seconds.sum() / tot,
      total=tot,
    )
  )
df = pd.DataFrame(rows)
print(
  df.groupby(["backend", "d", "n"])
  .agg(
    cells=("total", "size"),
    share_fit=("share_fit", "mean"),
    share_vine=("share_vine", "mean"),
    total_s=("total", "mean"),
  )
  .round(3)
  .to_string()
)
