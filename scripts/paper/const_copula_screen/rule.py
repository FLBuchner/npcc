"""The plan's rule between BIC and AIC for the constant vine mixture.

Usage: ``python rule.py FITS.csv OUTDIR``, ``FITS.csv`` from
``screen_criteria.py``. The rule, fixed in the experiment plan (npcc-paper
PR #8 at 6eeb750) before the rerun was read:

1. The averaged constant vine (up to five structures) under BIC against
   under AIC, by divergence at the true PITs, on the screen's 30 truths.
2. Per truth, the difference ``bic5 - aic5``, averaged over ``n`` for the
   i.i.d. truths (each fitted at ``n = 500`` and ``2000``).
3. Per stratum (process x ``d``), the mean ``mean_s`` and SD ``s_s`` over
   its ``m_s`` truths; weights ``w_s`` = 2 for each of the six i.i.d.
   strata, 1 for each of the two series strata (sum 14).
4. Estimate ``sum w_s mean_s / 14``, SE ``sqrt(sum w_s^2 s_s^2 / m_s) /
   14``. BIC only if the estimate is below ``-2 SE``; otherwise AIC.

Writes ``truths.csv`` (per truth: stratum, difference), ``strata.csv``,
``groups.csv`` (the screen's 14 groups: each candidate's divergence and the
winner) and ``rule.txt`` (estimate, SE, decision) to ``OUTDIR``, and
``reproduced.csv``: each group's values as the screen's logs printed them
(``orch_const_a.log``, ``orch_const_b.log``, beside this script, three
decimals), its ``bic`` read as the rerun's ``aic``, beside the rerun's, with
the largest gap in ``rule.txt``. A gap above the logs' rounding means the
rerun did not draw the screen's truths.
"""

from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path

import pandas as pd

CANDIDATES = ("gauss", "tll1", "tll5", "aic1", "aic5", "bic1", "bic5")
#: The screen's names in its logs, by the rerun's: its bic fits were AIC's.
LOGGED = {
  "indep": "indep",
  "gauss": "gauss",
  "tll1": "tll1",
  "tll5": "tll5",
  "aic1": "bic1",
  "aic5": "bic5",
}


def logged_groups() -> pd.DataFrame:
  """The screen's group means, as its two logs printed them."""
  rows = []
  for path in sorted(Path(__file__).parent.glob("orch_const_*.log")):
    for line in path.read_text().splitlines():
      if not line.startswith("("):
        continue
      head, _, rest = line.partition(")")
      kind, d, n = ast.literal_eval(head + ")")
      values = dict(re.findall(r"(\w+) ([-\d.]+)", rest))
      rows.append(
        {"kind": kind, "d": d, "n": n}
        | {mine: float(values[theirs]) for mine, theirs in LOGGED.items()}
      )
  return pd.DataFrame(rows)


def main(fits_path: str, out_dir: str) -> None:
  """Compute the rule and write its tables."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  fits = pd.read_csv(fits_path)
  if "error" in fits.columns and fits["error"].notna().any():
    raise SystemExit(f"{fits['error'].notna().sum()} fits failed; no rule")
  fits["diff"] = fits["bic5"] - fits["aic5"]
  fits["stratum"] = fits["kind"] + "_d" + fits["d"].astype(str)
  truths = (
    fits.groupby(["stratum", "kind", "d", "rep"], as_index=False)
    .agg(fits=("diff", "size"), diff=("diff", "mean"))
    .sort_values(["kind", "d", "rep"])
  )
  truths.to_csv(out / "truths.csv", index=False)
  strata = truths.groupby(["stratum", "kind"], as_index=False).agg(
    m=("diff", "size"), mean=("diff", "mean"), sd=("diff", "std")
  )
  strata["weight"] = strata["kind"].map(lambda k: 1 if k == "series" else 2)
  strata.to_csv(out / "strata.csv", index=False)
  total = float(strata["weight"].sum())
  estimate = float((strata["weight"] * strata["mean"]).sum() / total)
  se = math.sqrt(
    float((strata["weight"] ** 2 * strata["sd"] ** 2 / strata["m"]).sum())
  ) / total
  decision = "bic" if estimate < -2 * se else "aic"
  groups = fits.groupby(["kind", "d", "n"], as_index=False)[
    ["indep", *CANDIDATES]
  ].mean()
  groups["winner"] = groups[list(CANDIDATES)].idxmin(axis=1)
  groups["bic5_minus_aic5"] = groups["bic5"] - groups["aic5"]
  groups.to_csv(out / "groups.csv", index=False)
  logged = logged_groups()
  both = logged.merge(groups, on=["kind", "d", "n"], suffixes=("_log", ""))
  if len(both) != len(groups):
    raise SystemExit(f"the logs hold {len(both)} of {len(groups)} groups")
  for name in LOGGED:
    both[f"{name}_gap"] = (both[name] - both[f"{name}_log"]).abs()
  columns = ["kind", "d", "n"]
  columns += [c for name in LOGGED for c in (f"{name}_log", name, f"{name}_gap")]
  both[columns].to_csv(out / "reproduced.csv", index=False)
  gap = float(both[[f"{name}_gap" for name in LOGGED]].to_numpy().max())
  text = (
    f"truths {len(truths)}, strata {len(strata)}, weight {total:g}\n"
    f"estimate (bic5 - aic5) {estimate:.6f}\n"
    f"se {se:.6f}\n"
    f"rule: bic if estimate < -2 se ({-2 * se:.6f}); else aic\n"
    f"decision {decision}\n"
    f"largest gap from the screen's logs (aic read as its bic) {gap:.4f}\n"
  )
  (out / "rule.txt").write_text(text)
  print(text, end="")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
