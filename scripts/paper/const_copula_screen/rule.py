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
winner) and ``rule.txt`` (estimate, SE, decision) to ``OUTDIR``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

CANDIDATES = ("gauss", "tll1", "tll5", "aic1", "aic5", "bic1", "bic5")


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
  text = (
    f"truths {len(truths)}, strata {len(strata)}, weight {total:g}\n"
    f"estimate (bic5 - aic5) {estimate:.6f}\n"
    f"se {se:.6f}\n"
    f"rule: bic if estimate < -2 se ({-2 * se:.6f}); else aic\n"
    f"decision {decision}\n"
  )
  (out / "rule.txt").write_text(text)
  print(text, end="")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
