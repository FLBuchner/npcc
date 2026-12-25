"""The two rules on the corrected screen: the BB families, then the criterion.

Usage: ``python rule_corrected.py SCREEN OUTDIR``, ``SCREEN`` the folder
``screen_corrected.py`` wrote. The rules, fixed by the coordinator before
the corrected screen ran (2026-12-25), on the screen's 30 truths with the
weights of the plan's rule (``rule.py``):

1. **The BB families.** Per fit, ``aic5 - bb_aic5``: the averaged constant
   vine under AIC without the BB families less with them. The BB families
   leave the candidates unless the estimate is above ``2 SE``, the vine
   without them worse by more than two SE; then they stay for now and the
   case goes to the coordinator.
2. **The criterion,** on the family list rule 1 keeps: ``bic5 - aic5``
   (``bb_bic5 - bb_aic5`` with the BB families). BIC only if the estimate
   is below ``-2 SE``; otherwise AIC.

Per truth, a difference is averaged over ``n`` (the i.i.d. truths are
fitted at ``n = 500`` and ``2000``); per stratum (process x ``d``), the mean
and SD over its truths; weights 2 for each of the six i.i.d. strata, 1 for
each of the two series strata; estimate ``sum w_s mean_s / 14``, SE
``sqrt(sum w_s^2 s_s^2 / m_s) / 14``.

Writes to ``OUTDIR``: ``truths.csv`` (per truth: stratum, the two
differences), ``strata.csv``, ``groups.csv`` (every candidate's mean
divergence per process, ``d`` and ``n``), ``counts.csv`` (per candidate,
the counts ``screen_corrected.py`` recorded, summed over the fits, and the
fits with a nonzero count), ``pairs_parametric.csv`` (the distinct
parametric pair copulas of the candidates rule 2 compares, as an
exact-density check reads them) and ``rule.txt``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

from npcc.experiments.constant import pair_table_csv

CANDIDATES = ("gauss", "tll1", "tll5", "aic1", "aic5", "bic1", "bic5")
CANDIDATES += ("bb_aic1", "bb_aic5", "bb_bic1", "bb_bic5")


def estimate(fits: pd.DataFrame, column: str) -> tuple[float, float, dict]:
  """The weighted estimate and SE of a per-fit difference."""
  truths = fits.groupby(["stratum", "kind", "d", "rep"], as_index=False).agg(
    fits=(column, "size"), diff=(column, "mean")
  )
  strata = truths.groupby(["stratum", "kind"], as_index=False).agg(
    m=("diff", "size"), mean=("diff", "mean"), sd=("diff", "std")
  )
  strata["weight"] = strata["kind"].map(lambda k: 1 if k == "series" else 2)
  total = float(strata["weight"].sum())
  value = float((strata["weight"] * strata["mean"]).sum() / total)
  se = math.sqrt(
    float((strata["weight"] ** 2 * strata["sd"] ** 2 / strata["m"]).sum())
  ) / total
  tables = {"truths": truths, "strata": strata.assign(difference=column)}
  return value, se, tables


def main(screen: str, out_dir: str) -> None:
  """Compute both rules and write their tables."""
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  fits = pd.read_csv(Path(screen) / "fits.csv")
  if "error" in fits.columns and fits["error"].notna().any():
    raise SystemExit(f"{fits['error'].notna().sum()} fits failed; no rule")
  fits["stratum"] = fits["kind"] + "_d" + fits["d"].astype(str)
  fits["without_minus_with_bb"] = fits["aic5"] - fits["bb_aic5"]
  bb, bb_se, bb_tables = estimate(fits, "without_minus_with_bb")
  keep_bb = bb > 2 * bb_se
  prefix = "bb_" if keep_bb else ""
  fits["bic5_minus_aic5"] = fits[f"{prefix}bic5"] - fits[f"{prefix}aic5"]
  crit, crit_se, crit_tables = estimate(fits, "bic5_minus_aic5")
  decision = "bic" if crit < -2 * crit_se else "aic"
  keys = ["stratum", "kind", "d", "rep", "fits"]
  truths = bb_tables["truths"].rename(columns={"diff": "without_minus_with_bb"})
  truths = truths.merge(
    crit_tables["truths"].rename(columns={"diff": "bic5_minus_aic5"}), on=keys
  ).sort_values(["kind", "d", "rep"])
  truths.to_csv(out / "truths.csv", index=False)
  pd.concat([bb_tables["strata"], crit_tables["strata"]]).to_csv(
    out / "strata.csv", index=False
  )
  groups = fits.groupby(["kind", "d", "n"], as_index=False)[
    ["indep", *CANDIDATES]
  ].mean()
  groups.to_csv(out / "groups.csv", index=False)
  counted = [c for c in fits.columns if c.split("_")[-1] in ("nonfinite",
    "floor", "pairs", "density", "h") and c not in CANDIDATES]
  counts = pd.DataFrame(
    {
      "count": counted,
      "total": [int(fits[c].sum()) for c in counted],
      "fits_nonzero": [int((fits[c] > 0).sum()) for c in counted],
    }
  )
  counts.to_csv(out / "counts.csv", index=False)
  pairs = pd.read_parquet(Path(screen) / "pairs.parquet")
  compared = pairs[pairs["candidate"].isin([f"{prefix}aic", f"{prefix}bic"])]
  pair_table_csv(compared).to_csv(out / "pairs_parametric.csv", index=False)
  text = (
    f"fits {len(fits)}, truths {len(truths)}\n"
    f"rule 1: estimate (aic5 - bb_aic5) {bb:.6f}, se {bb_se:.6f}; "
    f"the BB families stay only if the estimate > 2 se ({2 * bb_se:.6f})\n"
    f"rule 1 decision: {'keep the BB families' if keep_bb else 'leave the BB families out'}\n"
    f"rule 2 on that list: estimate ({prefix}bic5 - {prefix}aic5) "
    f"{crit:.6f}, se {crit_se:.6f}; bic if estimate < -2 se "
    f"({-2 * crit_se:.6f})\n"
    f"rule 2 decision: {decision}\n"
  )
  (out / "rule.txt").write_text(text)
  print(text, end="")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
