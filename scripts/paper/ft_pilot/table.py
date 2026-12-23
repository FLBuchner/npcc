"""The feature-transform pilot's table and verdict: identity against probit.

Reads the pilot's two runs, ``<runs>/identity`` and ``<runs>/probit``, each
``npcc-study`` on ``configs/pilot_ft_<transform>.toml``: S3's d = 3 series at
reps 0-2, L = 365, the chain arm alone, for Timestral, TS-ICL and TimesFM.
The two runs share every truth and test day, so their scores pair day by day.

**The metric** is a day's KL contribution, ``-log(f_hat / f)``, of the chain
mixture of the first ``k`` members, ``k`` in {1, 5}: minus the log-mean-exp of
the members' log ratios in ``pointwise.csv``, jointly (``log_ratio``) and for
the copula alone (``copula_log_ratio``). A day's difference is probit's minus
identity's, negative where probit fits better.

**The SE** is Newey-West's, lag 7 with Bartlett weights, on the daily values
or differences pooled over the series run. The autocovariances are taken
within each series around the pooled mean, so no lag crosses a series, and
the variance of the pooled mean is ``sum_s T_s * LRV_s / T**2``. The i.i.d.
SE of the daily differences is reported beside it.

**The rule**, fixed before any result: forecasting uses probit features for
every backend if probit beats identity by more than 2 SE (joint KL, chain,
``k`` = 5) for at least one backend, with a negative mean difference in every
series run, and is worse by more than 2 SE for none; otherwise identity.

Usage::

    python table.py --runs <pilot run root> --summary <output directory>

It writes ``pilot_table.csv`` (per backend and ``k``), ``cells.csv`` (per
transform, backend and rep: the runner's own chain scores and the cell's
time) and ``report.txt`` (the printed table and the verdict).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

LAG = 7
BACKENDS = ("timestral", "tsicl", "timesfm")
TRANSFORMS = ("identity", "probit")
KS = (1, 5)
METRICS = {"kl": "log_ratio", "copula_kl": "copula_log_ratio"}

Daily = dict[tuple[str, int], dict[tuple[int, str], np.ndarray]]


def logmeanexp(a: np.ndarray) -> np.ndarray:
  """The log-mean-exp of ``a`` over its first axis."""
  top = a.max(axis=0)
  return top + np.log(np.exp(a - top).mean(axis=0))


def finished(run: Path) -> list[Path]:
  """The run's finished cell directories, in key order."""
  return sorted(c for c in (run / "cells").iterdir() if (c / "DONE").exists())


def backend_rep(cell: Path) -> tuple[str, int]:
  """A cell's backend and replicate, read off its key."""
  parts = cell.name.split("__")
  return parts[4], int(parts[-1].removeprefix("r"))


def daily(run: Path) -> Daily:
  """Each cell's daily chain-mixture KL contributions, by ``k`` and metric."""
  out: Daily = {}
  for cell in finished(run):
    pointwise = pd.read_csv(cell / "pointwise.csv")
    chain = pointwise[pointwise.decomposition == "chain"]
    values: dict[tuple[int, str], np.ndarray] = {}
    for metric, column in METRICS.items():
      members = chain.pivot(index="member", columns="test_index", values=column)
      ratios = members.sort_index().to_numpy()
      for k in KS:
        values[(k, metric)] = -logmeanexp(ratios[:k])
    out[backend_rep(cell)] = values
  return out


def newey_west(series: Sequence[np.ndarray]) -> tuple[float, float, float]:
  """The pooled mean, its Newey-West SE and its i.i.d. SE."""
  pooled = np.concatenate(series)
  mean, total = float(pooled.mean()), pooled.size
  variance = 0.0
  for values in series:
    e = values - mean
    n = e.size
    lrv = float(e @ e) / n
    for lag in range(1, LAG + 1):
      weight = 1.0 - lag / (LAG + 1.0)
      lrv += 2.0 * weight * float(e[lag:] @ e[:-lag]) / n
    variance += n * lrv
  iid = float(pooled.std(ddof=1)) / np.sqrt(total)
  return mean, np.sqrt(max(variance, 0.0)) / total, iid


def pilot_table(identity: Daily, probit: Daily) -> pd.DataFrame:
  """Per backend and ``k``: each transform's KL and the paired difference."""
  rows: list[dict[str, object]] = []
  for backend in BACKENDS:
    reps = sorted(r for (b, r) in identity if b == backend and (b, r) in probit)
    if not reps:
      continue
    for k in KS:
      row: dict[str, object] = {
        "backend": backend,
        "k": k,
        "reps": ",".join(map(str, reps)),
      }
      for metric in METRICS:
        for name, runs in (("identity", identity), ("probit", probit)):
          mean, se, _ = newey_west(
            [runs[(backend, r)][(k, metric)] for r in reps]
          )
          row[f"{name}_{metric}"] = mean
          row[f"{name}_{metric}_se_nw"] = se
        diffs = [
          probit[(backend, r)][(k, metric)]
          - identity[(backend, r)][(k, metric)]
          for r in reps
        ]
        mean, se, iid = newey_west(diffs)
        row[f"diff_{metric}"] = mean
        row[f"diff_{metric}_se_nw"] = se
        row[f"diff_{metric}_se_iid"] = iid
        row[f"diff_{metric}_by_rep"] = " ".join(
          f"r{r}:{d.mean():+.4f}" for r, d in zip(reps, diffs, strict=True)
        )
        row[f"diff_{metric}_signs"] = [float(np.sign(d.mean())) for d in diffs]
      rows.append(row)
  return pd.DataFrame(rows)


def cell_rows(runs: Path) -> pd.DataFrame:
  """Per transform, backend and rep: the runner's chain scores and timing."""
  rows: list[dict[str, object]] = []
  for transform in TRANSFORMS:
    for cell in finished(runs / transform):
      backend, rep = backend_rep(cell)
      scores = pd.read_csv(cell / "scores.csv")
      timing = pd.read_csv(cell / "timing.csv")
      row: dict[str, object] = {
        "transform": transform,
        "backend": backend,
        "rep": rep,
        "cell": cell.name,
      }
      for arm, k in (("chain", 1), ("chain", 5), ("independence", 1)):
        label = "independence" if arm == "independence" else f"chain_k{k}"
        for metric in METRICS:
          hit = scores[
            (scores.decomposition == arm)
            & (scores.k == k)
            & (scores.metric == metric)
          ]
          row[f"{label}_{metric}"] = float(hit.value.iloc[0])
          row[f"{label}_{metric}_se_iid"] = float(hit.se.iloc[0])
      row["n_test"] = int(scores.n_test.iloc[0])
      row["seconds"] = float(timing.seconds.sum())
      row["device_name"] = timing.device_name.iloc[0]
      rows.append(row)
  return pd.DataFrame(rows)


def report(table: pd.DataFrame) -> list[str]:
  """The printed table and the verdict, line by line."""
  lines: list[str] = []
  for _, r in table.iterrows():
    lines.append(f"{r.backend:9s} k{r.k} reps[{r.reps}]")
    for m in METRICS:
      diff, se = r[f"diff_{m}"], r[f"diff_{m}_se_nw"]
      lines.append(
        f"  {m:9s} id {r[f'identity_{m}']:.4f}+-{r[f'identity_{m}_se_nw']:.4f}"
        f"  pr {r[f'probit_{m}']:.4f}+-{r[f'probit_{m}_se_nw']:.4f}"
        f"  diff {diff:+.4f} NW {se:.4f} iid {r[f'diff_{m}_se_iid']:.4f}"
        f" z_NW {diff / se:+.2f}  [{r[f'diff_{m}_by_rep']}]"
      )
  k5 = table[table.k == 5].set_index("backend")
  wins = [
    b
    for b, r in k5.iterrows()
    if r.diff_kl < -2 * r.diff_kl_se_nw and all(s < 0 for s in r.diff_kl_signs)
  ]
  losses = [b for b, r in k5.iterrows() if r.diff_kl > 2 * r.diff_kl_se_nw]
  verdict = "probit" if wins and not losses and len(k5) == 3 else "identity"
  lines += [
    f"backends run: {list(k5.index)}",
    f"probit wins by >2 NW SE, same sign every series: {wins}",
    f"probit worse by >2 NW SE: {losses}",
    f"VERDICT: {verdict}",
  ]
  return lines


def main() -> None:
  """Write the pilot's table, cell summary and report."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--runs", type=Path, required=True)
  parser.add_argument("--summary", type=Path, required=True)
  args = parser.parse_args()
  args.summary.mkdir(parents=True, exist_ok=True)
  table = pilot_table(
    daily(args.runs / "identity"), daily(args.runs / "probit")
  )
  table.to_csv(args.summary / "pilot_table.csv", index=False)
  cell_rows(args.runs).to_csv(args.summary / "cells.csv", index=False)
  lines = report(table)
  (args.summary / "report.txt").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
