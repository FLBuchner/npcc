"""The vine-fold screen's tables, from its diagnostic runs and stage-2 cells.

Reads the diagnostic outputs of ``diag.py`` (``<diag>/out/*/`` and the job
logs ``<diag>/vd-*.out``) and the stage-2 study cells (``<stage2>/*/cells/``),
and writes the screen's tables and ``report.txt`` into ``--summary``. It
writes nothing under either input. The rules the tables answer are in
``RULES`` below, as fixed before the stage-2 data.

**Units.** On the null (independence truth, four irrelevant covariates) a
copula KL is minus the mean fitted log density at the test points; the
diagnostic runs use 2048 Sobol test points. A stage-2 cell's KL is the
runner's own, at 8192 test points and K = 1.

Usage::

    python tables.py --diag <vine-d20-check dir> --stage2 <vd-stage2 dir> \
      --summary summaries/vine_folds_screen_2026-12-24
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

RULES = """\
Rules, fixed before the stage-2 data (coordinator and Experiments,
2026-12-23). The training under test changes only the folds the pair
copulas' h-functions are cross-fitted over (pit_folds of the vine's fit
controls); the margins' transforms, and so the chain, keep the study's 5.

(i)   Null, d = 10, three seeds: a candidate's vine copula KL, mean over the
      seeds, is at most 2 x the chain's mean over the same seeds.
(ii)  Stage 2 (n = 1000, K = 1, DGPs mixture, vine and nsvine, reps 10-12,
      TabPFN and TabICL): the candidate's copula KL is lower than the
      current vine's at d = 10 by more than 2 paired SE for both backends,
      and is not higher at d = 5 by more than 2 SE. The unit is a cell's
      paired difference (candidate - vine). Average within each DGP over its
      3 reps, then over the 3 DGPs; SE = sqrt(s1^2/3 + s2^2/3 + s3^2/3) / 3
      with s_j the SD of DGP j's 3 differences. The nine differences and
      the plain SE over the 9 cells are shown for information.
(iii) Cost: the K = 1 cell (shared steps + chain + vine arm) and the vine
      arm alone each at most 1.5 x their cost under the current training,
      at n = 1000; the share of the copula fit at n = 2000 is reported to
      project S1's larger cells.
10 vs 20 folds: if both pass, 10 is the candidate unless 20 is better at
      d = 10 by more than 2 SE (the same SE as (ii), on folds20 - folds10).
d = 20: 20 folds are added to the d = 10 stage-2 cells only if, on the
      d = 20 null, 20 folds' KL is at most half of 10 folds' (0.587 / 2).
"""

BANDS = {"t0": (0, 1), "t1-t5": (1, 6), "t6+": (6, None)}


def read_logs(diag: Path, pattern: str = "vd-*.out") -> str:
  """The diagnostic runs' job logs matching ``pattern``, concatenated."""
  return "\n".join(p.read_text() for p in sorted(diag.glob(pattern)))


def logged_kl(logs: str) -> dict[str, float]:
  """Every ``[tag] VINE copula KL x`` line, by tag; the last one wins."""
  pattern = r"\[(\S+)\] VINE copula KL ([0-9.]+)"
  return {tag: float(v) for tag, v in re.findall(pattern, logs)}


def bands(per_tree: Iterable[float]) -> dict[str, float]:
  """Sum a per-tree series over the bands t0, t1-t5 and t6 onward."""
  values = list(per_tree)
  out = {name: float(np.sum(values[a:b])) for name, (a, b) in BANDS.items()}
  out["total"] = float(np.sum(values))
  return out


def stage1(diag: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Null d = 10: every arm per seed, and the candidates against rule (i)."""
  rows = []
  for stage in ("stage1", "stage1b"):
    for path in sorted((diag / "out" / stage).glob("arms_summary_*.csv")):
      frame = pd.read_csv(path)
      frame.insert(0, "stage", stage)
      rows.append(frame)
  arms = pd.concat(rows, ignore_index=True)
  chain = arms[arms.arm == "chain"].set_index("seed")["kl"]
  arms = arms[arms.arm != "chain"].copy()
  arms["chain_kl"] = arms.seed.map(chain)
  arms["excess_over_chain"] = arms.kl - arms.chain_kl
  candidates = arms[
    arms.test_args.isin(["cascade"]) | (arms.arm == "singlefold")
  ]
  candidates = candidates[candidates.arm != "traintrue"].copy()
  candidates["candidate"] = np.where(
    candidates.arm == "singlefold",
    "singlefold-" + candidates.test_args,
    candidates.arm + np.where(candidates.stage == "stage1b", " (rerun)", ""),
  )
  table = (
    candidates.groupby("candidate", sort=False)
    .agg(
      seeds=("seed", "size"),
      kl_mean=("kl", "mean"),
      chain_mean=("chain_kl", "mean"),
      kl_s0=("kl", "first"),
    )
    .reset_index()
  )
  per_seed = candidates.pivot_table(
    index="candidate", columns="seed", values="kl", sort=False
  )
  per_seed.columns = [f"kl_seed{s}" for s in per_seed.columns]
  table = table.drop(columns="kl_s0").merge(
    per_seed, left_on="candidate", right_index=True
  )
  table["ratio_to_chain"] = table.kl_mean / table.chain_mean
  table["rule_i"] = np.where(table.ratio_to_chain <= 2, "pass", "fail")
  return arms, table


def oracle_2x2(arms: pd.DataFrame) -> pd.DataFrame:
  """Null d = 10: cascade or true conditional PITs, at training x at test."""
  labels = {
    ("base", "cascade"): "cascade_train/cascade_test",
    ("traintrue", "cascade"): "true_train/cascade_test",
    ("base", "truetest"): "cascade_train/true_test",
    ("traintrue", "truetest"): "true_train/true_test",
  }
  rows = arms[arms.stage == "stage1"].copy()
  rows["cell"] = [labels.get((a, t)) for a, t in zip(rows.arm, rows.test_args)]
  rows = rows.dropna(subset=["cell"])
  wide = rows.pivot_table(
    index="seed", columns="cell", values="excess_over_chain"
  )
  wide = wide[list(labels.values())]
  wide.insert(0, "chain_kl", rows.groupby("seed")["chain_kl"].first())
  return wide.reset_index()


def error_corr(diag: Path, logs: str) -> pd.DataFrame:
  """Normal-scale h-errors at the true test arguments: per tree, overall."""
  rows = []
  pattern = re.compile(r"errcorr_(\w+?)_s(\d)_d(\d+)\.csv")
  for path in sorted((diag / "out").glob("*/errcorr_*.csv")):
    match = pattern.fullmatch(path.name)
    if match is None:
      continue
    arm, seed, d = match.group(1), int(match.group(2)), int(match.group(3))
    frame = pd.read_csv(path)
    frame.insert(0, "folds", 10 if arm == "pf10" else 5)
    frame.insert(0, "seed", seed)
    frame.insert(0, "d", d)
    frame["tree"] = frame["tree"].astype(str)
    rows.append(frame)
  overall = re.findall(
    r"\[(\w+?)_s(\d)_d(\d+)\] overall full_vs_fold ([0-9.]+) "
    r"fold_vs_fold ([0-9.]+)",
    logs,
  )
  seen = {}
  for arm, seed, d, full, fold in overall:
    seen[(arm, int(seed), int(d))] = (float(full), float(fold))
  rows.append(
    pd.DataFrame(
      [
        dict(
          d=d,
          seed=seed,
          folds=10 if arm == "pf10" else 5,
          tree="overall",
          full_vs_fold=full,
          fold_vs_fold=fold,
        )
        for (arm, seed, d), (full, fold) in seen.items()
      ]
    )
  )
  out = pd.concat(rows, ignore_index=True)
  return out.sort_values(["d", "folds", "seed"], kind="stable")


def null_d20(diag: Path) -> pd.DataFrame:
  """Null d = 20, seed 0: each arm's KL, whole and by tree band."""
  logs = read_logs(diag, "vd-null20-*.out")
  kl = logged_kl(logs)
  chain = re.findall(r"\[chain seed=0\] KL ([0-9.]+)", logs)
  rows = [dict(arm="chain", test_args="-", kl=float(chain[-1]))]
  for path in sorted((diag / "out" / "null20").glob("trees_*_s0_d20.csv")):
    tag = path.stem.removeprefix("trees_")
    arm, _, test_args = tag.removesuffix("_s0_d20").rpartition("_")
    per_tree = -pd.read_csv(path)["test_logc_sum"]
    rows.append(
      dict(arm=arm, test_args=test_args, kl=kl.get(tag), **bands(per_tree))
    )
  return pd.DataFrame(rows)


def null_first_run(diag: Path) -> pd.DataFrame:
  """The first null run (seed 0, 4096 test points): vine and chain by d."""
  logs = read_logs(diag, "vd-null-*.out")
  pattern = (
    r"\[null d=(\d+)\] (VINE|CHAIN) copula KL ([0-9.]+) per \w+ ([0-9.]+); "
    r"OOF-train KL ([0-9.]+)"
  )
  return pd.DataFrame(
    [
      dict(
        d=int(d),
        arm=arm.lower(),
        kl=float(kl),
        per_term=float(term),
        oof_train_kl=float(oof),
      )
      for d, arm, kl, term, oof in re.findall(pattern, logs)
    ]
  )


def oracle_d20(diag: Path) -> pd.DataFrame:
  """S1's d = 20 vine cell, rep 0: the fit and the true-structure oracles."""
  logs = read_logs(diag, "vd-cell20-*.out")
  rows = []
  hat = re.search(
    r"\[A_dissmann_marginpits\] copula mean log c-hat at test (-?[0-9.]+)",
    logs,
  )
  truth = re.search(r"truth ([0-9.]+), KL", logs)
  if hat and truth:
    rows.append(
      dict(
        fit="A: Dissmann structure, margins' PITs (S1 member 0 refit)",
        kl=float(truth.group(1)) - float(hat.group(1)),
      )
    )
  b = re.search(r"\[B_truestruct_truepits\] .* KL ([0-9.]+)", logs)
  if b:
    rows.append(
      dict(fit="B: true structure, true PITs, cascade test", kl=float(b[1]))
    )
  names = {
    "B_truestruct_truepits_truetest": "B: true structure, true PITs, "
    "true test arguments",
    "O_truetrain_cascadetest": "O: each edge trained on its true "
    "conditional PITs, cascade test",
    "O_truetrain_truetest": "O: each edge trained on its true conditional "
    "PITs, true test arguments",
  }
  for tag, name in names.items():
    frame = pd.read_csv(diag / "out" / "cell20_2x2" / f"trees_{tag}.csv")
    per_tree = bands(frame["kl_sum"])
    rows.append(dict(fit=name, kl=per_tree.pop("total"), **per_tree))
  return pd.DataFrame(rows)


def stage2_cells(stage2: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Per cell and arm: joint and copula KL at K = 1; seconds by step."""
  scores, times = [], []
  for cell in sorted(stage2.glob("*/cells/*")):
    if not (cell / "DONE").exists():
      continue
    s = pd.read_parquet(cell / "scores.parquet")
    scores.append(s[(s.n_test == s.n_test.max()) & (s.k == 1)])
    times.append(pd.read_parquet(cell / "timing.parquet"))
  s = pd.concat(scores, ignore_index=True)
  t = pd.concat(times, ignore_index=True)
  index = ["backend", "d", "dgp", "rep", "cell"]
  kl = s.pivot_table(
    index=[*index, "decomposition"], columns="metric", values="value"
  ).reset_index()
  t["arm"] = t.decomposition.astype(object).fillna("shared")
  t["part"] = t.step.map(
    {"copula_fit": "fit", "copula_eval": "eval", "copula_eval_true": "eval"}
  ).fillna("other")
  sec = t.pivot_table(
    index=[*index, "arm"], columns="part", values="seconds", aggfunc="sum"
  ).fillna(0.0)
  sec["seconds"] = sec.sum(axis=1)
  sec = sec.reset_index().rename(columns={"arm": "decomposition"})
  sec = sec.rename(
    columns={"fit": "fit_s", "eval": "eval_s", "other": "other_s"}
  )
  cells = kl.merge(sec, on=[*index, "decomposition"], how="outer")
  cells = cells.rename(columns={"decomposition": "arm"})
  cells = cells.sort_values([*index, "arm"]).reset_index(drop=True)
  cost = cells.pivot_table(index=index, columns="arm", values="seconds")
  return cells, cost


def paired(cells: pd.DataFrame, new: str, old: str) -> pd.DataFrame:
  """Rule (ii)'s paired comparison of two vine trainings, by backend and d."""
  out = []
  wide = cells.pivot_table(
    index=["backend", "d", "dgp", "rep"],
    columns="arm",
    values=["copula_kl", "kl"],
  )
  for metric in ("copula_kl", "kl"):
    if (metric, new) not in wide or (metric, old) not in wide:
      continue
    diff = (wide[(metric, new)] - wide[(metric, old)]).dropna()
    for (backend, d), x in diff.groupby(level=["backend", "d"]):
      by = x.groupby(level="dgp")
      means = by.mean()
      se = float(np.sqrt((by.var(ddof=1) / by.count()).sum()) / len(means))
      mean = float(means.mean())
      out.append(
        dict(
          comparison=f"{new} - {old}",
          backend=backend,
          d=d,
          metric=metric,
          cells=len(x),
          mean_diff=mean,
          se=se,
          z=mean / se if se > 0 else np.nan,
          plain_mean=float(x.mean()),
          plain_se=float(x.std(ddof=1) / np.sqrt(len(x))),
          differences=" ".join(f"{v:+.4f}" for v in x.to_numpy()),
        )
      )
  return pd.DataFrame(out)


def costs(cells: pd.DataFrame, trainings: list[str]) -> pd.DataFrame:
  """Rule (iii): mean seconds per cell; ratios to vine and to vine-folds10.

  A cell's cost is its shared steps, the chain and the one vine arm.
  """
  index = ["backend", "d"]
  sec = cells.pivot_table(
    index=[*index, "cell"], columns="arm", values=["seconds", "fit_s", "eval_s"]
  )
  out = []
  for (backend, d), g in sec.groupby(level=index):
    for arm in ["vine", *trainings]:
      if ("seconds", arm) not in g or g[("seconds", arm)].isna().all():
        continue
      both = g[g[("seconds", arm)].notna()]
      base = both[("seconds", "shared")] + both[("seconds", "chain")]
      row = dict(
        backend=backend,
        d=d,
        arm=arm,
        cells=len(both),
        shared_s=both[("seconds", "shared")].mean(),
        chain_s=both[("seconds", "chain")].mean(),
        arm_s=both[("seconds", arm)].mean(),
        arm_fit_s=both[("fit_s", arm)].mean(),
        arm_eval_s=both[("eval_s", arm)].mean(),
        cell_s=(base + both[("seconds", arm)]).mean(),
      )
      for ref in ("vine", "vine-folds10"):
        if arm == "vine" or ref == arm or ("seconds", ref) not in both:
          continue
        name = ref.removeprefix("vine-") if ref != "vine" else "vine"
        row[f"cell_ratio_to_{name}"] = row["cell_s"] / (
          (base + both[("seconds", ref)]).mean()
        )
        row[f"arm_ratio_to_{name}"] = (
          row["arm_s"] / both[("seconds", ref)].mean()
        )
        row[f"fit_ratio_to_{name}"] = (
          row["arm_fit_s"] / both[("fit_s", ref)].mean()
        )
      out.append(row)
  return pd.DataFrame(out)


def single_cells(stage2: Path) -> pd.DataFrame:
  """The one-cell runs (d = 20, Nori): each arm, paired over test points.

  A KL is minus the mean log ratio over the cell's test points, and its SE
  the test points' standard error; a difference between two arms is paired
  by test point.
  """
  rows = []
  for path in sorted(stage2.glob("[dn]*/cells/*/pointwise.parquet")):
    frame = pd.read_parquet(path)
    cell = str(frame["cell"].iloc[0])
    for metric, column in (
      ("copula_kl", "copula_log_ratio"),
      ("kl", "log_ratio"),
    ):
      wide = frame.pivot_table(
        index="test_index", columns="decomposition", values=column
      )
      n = len(wide)
      for arm in wide.columns:
        x = -wide[arm]
        row = dict(cell=cell, metric=metric, arm=arm, value=x.mean())
        row["se"] = x.std(ddof=1) / np.sqrt(n)
        for ref in ("vine", "vine-folds10"):
          if ref in wide and ref != arm and arm.startswith("vine"):
            diff = wide[ref] - wide[arm]
            row[f"minus_{ref}"] = diff.mean()
            row[f"minus_{ref}_se"] = diff.std(ddof=1) / np.sqrt(n)
        rows.append(row)
  return pd.DataFrame(rows)


def cell_r10_trees(
  diag: Path, logs: str, cells: pd.DataFrame
) -> pd.DataFrame | None:
  """Stage 2's d = 20 cell refit outside the runner: mean log c-hat by tree.

  Diagnostic: ``diag.py cell --rep 10`` refits the cell's margins and its
  vine at each fold count on the cell's first 2048 test points, so its KL
  sits beside the study cell's own (``study_copula_kl``, 8192 points) and
  differs from it by GPU non-determinism and the test points. The fitted
  structure is not the truth's, so the KL is not split by tree; the mean
  log c-hat is, summed over each band's edges.
  """
  folder = diag / "out" / "cell20_r10"
  if not folder.exists():
    return None
  kl = logged_kl(logs)
  rows = []
  for path in sorted(folder.glob("trees_A_*.csv")):
    tag = path.stem.removeprefix("trees_")
    frame = pd.read_csv(path)
    per_tree = bands(frame["test_logc_sum"])
    arm = {"": "vine", "_pf10": "vine-folds10", "_pf20": "vine-folds20"}[
      tag.removeprefix("A_dissmann_marginpits")
    ]
    study = cells[(cells.d == 20) & (cells.rep == 10) & (cells.arm == arm)]
    row = dict(
      fit=tag,
      arm=arm,
      refit_copula_kl=kl.get(tag),
      study_copula_kl=study.copula_kl.iloc[0] if len(study) else np.nan,
    )
    row.update({f"logc_{k}": v for k, v in per_tree.items()})
    for column in ("sd_train", "sd_test", "near_train", "near_test"):
      row[f"{column}_t6+"] = float(frame[column].iloc[6:].mean())
    rows.append(row)
  return pd.DataFrame(rows) if rows else None


def main() -> None:
  """Write every table and the report."""
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--diag", type=Path, required=True)
  parser.add_argument("--stage2", type=Path, required=True)
  parser.add_argument("--summary", type=Path, required=True)
  args = parser.parse_args()
  out = args.summary
  out.mkdir(parents=True, exist_ok=True)
  logs = read_logs(args.diag)
  tables: dict[str, pd.DataFrame] = {}
  arms, tables["stage1_candidates"] = stage1(args.diag)
  tables["stage1_null_d10_arms"] = arms
  tables["oracle_2x2_null_d10"] = oracle_2x2(arms)
  tables["error_corr"] = error_corr(args.diag, logs)
  tables["null_first_run"] = null_first_run(args.diag)
  tables["null_d20"] = null_d20(args.diag)
  tables["oracle_cell_d20_r0"] = oracle_d20(args.diag)
  cells, _ = stage2_cells(args.stage2)
  tables["cells"] = cells
  trainings = [
    a for a in ("vine-folds10", "vine-folds20") if a in set(cells.arm)
  ]
  rule_ii = [paired(cells, t, "vine") for t in trainings]
  if len(trainings) == 2:
    rule_ii.append(paired(cells, "vine-folds20", "vine-folds10"))
  tables["rule_ii"] = pd.concat(rule_ii, ignore_index=True)
  tables["rule_iii"] = costs(cells, trainings)
  tables["single_cells"] = single_cells(args.stage2)
  r10 = cell_r10_trees(args.diag, logs, cells)
  if r10 is not None:
    tables["cell_d20_r10_trees"] = r10
  for name, frame in tables.items():
    frame.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
  with pd.option_context(
    "display.width", 200, "display.max_columns", 30, "display.precision", 4
  ):
    text = [RULES]
    for name, frame in tables.items():
      if name in ("cells", "stage1_null_d10_arms", "error_corr"):
        continue
      text += [f"== {name}", frame.to_string(index=False), ""]
    overall = tables["error_corr"]
    overall = overall[overall.tree == "overall"]
    text += ["== error_corr (overall)", overall.to_string(index=False), ""]
    (out / "report.txt").write_text("\n".join(text))
  print((out / "report.txt").read_text())


if __name__ == "__main__":
  main()
