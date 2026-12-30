"""WS-VD diagnostics: per-tree decomposition of a fitted RosenblattVinecop.

Modes
  cell  : the S1 cell (vine DGP, d, n=1000, TabPFN, rep 0); fits
          (A) Dissmann vine on the margins' OOF PITs (as S1 member 0),
          (B) the TRUE structure vine on the true PITs (per-edge truth).
  null  : independence truth, uniform PITs + 4 irrelevant covariates;
          Dissmann vine and one chain, d in --ds.
Writes per-edge CSVs and prints per-tree tables.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch

from npcc.core import RosenblattChaincop, RosenblattVinecop
from npcc.core.bicop import RosenblattBicop
from npcc.core.vinecop import select_structure
from npcc.experiments.dgps import _rvine
from npcc.experiments.study import runner as R
from npcc.experiments.study.config import load_study

EPS = 1e-6
NEAR = 1e-4
CONFIG = "/srv/beegfs/scratch/users/v/vattert/npcc-s1-src-142b632/configs/study_s1.toml"

# ---- record what every pair is fitted on -------------------------------
FIT_RECORD: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
_orig_fit = RosenblattBicop.fit


def _rec_fit(self, u, controls=None, *, var_types=None, x=None):  # noqa: ANN001, ANN202 - records the fit inputs
  FIT_RECORD[id(self)] = (
    torch.as_tensor(u).detach().cpu().clone(),
    None if x is None else torch.as_tensor(x).detach().cpu().clone(),
  )
  return _orig_fit(self, u, controls, var_types=var_types, x=x)


RosenblattBicop.fit = _rec_fit


def near_share(a: torch.Tensor) -> float:
  a = a[~torch.isnan(a)]
  return float(((a <= EPS + NEAR) | (a >= 1 - EPS - NEAR)).double().mean())


def sdn(a: torch.Tensor) -> float:
  a = a[~torch.isnan(a)].clamp(1e-12, 1 - 1e-12)
  return float(torch.special.ndtri(a).std())


def sd(a: torch.Tensor) -> float:
  a = a[~torch.isnan(a)]
  return float(a.std())


def cascade(structure, pair_at, u: torch.Tensor, x: torch.Tensor | None):
  """vinecopulib's pdf recursion; pair_at(tree, edge, args, ctx) ->
  (logpdf, logf1, logf2, h1 or None, h2 or None) per edge."""
  d = int(structure.dim)
  order = structure.order
  hfunc2 = [u[:, order[j] - 1] for j in range(d)]
  hfunc1 = list(hfunc2)
  rows = []
  total = torch.zeros(u.shape[0], dtype=torch.float64)
  for tree in range(d - 1):
    next1, next2 = list(hfunc1), list(hfunc2)
    for edge in range(d - tree - 1):
      m = structure.min_array(tree, edge)
      second = (
        hfunc2[m - 1]
        if m == structure.struct_array(tree, edge, True)
        else hfunc1[m - 1]
      )
      args = torch.column_stack([hfunc2[edge], second])
      cond = _rvine.conditioning_indices(structure, tree, edge)
      need1 = structure.needed_hfunc1(tree, edge)
      last = edge == d - tree - 2
      need2 = last or structure.needed_hfunc2(tree, edge)
      lp, lf1, lf2, h1, h2 = pair_at(tree, edge, args, cond, need1, need2)
      total += lp
      if need1:
        next1[edge] = h1
      if need2:
        next2[edge] = h2
      rows.append(
        dict(tree=tree, edge=edge, args=args, logpdf=lp, logf1=lf1, logf2=lf2)
      )
    hfunc1, hfunc2 = next1, next2
  return total, rows


def fitted_pair_at(vine: RosenblattVinecop, u, x, device):
  def at(tree, edge, args, cond, need1, need2):
    pair = vine.pair_copulas[tree][edge]
    parts = [u[:, cond]] if cond else []
    if x is not None:
      parts.append(x)
    ctx = torch.cat(parts, dim=1).to(device) if parts else None
    a = args.to(device)
    f1, f2 = pair.pdf_by_direction(a, x=ctx)
    f1, f2 = f1.double().cpu(), f2.double().cpu()
    tiny = torch.finfo(torch.float64).tiny
    lp = torch.log(torch.clamp(0.5 * (f1 + f2), min=tiny))
    h1 = pair.hfunc1(a, x=ctx).double().cpu() if need1 else None
    h2 = pair.hfunc2(a, x=ctx).double().cpu() if need2 else None
    return (
      lp,
      torch.log(torch.clamp(f1, min=tiny)),
      torch.log(torch.clamp(f2, min=tiny)),
      h1,
      h2,
    )

  return at


def true_pair_at(truth, x):
  par_fn = truth._parameter_fn(x.numpy())

  def at(tree, edge, args, cond, need1, need2):
    a = args.numpy()
    par = par_fn(tree, edge, U_TRUE_NP[:, cond])
    cop = truth._pairs[tree][edge]
    lp = torch.from_numpy(np.log(cop.pdf(a, parameters=par)))
    h1 = torch.from_numpy(cop.hfunc1(a, parameters=par)) if need1 else None
    h2 = torch.from_numpy(cop.hfunc2(a, parameters=par)) if need2 else None
    return lp, lp, lp, h1, h2

  return at


U_TRUE_NP = None


def identity_rows(structure, u):
  """Cascade arguments under the independence truth: h1(a, b) = b, h2(a, b) = a."""
  z = torch.zeros(u.shape[0], dtype=torch.float64)

  def at(tree, edge, args, cond, need1, need2):
    return z, z, z, args[:, 1].clone(), args[:, 0].clone()

  return cascade(structure, at, u, None)[1]


def analyze(
  tag,
  vine,
  structure,
  u_tr,
  x_tr,
  u_te,
  x_te,
  device,
  truth=None,
  out=None,
  pair_at=None,
  null_truth=False,
  kl_truth=None,
):
  """Per-edge table: test logs, OOF train logs, PIT spreads, clamp shares."""
  t0 = time.time()
  pa = (pair_at or fitted_pair_at)(vine, u_te, x_te, device)
  total, rows = cascade(structure, pa, u_te, x_te)
  lib = (
    vine.pair_average_logpdf(
      u_te.to(device), x=None if x_te is None else x_te.to(device)
    )
    .double()
    .cpu()
  )
  print(
    f"[{tag}] cascade vs library logpdf max abs diff {float((total - lib).abs().max()):.3e}",
    flush=True,
  )
  true_rows = None
  arrays = {}
  if truth is not None:
    global U_TRUE_NP
    U_TRUE_NP = u_te.numpy()
    ttot, true_rows = cascade(structure, true_pair_at(truth, x_te), u_te, x_te)
    tc = truth.copula_logpdf(u_te, x_te).double()
    print(
      f"[{tag}] true per-edge sum vs truth.copula_logpdf max abs diff {float((ttot - tc).abs().max()):.3e}",
      flush=True,
    )
    U_TRUE_NP = u_tr.cpu().numpy()
    _, true_tr_rows = cascade(
      structure, true_pair_at(truth, x_tr.cpu()), u_tr.cpu(), x_tr.cpu()
    )
  if null_truth:
    true_tr_rows = identity_rows(structure, u_tr.cpu())
    true_te_rows = identity_rows(structure, u_te.cpu())
  arrays = {}
  recs = []
  order_ok = True
  for i, r in enumerate(rows):
    pair = vine.pair_copulas[r["tree"]][r["edge"]]
    u_fit, x_fit = FIT_RECORD[id(pair)]
    cond = _rvine.conditioning_indices(structure, r["tree"], r["edge"])
    if cond:
      same = torch.equal(x_fit[:, : len(cond)], u_tr[:, cond].cpu())
      order_ok &= same
    oof = pair.fitted_logpdf().double().cpu()
    rec = dict(
      tag=tag,
      tree=r["tree"],
      edge=r["edge"],
      n_cond=len(cond),
      test_logc=float(r["logpdf"].mean()),
      test_logf1=float(r["logf1"].mean()),
      test_logf2=float(r["logf2"].mean()),
      oof_train_logc=float(torch.nanmean(oof)),
      sd_test=sd(r["args"]),
      sd_train=sd(u_fit),
      sdn_test=sdn(r["args"]),
      sdn_train=sdn(u_fit),
      near_test=near_share(r["args"]),
      near_train=near_share(u_fit),
      min_test=float(r["args"].min()),
      max_test=float(r["args"].max()),
    )
    if true_rows is not None:
      tr = true_rows[i]
      rec["true_logc"] = float(tr["logpdf"].mean())
      rec["sd_test_trueargs"] = sd(tr["args"])
      rec["arg_rmse_vs_true"] = float(
        ((r["args"] - tr["args"]) ** 2).mean().sqrt()
      )
      ttr = true_tr_rows[i]
      rec["train_arg_rmse_vs_true"] = float(
        ((u_fit - ttr["args"]) ** 2).mean().sqrt()
      )
      rec["true_logc_train"] = float(ttr["logpdf"].mean())
      arrays[f"true_train_{i}"] = ttr["args"].numpy()
      arrays[f"true_test_{i}"] = tr["args"].numpy()
    if null_truth:
      rec["train_arg_rmse_vs_true"] = float(
        ((u_fit - true_tr_rows[i]["args"]) ** 2).mean().sqrt()
      )
      rec["arg_rmse_vs_true"] = float(
        ((r["args"] - true_te_rows[i]["args"]) ** 2).mean().sqrt()
      )
    arrays[f"fit_args_{i}"] = u_fit.numpy()
    arrays[f"test_args_{i}"] = r["args"].numpy()
    arrays[f"test_logc_{i}"] = r["logpdf"].numpy()
    arrays[f"oof_logc_{i}"] = oof.numpy()
    recs.append(rec)
  df = pd.DataFrame(recs)
  print(
    f"[{tag}] fit-time u_D columns == data columns at every edge: {order_ok}",
    flush=True,
  )
  print(
    f"[{tag}] copula mean log c-hat at test {float(lib.mean()):.3f}"
    + (
      ""
      if truth is None
      else f", truth {float(truth.copula_logpdf(u_te, x_te).mean()):.3f}, KL {float((truth.copula_logpdf(u_te, x_te) - lib).mean()):.3f}"
    ),
    flush=True,
  )
  if kl_truth is not None:
    print(
      f"[{tag}] VINE copula KL {float((kl_truth.copula_logpdf(u_te, x_te) - lib).mean()):.4f}",
      flush=True,
    )
  agg = {c: "mean" for c in df.columns if c not in ("tag", "tree", "edge")}
  per_tree = df.groupby("tree").agg(agg)
  per_tree["edges"] = df.groupby("tree").size()
  per_tree["test_logc_sum"] = df.groupby("tree")["test_logc"].sum()
  if "true_logc" in df:
    per_tree["kl_sum"] = df.groupby("tree").apply(
      lambda g: (g.true_logc - g.test_logc).sum()
    )
  with pd.option_context(
    "display.width", 250, "display.max_columns", 40, "display.precision", 4
  ):
    print(per_tree.to_string(), flush=True)
  if out is not None:
    df.to_csv(out / f"edges_{tag}.csv", index=False)
    per_tree.to_csv(out / f"trees_{tag}.csv")
    np.savez_compressed(out / f"arrays_{tag}.npz", **arrays)
  print(f"[{tag}] analysis {time.time() - t0:.0f}s", flush=True)
  return df


def get_cell(d: int, rep: int = 0, path: str = CONFIG):
  config = load_study(path)
  cells = R.resolve_cells(config, 317, reps=[rep])
  cell = next(
    c
    for c in cells
    if c.dgp.label == "vine"
    and c.d == d
    and c.n == 1000
    and c.backend == "tabpfn-quantiles"
    and c.rep == rep
  )
  return config, cell


def oracle_test_factory(truth):
  """Fitted pair densities, true h-functions: the test arguments are the true conditional PITs."""

  def factory(vine, u, x, device):
    base = fitted_pair_at(vine, u, x, device)
    true_at = true_pair_at(truth, x)

    def at(tree, edge, args, cond, need1, need2):
      global U_TRUE_NP
      U_TRUE_NP = u.numpy()
      lp, lf1, lf2, _, _ = base(tree, edge, args, cond, False, False)
      _, _, _, h1, h2 = true_at(tree, edge, args, cond, need1, need2)
      return lp, lf1, lf2, h1, h2

    return at

  return factory


def mode_cell(args, out, device):
  config, cell = get_cell(args.d, args.rep, args.config)
  print("cell", cell.key, flush=True)
  seeds = R.cell_seeds(cell, config, 317)
  torch.manual_seed(seeds["torch"])
  timer = R.StepTimer(device, cell.axes())
  truth = R.draw_truth(cell, seeds["truth"], R.DGPS)
  g = torch.Generator().manual_seed(seeds["train"])
  x = truth.sample_x(cell.n, g)
  y = truth.sample(x, g)
  test = R._test_design(truth, config, seeds["test"], timer, R.DGPS.test_points)
  m = args.test_points
  x_te, u_te = test.x[:m], test.u_true[:m]
  controls = R.copula_controls(config, cell, "tabpfn-quantiles", device)
  print("controls", controls, flush=True)
  u_true_tr = truth.margin_cdf(y, x).clamp(1e-10, 1 - 1e-10)
  if "M" in args.parts or "A" in args.parts:
    t0 = time.time()
    torch.manual_seed(seeds["torch"])
    parts = R._icl_margins(config, cell, timer, device, (x, y), test)
    u_m_tr = parts.u.double().cpu()
    u_m_te = parts.u_test.double().cpu()[:m]
    recs = []
    for j in range(cell.d):
      recs.append(
        dict(
          var=j,
          rmse_train_oof=float(
            ((u_m_tr[:, j] - u_true_tr[:, j]) ** 2).mean().sqrt()
          ),
          rmse_test=float(((u_m_te[:, j] - u_te[:, j]) ** 2).mean().sqrt()),
          sd_train=sd(u_m_tr[:, j]),
          sd_test=sd(u_m_te[:, j]),
          sdn_train=sdn(u_m_tr[:, j]),
          sdn_test=sdn(u_m_te[:, j]),
          near_train=near_share(u_m_tr[:, j]),
          near_test=near_share(u_m_te[:, j]),
        )
      )
    mdf = pd.DataFrame(recs)
    mdf.to_csv(out / "chain_inputs.csv", index=False)
    print("chain/margin inputs (margins' PITs vs true PITs):", flush=True)
    print(mdf.round(4).to_string(), flush=True)
  if "A" in args.parts:
    u_m = parts.u.double().cpu()
    print(
      f"margins {time.time() - t0:.0f}s; OOF PIT vs true PIT rmse {float(((u_m - u_true_tr) ** 2).mean().sqrt()):.4f}",
      flush=True,
    )
    seed = R.member_seed(cell, config, 317, "vine")
    structure = select_structure(u_m)
    for k in args.folds:
      ctl = dataclasses.replace(controls, pit_folds=k)
      tag = "A_dissmann_marginpits" + ("" if k == cell.pit_folds else f"_pf{k}")
      torch.manual_seed(seed)
      t0 = time.time()
      vine = RosenblattVinecop(None, structure, device=device)
      vine.fit(u_m.to(device), ctl, x=x.to(device))
      print(f"[{tag}] fit {time.time() - t0:.0f}s", flush=True)
      analyze(
        tag,
        vine,
        structure,
        u_m,
        x,
        u_te,
        x_te,
        device,
        out=out,
        kl_truth=truth,
      )
      del vine
      torch.cuda.empty_cache()
  if "B" in args.parts:
    structure = truth.structure
    t0 = time.time()
    vine = RosenblattVinecop(None, structure, device=device)
    vine.fit(u_true_tr.to(device), controls, x=x.to(device))
    print(f"[B] fit {time.time() - t0:.0f}s", flush=True)
    if "b" not in args.parts:
      analyze(
        "B_truestruct_truepits",
        vine,
        structure,
        u_true_tr,
        x,
        u_te,
        x_te,
        device,
        truth=truth,
        out=out,
      )
    analyze(
      "B_truestruct_truepits_truetest",
      vine,
      structure,
      u_true_tr,
      x,
      u_te,
      x_te,
      device,
      truth=truth,
      out=out,
      pair_at=oracle_test_factory(truth),
    )
    del vine
    torch.cuda.empty_cache()
  if "O" in args.parts:
    # Oracle training: every edge of the true structure fitted on the true
    # conditional PITs of the training rows, with context [u_D, x].
    global U_TRUE_NP
    structure = truth.structure
    U_TRUE_NP = u_true_tr.numpy()
    _, true_tr_rows = cascade(structure, true_pair_at(truth, x), u_true_tr, x)
    torch.manual_seed(seeds["torch"])
    t0 = time.time()
    d = cell.d
    pairs = [[None] * (d - t - 1) for t in range(d - 1)]
    for r in true_tr_rows:
      t, e = r["tree"], r["edge"]
      cond = _rvine.conditioning_indices(structure, t, e)
      ctx = torch.cat([u_true_tr[:, cond], x], dim=1) if cond else x
      pairs[t][e] = RosenblattBicop(controls).fit(
        r["args"].clamp(1e-10, 1 - 1e-10).to(device), x=ctx.to(device)
      )
    vine = RosenblattVinecop(pairs, structure, device=device)
    print(f"[O] oracle fit {time.time() - t0:.0f}s", flush=True)
    analyze(
      "O_truetrain_cascadetest",
      vine,
      structure,
      u_true_tr,
      x,
      u_te,
      x_te,
      device,
      truth=truth,
      out=out,
    )
    analyze(
      "O_truetrain_truetest",
      vine,
      structure,
      u_true_tr,
      x,
      u_te,
      x_te,
      device,
      truth=truth,
      out=out,
      pair_at=oracle_test_factory(truth),
    )


def mode_null(args, out, device):
  for d in args.ds:
    config, cell = get_cell(20)
    controls = R.copula_controls(config, cell, "tabpfn-quantiles", device)
    g = torch.Generator().manual_seed(1000 + d)
    u = torch.rand((args.n, d), generator=g, dtype=torch.float64)
    x = torch.rand((args.n, 4), generator=g, dtype=torch.float64)
    u_te = torch.rand((args.test_points, d), generator=g, dtype=torch.float64)
    x_te = torch.rand((args.test_points, 4), generator=g, dtype=torch.float64)
    structure = select_structure(u)
    t0 = time.time()
    vine = RosenblattVinecop(None, structure, device=device)
    vine.fit(u.to(device), controls, x=x.to(device))
    print(f"[null d={d}] vine fit {time.time() - t0:.0f}s", flush=True)
    df = analyze(
      f"null_d{d}_vine", vine, structure, u, x, u_te, x_te, device, out=out
    )
    kl = -df.test_logc.sum()
    print(
      f"[null d={d}] VINE copula KL {kl:.3f} per edge {kl / len(df):.4f}; OOF-train KL {-df.oof_train_logc.sum():.3f}",
      flush=True,
    )
    del vine
    t0 = time.time()
    chain = RosenblattChaincop(list(range(1, d + 1)), device=device)
    chain.fit(u.to(device), controls, x=x.to(device))
    lc = chain.logpdf(u_te.to(device), x=x_te.to(device)).double().cpu()
    oof = chain.fitted_logpdf().double().cpu()
    print(
      f"[null d={d}] CHAIN copula KL {-float(lc.mean()):.3f} per factor {-float(lc.mean()) / (d - 1):.4f}; OOF-train KL {-float(torch.nanmean(oof)):.3f}; fit+eval {time.time() - t0:.0f}s",
      flush=True,
    )
    del chain
    torch.cuda.empty_cache()


def mode_pair(args, out, device):
  """T4: one pair on independent uniforms, 4 covariates + k extra uniforms."""
  config, cell = get_cell(20)
  controls = R.copula_controls(config, cell, "tabpfn-quantiles", device)
  recs = []
  for k in args.ks:
    for rep in range(args.reps):
      g = torch.Generator().manual_seed(5000 + 100 * k + rep)
      n, m = args.n, args.test_points
      u = torch.rand((n, 2), generator=g, dtype=torch.float64)
      x = torch.rand((n, 4 + k), generator=g, dtype=torch.float64)
      u_te = torch.rand((m, 2), generator=g, dtype=torch.float64)
      x_te = torch.rand((m, 4 + k), generator=g, dtype=torch.float64)
      pair = RosenblattBicop(controls)
      t0 = time.time()
      pair.fit(u.to(device), x=x.to(device))
      lt = pair.log_pdf(u_te.to(device), x=x_te.to(device)).double().cpu()
      f1, f2 = pair.pdf_by_direction(u_te.to(device), x=x_te.to(device))
      oof = pair.fitted_logpdf().double().cpu()
      h_te = pair.hfunc1(u_te.to(device), x=x_te.to(device)).double().cpu()
      h_oof = pair.fitted_hfunc1().double().cpu()
      rec = dict(
        k=k,
        rep=rep,
        n_features=1 + 4 + k,
        test_logc=float(lt.mean()),
        test_logf1=float(torch.log(f1).mean()),
        test_logf2=float(torch.log(f2).mean()),
        oof_logc=float(oof.mean()),
        q01_test=float(lt.quantile(0.01)),
        min_oof=float(oof.min()),
        sd_h_test=sd(h_te),
        sd_h_oof=sd(h_oof),
        near_h_test=near_share(h_te),
        near_h_oof=near_share(h_oof),
        secs=time.time() - t0,
      )
      print(rec, flush=True)
      recs.append(rec)
  df = pd.DataFrame(recs)
  df.to_csv(out / "pair.csv", index=False)
  with pd.option_context(
    "display.width", 250, "display.max_columns", 40, "display.precision", 4
  ):
    print(df.groupby("k").mean().to_string(), flush=True)


def fold_models(mg):
  from npcc.core._crossfit import fold_assignment  # noqa: PLC0415

  x, y, z, features = mg._fit_rows
  folds = fold_assignment(
    torch.cat([x, y.unsqueeze(1)], dim=1), mg.pit_folds
  ).to(y.device)
  models = []
  for f in range(int(folds.max()) + 1):
    held = folds == f
    m = mg._fold_copy()
    m._fit_model(features[~held], z[~held])
    models.append(m)
  return models


def foldavg_pair_at(vine, u, x, device):
  """Arm (b): pair densities from the full model, h from the fold models' mean."""
  base = fitted_pair_at(vine, u, x, device)

  def at(tree, edge, args, cond, need1, need2):
    lp, lf1, lf2, _, _ = base(tree, edge, args, cond, False, False)
    pair = vine.pair_copulas[tree][edge]
    parts = [u[:, cond]] if cond else []
    if x is not None:
      parts.append(x)
    ctx = torch.cat(parts, dim=1).to(device)
    a = args.to(device)
    h1 = h2 = None
    with torch.inference_mode():
      if need1:
        feats = pair._features(a[:, 0], ctx)
        h1 = (
          pair._kept_inside(
            torch.stack(
              [m.cdf(a[:, 1], x=feats) for m in fold_models(pair.v_given_ux_)]
            ).mean(0)
          )
          .double()
          .cpu()
        )
      if need2:
        feats = pair._features(a[:, 1], ctx)
        h2 = (
          pair._kept_inside(
            torch.stack(
              [m.cdf(a[:, 0], x=feats) for m in fold_models(pair.u_given_vx_)]
            ).mean(0)
          )
          .double()
          .cpu()
        )
    return lp, lf1, lf2, h1, h2

  return at


FOLD_CACHE: dict = {}


def singlefold_factory(k):
  """Fold k's models everywhere: inputs from fold k's h, density from fold k's pdfs."""

  def factory(vine, u, x, device):
    tiny = torch.finfo(torch.float64).tiny

    def at(tree, edge, args, cond, need1, need2):
      pair = vine.pair_copulas[tree][edge]
      key = id(pair)
      if key not in FOLD_CACHE:
        FOLD_CACHE[key] = (
          fold_models(pair.v_given_ux_),
          fold_models(pair.u_given_vx_),
        )
      m1, m2 = FOLD_CACHE[key][0][k], FOLD_CACHE[key][1][k]
      parts = [u[:, cond]] if cond else []
      if x is not None:
        parts.append(x)
      ctx = torch.cat(parts, dim=1).to(device)
      a = args.to(device)
      with torch.inference_mode():
        fa = pair._features(a[:, 0], ctx)
        fb = pair._features(a[:, 1], ctx)
        f1 = m1.pdf(a[:, 1], x=fa).double().cpu()
        f2 = m2.pdf(a[:, 0], x=fb).double().cpu()
        h1 = (
          pair._kept_inside(m1.cdf(a[:, 1], x=fa)).double().cpu()
          if need1
          else None
        )
        h2 = (
          pair._kept_inside(m2.cdf(a[:, 0], x=fb)).double().cpu()
          if need2
          else None
        )
      lp = torch.log(torch.clamp(0.5 * (f1 + f2), min=tiny))
      return (
        lp,
        torch.log(torch.clamp(f1, min=tiny)),
        torch.log(torch.clamp(f2, min=tiny)),
        h1,
        h2,
      )

    return at

  return factory


def error_corr(vine, structure, u_te, x_te, device, out, tag):
  """Null only: per tree, corr of normal-scale h errors at the true arguments,
  full model vs each fold model and fold vs fold."""
  rows = identity_rows(structure, u_te)
  recs = []
  for r in rows:
    t, e = r["tree"], r["edge"]
    if t == len(vine.pair_copulas) - 1 and False:
      continue
    pair = vine.pair_copulas[t][e]
    cond = _rvine.conditioning_indices(structure, t, e)
    parts = [u_te[:, cond]] if cond else []
    parts.append(x_te)
    ctx = torch.cat(parts, dim=1).to(device)
    a = r["args"].to(device)
    key = id(pair)
    if key not in FOLD_CACHE:
      FOLD_CACHE[key] = (
        fold_models(pair.v_given_ux_),
        fold_models(pair.u_given_vx_),
      )
    for di, (mg, val, given) in enumerate(
      (
        (pair.v_given_ux_, a[:, 1], a[:, 0]),
        (pair.u_given_vx_, a[:, 0], a[:, 1]),
      )
    ):
      feats = pair._features(given, ctx)
      truth_z = torch.special.ndtri(val.double().cpu())

      def err(model):
        with torch.inference_mode():
          h = pair._kept_inside(model.cdf(val, x=feats)).double().cpu()
        return torch.special.ndtri(h) - truth_z

      ef = err(mg)
      eks = [err(m) for m in FOLD_CACHE[key][di]]
      corr = lambda p, q: float(torch.corrcoef(torch.stack([p, q]))[0, 1])
      fv = np.mean([corr(ef, ek) for ek in eks])
      ff = np.mean(
        [
          corr(eks[i], eks[j])
          for i in range(len(eks))
          for j in range(i + 1, len(eks))
        ]
      )
      recs.append(
        dict(
          tree=t,
          edge=e,
          dir=di,
          full_vs_fold=fv,
          fold_vs_fold=ff,
          sd_err_full=float(ef.std()),
          sd_err_fold=float(np.mean([float(ek.std()) for ek in eks])),
        )
      )
  df = pd.DataFrame(recs)
  agg = df.groupby("tree")[
    ["full_vs_fold", "fold_vs_fold", "sd_err_full", "sd_err_fold"]
  ].mean()
  agg.to_csv(out / f"errcorr_{tag}.csv")
  print(
    f"[{tag}] normal-scale h-error correlations at the true test arguments, by tree",
    flush=True,
  )
  print(agg.round(4).to_string(), flush=True)
  print(
    f"[{tag}] overall full_vs_fold {df.full_vs_fold.mean():.4f} fold_vs_fold {df.fold_vs_fold.mean():.4f}",
    flush=True,
  )


def truth_null_pair_at(vine, u, x, device):
  """Oracle test arguments under the null: h1(a, b) = b, h2(a, b) = a."""
  base = fitted_pair_at(vine, u, x, device)

  def at(tree, edge, args, cond, need1, need2):
    lp, lf1, lf2, _, _ = base(tree, edge, args, cond, False, False)
    return lp, lf1, lf2, args[:, 1].clone(), args[:, 0].clone()

  return at


def mode_arms(args, out, device):
  """Stage 1 on the null: oracle 2x2, ranks, 10 folds, pit_folds=1, fold-average."""
  import dataclasses  # noqa: PLC0415
  from npcc.core import vinecop as V  # noqa: PLC0415

  orig1, orig2 = V._TrainingPair.hfunc1, V._TrainingPair.hfunc2

  def ranked(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(
      1, v.numel() + 1, dtype=v.dtype, device=v.device
    )
    return r / (v.numel() + 1)

  d = args.d
  config, cell = get_cell(20)
  controls = R.copula_controls(config, cell, "tabpfn-quantiles", device)
  summary = []
  for seed in args.seeds:
    g = torch.Generator().manual_seed(1000 + d + 7919 * seed)
    u = torch.rand((args.n, d), generator=g, dtype=torch.float64)
    x = torch.rand((args.n, 4), generator=g, dtype=torch.float64)
    u_te = torch.rand((args.test_points, d), generator=g, dtype=torch.float64)
    x_te = torch.rand((args.test_points, 4), generator=g, dtype=torch.float64)
    structure = select_structure(u)
    base_args = None
    for arm in args.arms.split(","):
      ctl = controls
      if arm == "pf1":
        ctl = dataclasses.replace(controls, pit_folds=1)
      elif arm == "pf10":
        ctl = dataclasses.replace(controls, pit_folds=10)
      elif arm == "pf20":
        ctl = dataclasses.replace(controls, pit_folds=20)
      elif arm == "ranks":
        V._TrainingPair.hfunc1 = lambda self, u_, *, x=None: ranked(
          orig1(self, u_, x=x)
        )
        V._TrainingPair.hfunc2 = lambda self, u_, *, x=None: ranked(
          orig2(self, u_, x=x)
        )
      elif arm == "traintrue":
        V._TrainingPair.hfunc1 = lambda self, u_, *, x=None: u_[:, 1].clone()
        V._TrainingPair.hfunc2 = lambda self, u_, *, x=None: u_[:, 0].clone()
      from npcc.core import _crossfit as CF  # noqa: PLC0415

      if arm == "foldseed":
        CF.PIT_FOLD_SEED = 1
      FIT_RECORD.clear()
      torch.manual_seed(424242 + seed)
      np.random.seed(424242 + seed)
      t0 = time.time()
      try:
        vine = RosenblattVinecop(None, structure, device=device)
        vine.fit(u.to(device), ctl, x=x.to(device))
      finally:
        V._TrainingPair.hfunc1, V._TrainingPair.hfunc2 = orig1, orig2
        CF.PIT_FOLD_SEED = 0
      fit_args = {
        (t, e): FIT_RECORD[id(p)][0]
        for t, row in enumerate(vine.pair_copulas)
        for e, p in enumerate(row)
      }
      if arm == "base":
        base_args = fit_args
      if arm == "foldseed" and base_args is not None:
        true_rows = identity_rows(structure, u)
        dis = []
        for i, r in enumerate(true_rows):
          k = (r["tree"], r["edge"])
          a0, a1, tr = base_args[k], fit_args[k], r["args"]
          rm = lambda a, b: float(((a - b) ** 2).mean().sqrt())
          dis.append(
            dict(
              tree=k[0],
              base_vs_true=rm(a0, tr),
              foldseed_vs_true=rm(a1, tr),
              base_vs_foldseed=rm(a0, a1),
            )
          )
        dd = pd.DataFrame(dis).groupby("tree").mean()
        dd.to_csv(out / f"folddraws_s{seed}_d{d}.csv")
        print(
          f"[fold draws seed={seed}] training-argument RMSE by tree", flush=True
        )
        print(dd.to_string(), flush=True)
      print(f"[{arm} seed={seed}] fit {time.time() - t0:.0f}s", flush=True)
      evals = {
        "base": [("cascade", None), ("truetest", truth_null_pair_at)],
        "traintrue": [("cascade", None), ("truetest", truth_null_pair_at)],
        "foldavg": [("cascade", foldavg_pair_at)],
        "singlefold": [(f"fold{k}", singlefold_factory(k)) for k in range(5)],
      }.get(arm, [("cascade", None)])
      for ev, pa in evals:
        tag = f"{arm}_{ev}_s{seed}_d{d}"
        df = analyze(
          tag,
          vine,
          structure,
          u,
          x,
          u_te,
          x_te,
          device,
          out=out,
          pair_at=pa,
          null_truth=True,
        )
        kl = -df.test_logc.sum()
        row = dict(
          seed=seed,
          arm=arm,
          test_args=ev,
          kl=kl,
          oof_kl=-df.oof_train_logc.sum(),
        )
        row.update(
          {f"t{t}": -v for t, v in df.groupby("tree").test_logc.mean().items()}
        )
        summary.append(row)
        print(f"[{tag}] VINE copula KL {kl:.4f}", flush=True)
      if arm in ("singlefold", "pf10"):
        error_corr(
          vine, structure, u_te, x_te, device, out, f"{arm}_s{seed}_d{d}"
        )
      FOLD_CACHE.clear()
      if arm == "base" and not args.no_chain:
        chain = RosenblattChaincop(list(range(1, d + 1)), device=device)
        torch.manual_seed(424242 + seed)
        np.random.seed(424242 + seed)
        chain.fit(u.to(device), controls, x=x.to(device))
        lc = chain.logpdf(u_te.to(device), x=x_te.to(device)).double().cpu()
        summary.append(
          dict(seed=seed, arm="chain", test_args="-", kl=-float(lc.mean()))
        )
        print(f"[chain seed={seed}] KL {-float(lc.mean()):.4f}", flush=True)
        del chain
      del vine
      torch.cuda.empty_cache()
      pd.DataFrame(summary).to_csv(
        out / f"arms_summary_{'_'.join(map(str, args.seeds))}.csv", index=False
      )
  with pd.option_context(
    "display.width", 250, "display.max_columns", 40, "display.precision", 4
  ):
    print(pd.DataFrame(summary).to_string(), flush=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["cell", "null", "pair", "arms"])
  p.add_argument(
    "--arms", default="base,traintrue,ranks,pf10,foldseed,pf1,foldavg"
  )
  p.add_argument("--seeds", type=int, nargs="*", default=[0])
  p.add_argument("--no-chain", action="store_true")
  p.add_argument("--ks", type=int, nargs="*", default=[0, 5, 10, 18])
  p.add_argument("--reps", type=int, default=3)
  p.add_argument("--d", type=int, default=20)
  p.add_argument("--n", type=int, default=1000)
  p.add_argument("--ds", type=int, nargs="*", default=[5, 10, 20])
  p.add_argument("--parts", default="AB")
  p.add_argument("--rep", type=int, default=0)
  p.add_argument("--config", default=CONFIG)
  p.add_argument("--folds", type=int, nargs="*", default=[5])
  p.add_argument("--test-points", type=int, default=4096)
  p.add_argument("--out", required=True)
  p.add_argument("--device", default="cuda")
  a = p.parse_args()
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  device = torch.device(a.device)
  if device.type == "cuda":
    print(torch.cuda.get_device_name(), flush=True)
  {"cell": mode_cell, "null": mode_null, "pair": mode_pair, "arms": mode_arms}[
    a.mode
  ](a, out, device)
  print("done", flush=True)


if __name__ == "__main__":
  main()
