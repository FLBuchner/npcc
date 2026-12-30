"""WS-VD CPU checks: feature order, exact-pairs cascade, truth normalization."""

from __future__ import annotations

import sys
import time

import numpy as np
import pyvinecopulib as pv
import torch
from scipy import stats
from scipy.stats import qmc

sys.path.insert(
  0, "/srv/beegfs/scratch/users/v/vattert/npcc-s1-src-142b632/tests"
)
from conftest import FeatureHungryBackend  # noqa: E402

from npcc.core import FitControlsRosenblattVinecop, RosenblattVinecop  # noqa: E402
from npcc.core.bicop import RosenblattBicop  # noqa: E402
from npcc.core.margin import MarginOptions  # noqa: E402
from npcc.core.registry import register_backend  # noqa: E402
from npcc.experiments.dgps import _rvine, draw_dgp  # noqa: E402
from npcc.experiments.study import runner as R  # noqa: E402
from npcc.experiments.study.config import load_study  # noqa: E402

CONFIG = "/srv/beegfs/scratch/users/v/vattert/npcc-s1-src-142b632/configs/study_s1.toml"
INSTANCES: list[FeatureHungryBackend] = []


def factory(**kwargs):
  m = {k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__}
  b = FeatureHungryBackend(**m)
  INSTANCES.append(b)
  return b


register_backend("feature-hungry", factory)


def check_feature_order():
  print("=== feature order (hermetic, FeatureHungry backend, pit_folds=1)")
  ok_all = True
  for seed in range(6):
    s = pv.RVineStructure.sample(6, seeds=[seed])
    g = torch.Generator().manual_seed(seed)
    u = 0.02 + 0.96 * torch.rand((80, 6), generator=g, dtype=torch.float64)
    x = torch.rand((80, 2), generator=g, dtype=torch.float64)
    INSTANCES.clear()
    vine = RosenblattVinecop(None, s, device="cpu")
    vine.fit(
      u,
      FitControlsRosenblattVinecop(
        backend="feature-hungry", device="cpu", pit_folds=1, transform="probit"
      ),
      x=x,
    )
    for b in INSTANCES:
      b.predicted_at.clear()
    vine.pair_average_logpdf(u, x=x)
    bad = []
    for t, row in enumerate(vine.pair_copulas):
      for e, pair in enumerate(row):
        cond = _rvine.conditioning_indices(s, t, e)
        expect = torch.cat([u[:, cond], x], dim=1)
        for name, mg in (("v|u", pair.v_given_ux_), ("u|v", pair.u_given_vx_)):
          fit_ctx = mg.fitted_on[-1][:, 1:]
          ev = [p[:, 1:] for p in mg.predicted_at if p.shape[0] == 80]
          rows = lambda t: sorted(tuple(r.tolist()) for r in t)
          ok = (
            rows(fit_ctx) == rows(expect)
            and len(ev) > 0
            and all(rows(p) == rows(expect) for p in ev)
          )
          if not ok:
            bad.append((t, e, name, cond))
    is_dc = "D/C?" if s.trunc_lvl else ""
    print(
      f"seed {seed} order {list(s.order)} pairs ok: {not bad} {bad[:4]} {is_dc}"
    )
    ok_all &= not bad
  print("FEATURE ORDER OK:", ok_all, flush=True)


class ExactPair(RosenblattBicop):
  """A Rosenblatt pair whose leaves are the DGP's own pair copula."""

  def __init__(self, truth, tree, edge):
    self.eps = 1e-6
    self._set_placement("cpu")
    self.truth, self.tree, self.edge = truth, tree, edge
    self.cop = truth._pairs[tree][edge]

  def _par(self, x):
    xn = x.numpy()
    p = self.truth.p
    uD, xx = xn[:, : xn.shape[1] - p], xn[:, xn.shape[1] - p :]
    assert uD.shape[1] == self.tree, (uD.shape, self.tree)
    return self.truth._parameter_fn(xx)(self.tree, self.edge, uD)

  def _pdf_raw(self, u, *, x=None):
    return torch.from_numpy(self.cop.pdf(u.numpy(), parameters=self._par(x)))

  def _hfunc1_raw(self, u, *, x=None):
    return torch.from_numpy(self.cop.hfunc1(u.numpy(), parameters=self._par(x)))

  def _hfunc2_raw(self, u, *, x=None):
    return torch.from_numpy(self.cop.hfunc2(u.numpy(), parameters=self._par(x)))

  def _hinv1_raw(self, u, *, x=None):
    return torch.from_numpy(self.cop.hinv1(u.numpy(), parameters=self._par(x)))

  def _hinv2_raw(self, u, *, x=None):
    return torch.from_numpy(self.cop.hinv2(u.numpy(), parameters=self._par(x)))


def truth_for(kind, d, rep=0):
  config = load_study(CONFIG)
  cells = R.resolve_cells(config, 317, reps=[rep])
  cell = next(
    c
    for c in cells
    if c.dgp.label == kind
    and c.d == d
    and c.n == 1000
    and c.backend == "tabpfn-quantiles"
  )
  seeds = R.cell_seeds(cell, config, 317)
  truth = R.draw_truth(cell, seeds["truth"], R.DGPS)
  test = R._test_design(
    truth,
    config,
    seeds["test"],
    R.StepTimer(torch.device("cpu"), cell.axes()),
    R.DGPS.test_points,
  )
  return truth, test


def check_exact_pairs():
  print("=== T3: true pair copulas through RosenblattVinecop's cascade")
  for kind in ("vine", "nsvine"):
    for d in (5, 10, 20):
      t0 = time.time()
      truth, test = truth_for(kind, d)
      pairs = [
        [ExactPair(truth, t, e) for e in range(d - t - 1)] for t in range(d - 1)
      ]
      vine = RosenblattVinecop(pairs, truth.structure, device="cpu")
      m = 4096
      u, x = test.u_true[:m], test.x[:m]
      lv = vine.pair_average_logpdf(u, x=x).double()
      lt = truth.copula_logpdf(u, x).double()
      diff = lv - lt
      print(
        f"{kind} d={d}: mean log c truth {float(lt.mean()):.4f}  vine-cascade {float(lv.mean()):.4f}  "
        f"KL {float(-diff.mean()):.2e}  max|diff| {float(diff.abs().max()):.2e}  ({time.time() - t0:.0f}s)",
        flush=True,
      )


def check_truth():
  print("=== TRUTH: normalization and density-vs-sampler")
  for kind in ("mixture", "vine", "nsvine"):
    for d in (5, 10, 20):
      truth, test = truth_for(kind, d)
      g = torch.Generator().manual_seed(7)
      # (a) density vs sampler: E_s[1/c] = int s/c du = 1 iff s = c (a.e.).
      # Fixed x rows; N self-samples per row.
      res_self, res_unif = [], []
      for r in range(4):
        x0 = torch.rand((1, truth.p), generator=g, dtype=torch.float64)
        N = 200_000
        xr = x0.expand(N, -1).contiguous()
        us = truth.copula_sample(xr, g)
        lc = truth.copula_logpdf(us, xr).numpy()
        w = np.exp(-lc)
        res_self.append(
          (w.mean(), w.std() / np.sqrt(N), (w.sum() ** 2 / (w**2).sum()) / N)
        )
        # (b) mass under uniform proposal (Sobol): E_unif[c] = int c.
        if d <= 10:
          sob = qmc.Sobol(d, scramble=True, seed=r).random(2**18)
          sob = np.clip(sob, 1e-12, 1 - 1e-12)
          xs = x0.expand(sob.shape[0], -1).contiguous()
          cu = np.exp(truth.copula_logpdf(torch.from_numpy(sob), xs).numpy())
          res_unif.append(
            (
              cu.mean(),
              cu.std() / np.sqrt(len(cu)),
              (cu.sum() ** 2 / (cu**2).sum()) / len(cu),
            )
          )
      fmt = lambda t: f"{t[0]:.4f}±{t[1]:.4f}(ess {t[2]:.3f})"
      print(
        f"{kind} d={d}: E_self[1/c] " + " ".join(fmt(t) for t in res_self),
        flush=True,
      )
      if res_unif:
        print(
          f"{kind} d={d}: E_unif[c]   " + " ".join(fmt(t) for t in res_unif),
          flush=True,
        )
      # (c) vine truths: Rosenblatt of self-samples must be iid uniform.
      if kind != "mixture":
        x = torch.rand((20000, truth.p), generator=g, dtype=torch.float64)
        us = truth.copula_sample(x, g)
        ros = truth.rosenblatt(us, x).numpy()
        ks = [stats.kstest(ros[:, j], "uniform").pvalue for j in range(d)]
        cr = np.corrcoef(stats.norm.ppf(ros).T)
        off = np.abs(cr[np.triu_indices(d, 1)]).max()
        print(
          f"{kind} d={d}: Rosenblatt of samples: min KS p {min(ks):.3f}, max |corr| {off:.3f} (n=20000, ~{3 / np.sqrt(20000):.3f} noise)",
          flush=True,
        )


if __name__ == "__main__":
  which = sys.argv[1:] or ["order", "exact", "truth"]
  if "order" in which:
    check_feature_order()
  if "exact" in which:
    check_exact_pairs()
  if "truth" in which:
    check_truth()
