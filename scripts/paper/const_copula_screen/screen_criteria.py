"""The constant-copula screen again, every selection criterion named.

``const_copulas.py`` is the screen as it ran on 2026-12-25: its ``bic1`` and
``bic5`` candidates were fitted with ``pv.FitControlsVinecop(num_threads=1)``,
whose ``selection_criterion`` defaults to ``"aic"`` in pyvinecopulib 1.0.0,
so they were AIC fits. This script draws the same truths from the same
seeds and fits the same candidates, but names the criterion of each
explicitly: ``aic1`` and ``aic5`` are the screen's ``bic1`` and ``bic5``, and
``bic1`` and ``bic5`` are true BIC fits. Every other step is the screen's,
its floor of the density at ``1e-300`` included.

Usage::

    CUDA_VISIBLE_DEVICES="" python screen_criteria.py OUT.csv [WORKERS]

writes one row per fit (truth, ``n`` and each candidate's divergence at the
true PITs, ``indep`` the independence copula's) to ``OUT.csv``, and prints
nothing of the results. A truth is ``(kind, d, rep)``: the i.i.d. truths
are fitted at ``n = 500`` and ``n = 2000`` on nested samples of one draw.
``rule.py`` reads the file.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch
from scipy import stats

from npcc.core.vinecop import select_structure, weighted_random_structure
from npcc.experiments.dgps import draw_dgp, draw_series_dgp

torch.set_num_threads(1)

EPS = 1e-10
#: The screen's candidates' controls, each criterion explicit.
CONTROLS = {
  "tll": {"family_set": [pv.BicopFamily.tll]},
  "aic": {"selection_criterion": "aic"},
  "bic": {"selection_criterion": "bic"},
}


def clip(u: np.ndarray) -> np.ndarray:
  """The screen's clip of the test points."""
  return np.clip(u, EPS, 1 - EPS)


def gauss_logc(u: np.ndarray, corr: np.ndarray) -> np.ndarray:
  """The Gaussian copula's log density, as the screen computes it."""
  x = stats.norm.ppf(clip(u))
  lower = np.linalg.cholesky(corr)
  z = np.linalg.solve(lower, x.T).T
  return -np.log(np.diag(lower)).sum() - 0.5 * (
    (z**2).sum(1) - (x**2).sum(1)
  )


def constants(u: np.ndarray, ut: np.ndarray) -> dict[str, np.ndarray]:
  """Every candidate's log density at the test points ``ut``."""
  out = {"gauss": gauss_logc(ut, np.corrcoef(stats.norm.ppf(clip(u)).T))}
  s0 = select_structure(torch.from_numpy(u))
  structs = [s0]
  seen = {str(s0.matrix.tolist())}
  for seed in range(1, 81):
    if len(structs) == 5:
      break
    s = weighted_random_structure(torch.from_numpy(u), seed)
    if str(s.matrix.tolist()) not in seen:
      seen.add(str(s.matrix.tolist()))
      structs.append(s)
  for name, kwargs in CONTROLS.items():
    controls = pv.FitControlsVinecop(num_threads=1, **kwargs)
    logs = [
      np.log(
        np.maximum(
          pv.Vinecop.from_data(u, structure=s, controls=controls).pdf(
            clip(ut)
          ),
          1e-300,
        )
      )
      for s in structs
    ]
    out[name + "1"] = logs[0]
    a = np.array(logs)
    out[name + "5"] = np.logaddexp.reduce(a, axis=0) - np.log(len(a))
    out[name + "_structures"] = np.array(len(a))
  return out


def _row(
  kind: str, d: int, n: int, rep: int, lt: np.ndarray, r: dict
) -> dict[str, object]:
  row: dict[str, object] = {
    "kind": kind,
    "d": d,
    "n": n,
    "rep": rep,
    "indep": float(lt.mean()),
    "structures": int(r.pop("tll_structures")),
  }
  r.pop("aic_structures")
  r.pop("bic_structures")
  row.update({k: float((lt - v).mean()) for k, v in r.items()})
  return row


def iid(args: tuple[str, int, int, int]) -> dict[str, object]:
  """One i.i.d. fit, the screen's seeds."""
  kind, d, n, rep = args
  g = torch.Generator().manual_seed(77_000_000 + 1000 * rep + d)
  dgp = draw_dgp(kind, d, seed=990_000_000 + 1000 * rep + 10 * d + len(kind))
  x = dgp.sample_x(2000, g)[:n]
  u = dgp.copula_sample(x, g).numpy()
  xt = dgp.sample_x(4096, g)
  ut = dgp.copula_sample(xt, g)
  lt = dgp.copula_logpdf(ut, xt).numpy()
  return _row(kind, d, n, rep, lt, constants(u, ut.numpy()))


def series(args: tuple[int, int]) -> dict[str, object]:
  """One series fit, the screen's seeds."""
  d, rep = args
  g = torch.Generator().manual_seed(88_000_000 + 1000 * rep + d)
  s = draw_series_dgp(d, seed=880_000_000 + 1000 * rep + d)
  y, x = s.simulate(1825, g)
  law = s.one_step_law(y, x)
  u = law.margin_cdf(y)
  u = u if isinstance(u, np.ndarray) else u.numpy()
  lt = np.asarray(law.copula_logpdf(torch.from_numpy(u)))[1460:]
  return _row("series", d, 1460, rep, lt, constants(u[64:1460], u[1460:]))


def run(job: tuple) -> dict[str, object]:
  """One job; an error is a row of its own, never a lost truth."""
  f, a = job
  try:
    return f(a)
  except Exception as e:  # noqa: BLE001 - recorded in the output, as the screen did
    return {"error": repr(e)[:300], "args": str(a)}


def jobs() -> list[tuple]:
  """The screen's 48 fits: its runs ``a`` and ``b`` together."""
  a = [
    (iid, (k, 5, n, r))
    for k in ("mixture", "vine", "nsvine")
    for n in (500, 2000)
    for r in range(4)
  ] + [(series, (3, r)) for r in range(8)]
  b = [
    (iid, (k, 10, n, r))
    for k in ("mixture", "vine", "nsvine")
    for n in (500, 2000)
    for r in range(2)
  ] + [(series, (5, r)) for r in range(4)]
  return a + b


if __name__ == "__main__":
  t = time.time()
  out = sys.argv[1]
  workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
  with ProcessPoolExecutor(workers) as ex:
    rows = list(ex.map(run, jobs()))
  pd.DataFrame(rows).to_csv(out, index=False)
  errors = sum("error" in r for r in rows)
  print(f"{len(rows)} fits, {errors} errors, {time.time() - t:.0f} s -> {out}")
