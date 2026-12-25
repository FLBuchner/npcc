"""pit_folds=5 row-identity check of the out-of-fold vine fit cascade."""

from __future__ import annotations

import sys

import pyvinecopulib as pv
import torch
from scipy.stats import norm

sys.path.insert(
  0, "/srv/beegfs/scratch/users/v/vattert/npcc-s1-src-142b632/tests"
)
from conftest import FeatureHungryBackend  # noqa: E402

from npcc.core import FitControlsRosenblattVinecop, RosenblattVinecop  # noqa: E402
from npcc.core.bicop import RosenblattBicop  # noqa: E402
from npcc.core.margin import MarginOptions  # noqa: E402
from npcc.core.registry import register_backend  # noqa: E402
from npcc.experiments.dgps import _rvine  # noqa: E402

import diag  # noqa: E402  (patches RosenblattBicop.fit to record FIT_RECORD)


def factory(**kwargs):
  m = {k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__}
  return FeatureHungryBackend(**m)


register_backend("feature-hungry", factory)
N, P = 120, 2


def run(seed: int) -> bool:
  s = pv.RVineStructure.sample(6, seeds=[seed])
  g = torch.Generator().manual_seed(100 + seed)
  # Dependent data, so the h-functions differ by fold.
  z = torch.randn((N, 6), generator=g, dtype=torch.float64)
  z = z + 0.8 * z[:, :1]
  u = torch.from_numpy(norm.cdf(z.numpy()))
  ids = torch.randperm(N, generator=g).double() / N + 0.001  # row identity
  x = torch.column_stack([ids, torch.rand(N, generator=g, dtype=torch.float64)])
  diag.FIT_RECORD.clear()
  vine = RosenblattVinecop(None, s, device="cpu")
  vine.fit(
    u,
    FitControlsRosenblattVinecop(
      backend="feature-hungry", device="cpu", pit_folds=5, transform="probit"
    ),
    x=x,
  )

  # (c) the next tree is fitted on exactly the OOF h-values, row by row.
  def at(tree, edge, args, cond, need1, need2):
    pair = vine.pair_copulas[tree][edge]
    u_fit, _ = diag.FIT_RECORD[id(pair)]
    if not torch.equal(args, u_fit):
      print(
        f"  seed {seed} ({tree},{edge}): training args differ from the OOF cascade; max {float((args - u_fit).abs().max()):.3g}"
      )
      at.bad = True
    z0 = torch.zeros(N, dtype=torch.float64)
    return z0, z0, z0, pair.fitted_hfunc1().cpu(), pair.fitted_hfunc2().cpu()

  at.bad = False
  diag.cascade(s, at, u, x)
  ok = not at.bad
  # (a) every fold fit excludes the rows it predicts; (b) the OOF value of
  # row i equals a fresh fit on the rows outside row i's fold, read at row i.
  for t, row in enumerate(vine.pair_copulas):
    for e, pair in enumerate(row):
      u_fit, x_fit = diag.FIT_RECORD[id(pair)]
      id_col = 1 + t  # features: [g(first), u_D (t cols), x]
      for name, mg, resp, first in (
        ("v|u", pair.v_given_ux_, u_fit[:, 1], u_fit[:, 0]),
        ("u|v", pair.u_given_vx_, u_fit[:, 0], u_fit[:, 1]),
      ):
        fits = mg.fitted_on
        preds = [p for p in mg.predicted_at if p.shape[0] < N]
        assert len(fits) == 6 and len(preds) == 5, (
          len(fits),
          [p.shape for p in mg.predicted_at],
        )
        all_ids = set(fits[0][:, id_col].tolist())
        assert all_ids == set(ids.tolist())
        covered = set()
        for f, p in zip(fits[1:], preds):
          fi, pi = set(f[:, id_col].tolist()), set(p[:, id_col].tolist())
          if fi & pi or (fi | pi) != all_ids:
            ok = False
            print(f"  seed {seed} ({t},{e}) {name}: fold leak/miss")
          covered |= pi
        if covered != all_ids:
          ok = False
          print(f"  seed {seed} ({t},{e}) {name}: not every row held out once")
        # (b) expected OOF CDF per row from the fold that holds it out.
        oof = mg.fitted_cdf()
        zr = torch.from_numpy(norm.ppf(resp.numpy()))
        feats = (
          torch.column_stack([first, x_fit])
          if x_fit is not None
          else first[:, None]
        )
        exp = torch.empty(N, dtype=torch.float64)
        for f, p in zip(fits[1:], preds):
          held = torch.tensor(
            [v in set(p[:, id_col].tolist()) for v in feats[:, id_col].tolist()]
          )
          design = torch.column_stack(
            [torch.ones(int((~held).sum()), dtype=torch.float64), feats[~held]]
          )
          beta = torch.linalg.pinv(design) @ zr[~held]
          sd = (zr[~held] - design @ beta).std()
          mean = (
            torch.column_stack(
              [torch.ones(int(held.sum()), dtype=torch.float64), feats[held]]
            )
            @ beta
          )
          exp[held] = torch.from_numpy(
            norm.cdf(((zr[held] - mean) / sd).numpy())
          )
        err = float((oof - exp).abs().max())
        run.errs.append((err, float((oof - exp.roll(1)).abs().max())))
        if err > 2e-2:
          ok = False
          print(
            f"  seed {seed} ({t},{e}) {name}: OOF cdf vs refit max err {err:.3g}"
          )
  me = max(e for e, _ in run.errs)
  mp = min(p for _, p in run.errs)
  run.errs.clear()
  print(f"  max OOF err {me:.2e}; min err if rows shifted by one {mp:.2e}")
  print(
    f"seed {seed} order {list(s.order)}: {'OK' if ok else 'FAIL'}", flush=True
  )
  return ok


run.errs = []

if __name__ == "__main__":
  print("ALL OK:", all([run(sd) for sd in range(6)]))
