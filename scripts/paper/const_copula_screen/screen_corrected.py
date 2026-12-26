"""The constant-copula screen on the corrected evaluation, with and without BB.

``screen_criteria.py`` draws the screen's 30 truths (48 fits) and fits its
candidates with pyvinecopulib's own vine recursion. This script draws the
same truths from the same seeds and fits and evaluates every vine with the
studies' recursion, :class:`npcc.experiments.constant.TreeVine`: each pair
selected by ``Bicop`` on its edge, every argument of every tree clamped
into ``[1e-6, 1 - 1e-6]``, log densities added, with no floor. The
Gaussian copula is :class:`~npcc.experiments.constant.GaussianCopula`.
The candidates, by column:

- ``gauss``; ``tll1`` and ``tll5``, the TLL vine on the first structure
  and averaged over the five;
- ``aic1``, ``aic5``, ``bic1``, ``bic5``: the parametric vines among
  :data:`~npcc.experiments.constant.FAMILIES`, without the BB families;
- ``bb_aic1``, ``bb_aic5``, ``bb_bic1``, ``bb_bic5``: the same among
  pyvinecopulib's default families, BB1, BB6, BB7 and BB8 included.

**"With the BB families".** Those vines are pyvinecopulib's fits as they
are: ``Bicop.select`` skips the points where a candidate's density is NaN.
At the test points, a BB pair's library value is replaced by its exact one
(``exact_bb.py``, 300-digit arithmetic) wherever the library's is broken:
a density not finite or at the floor of ``float64``, an h-function not
finite or at 0 or 1. A finite library value away from those is kept: such
a value can still be wrong (BB7 at (0.9999, 0.9999) in ``reproducer.py``),
so the comparison is quick rather than exact, and the columns count what
was replaced.

Usage::

    CUDA_VISIBLE_DEVICES="" python screen_corrected.py OUT [WORKERS]

writes ``OUT/fits.csv`` (one row per fit: the truth, ``n``, each
candidate's divergence at the true PITs, ``indep`` the independence
copula's, and the counts below) and ``OUT/pairs.parquet`` (every fitted
pair copula of every parametric vine: fit, candidate, member, tree, edge,
family, rotation, parameters), and prints nothing of the results.
``rule_corrected.py`` reads them. The counts, per parametric candidate
``<c>`` and summed over its members: ``<c>_train_nonfinite`` and
``<c>_train_floor``, the training rows at which some fitted pair's log
density is not finite or at the floor; ``<c>_test_nonfinite`` and
``<c>_test_floor``, the same at the test points with the library's
values; for the BB candidates, ``<c>_bb_pairs``, ``<c>_fixed_density``
and ``<c>_fixed_h``, the BB pairs and the values replaced, and
``<c>_wrong_pairs``, the BB pairs at least one of whose replaced values
differs from the library's by more than ``1e-3`` (log density, or
h-function in normal scores).
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch
from scipy import special

from exact_bb import BB, hfunc, log_density
from npcc.core.vinecop import select_structure, weighted_random_structure
from npcc.experiments.constant import (
  EPS,
  FAMILIES,
  LOG_FLOOR,
  GaussianCopula,
  TreeVine,
  log_mean_exp,
)
from npcc.experiments.dgps import draw_dgp, draw_series_dgp

torch.set_num_threads(1)

#: pyvinecopulib 1.0.0's default families, the BB families among them.
LIBRARY = tuple(pv.FitControlsBicop().family_set)
#: The parametric candidates' families, by prefix.
FAMILY_SETS = {"": tuple(FAMILIES), "bb_": LIBRARY}
#: A replaced value is wrong when it is this far from the library's.
WRONG = 1e-3


class Exact:
  """A BB pair copula whose broken library values are replaced by exact."""

  def __init__(self, bicop: pv.Bicop) -> None:
    self.bicop = bicop
    self.family = bicop.family.name
    self.rotation = int(bicop.rotation)
    self.params = np.asarray(bicop.parameters).ravel().tolist()
    self.fixed_density = 0
    self.fixed_h = 0
    self.wrong = False

  def pdf(self, x: np.ndarray) -> np.ndarray:
    """The density, exact where the library's is broken."""
    values = np.asarray(self.bicop.pdf(x), dtype=np.float64).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
      logs = np.log(values)
    broken = ~np.isfinite(logs) | (logs <= LOG_FLOOR + 1.0)
    for i in np.flatnonzero(broken):
      exact = log_density(self.family, self.rotation, self.params, *x[i])
      if not abs(exact - logs[i]) <= WRONG:
        self.wrong = True
      values[i] = np.exp(exact)
    self.fixed_density += int(broken.sum())
    return values

  def _h(self, x: np.ndarray, which: int) -> np.ndarray:
    library = self.bicop.hfunc1(x) if which == 1 else self.bicop.hfunc2(x)
    values = np.asarray(library, dtype=np.float64).copy()
    broken = ~np.isfinite(values) | (values <= 0.0) | (values >= 1.0)
    for i in np.flatnonzero(broken):
      exact = hfunc(self.family, self.rotation, self.params, *x[i], which)
      scores = special.ndtri(np.clip([values[i], exact], EPS, 1 - EPS))
      if not abs(scores[0] - scores[1]) <= WRONG:
        self.wrong = True
      values[i] = exact
    self.fixed_h += int(broken.sum())
    return values

  def hfunc1(self, x: np.ndarray) -> np.ndarray:
    """``hfunc1``, exact where the library's is broken."""
    return self._h(x, 1)

  def hfunc2(self, x: np.ndarray) -> np.ndarray:
    """``hfunc2``, exact where the library's is broken."""
    return self._h(x, 2)


def structures(u: np.ndarray) -> list[pv.RVineStructure]:
  """The screen's five structures: Dissmann's, then weighted random."""
  s0 = select_structure(torch.from_numpy(u))
  found = [s0]
  seen = {str(s0.matrix.tolist())}
  for seed in range(1, 81):
    if len(found) == 5:
      break
    s = weighted_random_structure(torch.from_numpy(u), seed)
    if str(s.matrix.tolist()) not in seen:
      seen.add(str(s.matrix.tolist()))
      found.append(s)
  return found


def _logs(
  vine: TreeVine, ut: np.ndarray, out: dict[str, int], name: str
) -> np.ndarray:
  """One vine's log densities at the test points, its counts added."""
  pair_logs = vine.pair_logpdf(ut)
  nonfinite, floor = vine.broken(ut)
  out[f"{name}_test_nonfinite"] += int(nonfinite.sum())
  out[f"{name}_test_floor"] += int(floor.sum())
  out[f"{name}_train_nonfinite"] += vine.train_nonfinite
  out[f"{name}_train_floor"] += vine.train_floor
  if not name.startswith("bb_"):
    return pair_logs.sum(axis=1)
  exact: list[Exact] = []

  def wrap(bicop: pv.Bicop) -> pv.Bicop:
    if bicop.family.name not in BB:
      return bicop
    exact.append(Exact(bicop))
    # The wrapper stands in for the pair copula, duck-typed.
    return cast("pv.Bicop", exact[-1])

  wrapped = tuple(tuple(wrap(b) for b in tree) for tree in vine.pair_copulas)
  logs = TreeVine(vine.structure, wrapped, eps=vine.eps).logpdf(ut)
  out[f"{name}_bb_pairs"] += len(exact)
  out[f"{name}_fixed_density"] += sum(b.fixed_density for b in exact)
  out[f"{name}_fixed_h"] += sum(b.fixed_h for b in exact)
  out[f"{name}_wrong_pairs"] += sum(b.wrong for b in exact)
  return logs


def constants(
  u: np.ndarray, ut: np.ndarray, fit: dict[str, object]
) -> tuple[dict[str, object], list[pd.DataFrame]]:
  """Every candidate's log density at ``ut``, its counts, and its pairs."""
  found = structures(u)
  out: dict[str, object] = {"structures": len(found)}
  logs = {"gauss": GaussianCopula.from_data(u).logpdf(ut)}
  pairs = []
  tll = pv.FitControlsBicop(family_set=[pv.BicopFamily.tll])
  tll_logs = [
    TreeVine.from_data(u, tll, structure=s).logpdf(ut) for s in found
  ]
  logs["tll1"] = tll_logs[0]
  logs["tll5"] = log_mean_exp(np.array(tll_logs))
  for prefix, families in FAMILY_SETS.items():
    for criterion in ("aic", "bic"):
      name = f"{prefix}{criterion}"
      counts = ["train_nonfinite", "train_floor", "test_nonfinite"]
      counts += ["test_floor"]
      if prefix:
        counts += ["bb_pairs", "fixed_density", "fixed_h", "wrong_pairs"]
      tally = {f"{name}_{c}": 0 for c in counts}
      controls = pv.FitControlsBicop(
        family_set=list(families), selection_criterion=criterion
      )
      member_logs = []
      for j, s in enumerate(found):
        vine = TreeVine.from_data(u, controls, structure=s)
        member_logs.append(_logs(vine, ut, tally, name))
        pairs.append(vine.pairs().assign(candidate=name, member=j, **fit))
      logs[f"{name}1"] = member_logs[0]
      logs[f"{name}5"] = log_mean_exp(np.array(member_logs))
      out.update(tally)
  out["logs"] = logs
  return out, pairs


def _result(
  fit: dict[str, object], lt: np.ndarray, u: np.ndarray, ut: np.ndarray
) -> tuple[dict[str, object], pd.DataFrame]:
  r, pairs = constants(u, ut, fit)
  logs = cast("dict[str, np.ndarray]", r.pop("logs"))
  row = {**fit, "indep": float(lt.mean()), **r}
  row.update({k: float((lt - v).mean()) for k, v in logs.items()})
  return row, pd.concat(pairs, ignore_index=True)


def iid(args: tuple[str, int, int, int]) -> tuple[dict, pd.DataFrame]:
  """One i.i.d. fit, the screen's seeds."""
  kind, d, n, rep = args
  g = torch.Generator().manual_seed(77_000_000 + 1000 * rep + d)
  dgp = draw_dgp(kind, d, seed=990_000_000 + 1000 * rep + 10 * d + len(kind))
  x = dgp.sample_x(2000, g)[:n]
  u = dgp.copula_sample(x, g).numpy()
  xt = dgp.sample_x(4096, g)
  ut = dgp.copula_sample(xt, g)
  lt = dgp.copula_logpdf(ut, xt).numpy()
  fit = {"kind": kind, "d": d, "n": n, "rep": rep}
  return _result(fit, lt, u, ut.numpy())


def series(args: tuple[int, int]) -> tuple[dict, pd.DataFrame]:
  """One series fit, the screen's seeds."""
  d, rep = args
  g = torch.Generator().manual_seed(88_000_000 + 1000 * rep + d)
  s = draw_series_dgp(d, seed=880_000_000 + 1000 * rep + d)
  y, x = s.simulate(1825, g)
  law = s.one_step_law(y, x)
  u = law.margin_cdf(y)
  u = u if isinstance(u, np.ndarray) else u.numpy()
  lt = np.asarray(law.copula_logpdf(torch.from_numpy(u)))[1460:]
  fit = {"kind": "series", "d": d, "n": 1460, "rep": rep}
  return _result(fit, lt, u[64:1460], u[1460:])


def run(job: tuple) -> tuple[dict, pd.DataFrame]:
  """One job; an error is a row of its own, never a lost truth."""
  f, a = job
  try:
    return f(a)
  except Exception as e:  # noqa: BLE001 - recorded in the output
    return {"error": repr(e)[:300], "args": str(a)}, pd.DataFrame()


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
  out = Path(sys.argv[1])
  workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
  only = [int(i) for i in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
  todo = jobs() if only is None else [jobs()[i] for i in only]
  out.mkdir(parents=True, exist_ok=False)
  with ProcessPoolExecutor(workers) as ex:
    done = list(ex.map(run, todo))
  pd.DataFrame([r for r, _ in done]).to_csv(out / "fits.csv", index=False)
  pd.concat([p for _, p in done], ignore_index=True).to_parquet(
    out / "pairs.parquet", index=False
  )
  errors = sum("error" in r for r, _ in done)
  print(f"{len(done)} fits, {errors} errors, {time.time() - t:.0f} s -> {out}")
