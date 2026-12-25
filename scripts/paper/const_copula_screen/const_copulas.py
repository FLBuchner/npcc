"""Which constant copula is the strongest reference? Fresh truths, true PITs, no estimator of ours."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
torch.set_num_threads(1)
import pyvinecopulib as pv
from scipy import stats
from npcc.experiments.dgps import draw_dgp, draw_series_dgp
from npcc.core.vinecop import select_structure, weighted_random_structure

EPS = 1e-10
clip = lambda u: np.clip(u, EPS, 1 - EPS)

def gauss_logc(u, R):
    x = stats.norm.ppf(clip(u)); L = np.linalg.cholesky(R)
    z = np.linalg.solve(L, x.T).T
    return -np.log(np.diag(L)).sum() - 0.5 * ((z**2).sum(1) - (x**2).sum(1))

def constants(u, ut):
    out = {}
    out["gauss"] = gauss_logc(ut, np.corrcoef(stats.norm.ppf(clip(u)).T))
    tll = pv.FitControlsVinecop(family_set=[pv.BicopFamily.tll], num_threads=1)
    allf = pv.FitControlsVinecop(num_threads=1)
    s0 = select_structure(torch.from_numpy(u)); structs = [s0]
    seen = {str(s0.matrix.tolist())}
    for seed in range(1, 81):
        if len(structs) == 5: break
        s = weighted_random_structure(torch.from_numpy(u), seed)
        if str(s.matrix.tolist()) not in seen: seen.add(str(s.matrix.tolist())); structs.append(s)
    for name, c in (("tll", tll), ("bic", allf)):
        logs = [np.log(np.maximum(pv.Vinecop.from_data(u, structure=s, controls=c).pdf(clip(ut)), 1e-300)) for s in structs]
        out[name + "1"] = logs[0]
        a = np.array(logs); out[name + "5"] = np.logaddexp.reduce(a, axis=0) - np.log(len(a))
    return out

def iid(args):
    kind, d, n, rep = args; g = torch.Generator().manual_seed(77_000_000 + 1000 * rep + d)
    dgp = draw_dgp(kind, d, seed=990_000_000 + 1000 * rep + 10 * d + len(kind))
    x = dgp.sample_x(2000, g)[:n]; u = dgp.copula_sample(x, g).numpy()
    xt = dgp.sample_x(4096, g); ut = dgp.copula_sample(xt, g)
    lt = dgp.copula_logpdf(ut, xt).numpy()
    r = constants(u, ut.numpy())
    return (kind, d, n, rep, lt.mean(), {k: float((lt - v).mean()) for k, v in r.items()})

def series(args):
    d, rep = args; g = torch.Generator().manual_seed(88_000_000 + 1000 * rep + d)
    s = draw_series_dgp(d, seed=880_000_000 + 1000 * rep + d)
    y, x = s.simulate(1825, g); law = s.one_step_law(y, x)
    u = law.margin_cdf(y); u = (u if isinstance(u, np.ndarray) else u.numpy())
    lt = law.copula_logpdf(torch.from_numpy(u)); lt = np.asarray(lt)[1460:]
    r = constants(u[64:1460], u[1460:])
    return ("series", d, 1460, rep, lt.mean(), {k: float((lt - v).mean()) for k, v in r.items()})

def run(job):
    f, a = job
    try: return f(a)
    except Exception as e: return ("ERR", str(a), repr(e)[:300])

if __name__ == "__main__":
    t = time.time(); which = sys.argv[1]
    if which == "a": jobs = [(iid, (k, 5, n, r)) for k in ("mixture", "vine", "nsvine") for n in (500, 2000) for r in range(4)] + [(series, (3, r)) for r in range(8)]
    else: jobs = [(iid, (k, 10, n, r)) for k in ("mixture", "vine", "nsvine") for n in (500, 2000) for r in range(2)] + [(series, (5, r)) for r in range(4)]
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(run, jobs))
    import collections; g = collections.defaultdict(list)
    for r in res:
        if r[0] == "ERR": print(r); continue
        g[r[:3]].append((r[4], r[5]))
    print("truth, d, n | worth of the dependence (= independence's divergence) | divergence of each constant copula")
    for k, v in g.items():
        print(k, "indep %.3f |" % np.mean([a for a, _ in v]), "  ".join("%s %.3f" % (m, np.mean([b[m] for _, b in v])) for m in v[0][1]))
    print("seconds %.0f" % (time.time() - t))
