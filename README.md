# Neural Pair-Copula Constructions (NPCCs)

npcc estimates the joint conditional distribution of a response vector,

$$F_{\mathbf Y \mid \mathbf Z}(\mathbf y \mid \mathbf z)
= \Pr(\mathbf Y \le \mathbf y \mid \mathbf Z = \mathbf z),$$

where $\mathbf Z$ is whatever is known at prediction time. By Sklar's theorem
in its conditional form it splits into $d$ conditional margins and a
conditional copula, estimated in two steps: the margins first, then the
copula on the margins' probability integral transforms (the
*pseudo-observations*). The copula has two competing decompositions, the
**chain rule** along a variable order and a **vine** along a structure, and
both reduce it, like the margins, to univariate conditional distributions.
Every one of those comes from a pretrained **in-context learner**, so
fitting is conditioning on the sample, and nothing is trained or tuned per
regression.

The package builds on [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib)
1.0's extension points, and every numerical method takes and returns
`torch.Tensor`.

## Three settings, two decompositions

| Setting | $\mathbf Z$ | `x=` | Backends |
| --- | --- | --- | --- |
| Unconditional | constant | `None` | i.i.d. learners (margins: `noise_feature_seed`, below) |
| i.i.d. regression | the covariates $\mathbf X$ | `X`, shape `(n, p)` | i.i.d. learners |
| One-step forecasting | the past window, with $\mathbf X_{t+1}$ when known | see [Time series](#time-series) | forecasters |

Whatever the setting, the estimator is a `RosenblattDist(copula, margins)`:
one `ConditionalMargin` per variable, from `create_backend`, and a copula
that is one of

| Copula | Class |
| --- | --- |
| Chain rule along one order | `RosenblattChaincop(order)` |
| Vine on one structure, averaged over its orders | `RosenblattVinecop(None, structure)` |
| Mixture over orders | `RosenblattMixture(d=d, decomposition="chain", k=5)` |
| Mixture over structures | `RosenblattMixture(d=d, decomposition="vine", k=5)` |

A mixture is the equal-weight average of `k` members (`MixtureMember`, a
chain or a vine), given or drawn at its first fit: `min(k, d!)` distinct
orders (`draw_orders`), or the structure Dissmann's algorithm selects
(`select_structure`) and up to `k - 1` distinct weighted random
spanning-tree structures (`weighted_random_structure`), so fewer than `k`
where `d` admits fewer vines (three at `d = 3`). A vine's pair
copulas are `RosenblattBicop`s, each estimated from its two Rosenblatt
directions $V \mid U, \mathbf Z$ and $U \mid V, \mathbf Z$, and
non-simplified by default: an edge's pair conditions on its conditioning set
and $\mathbf Z$.

**Density and draws.** For every class, `logpdf`, `pdf` and `sample` describe
one distribution. A pair's density is the average of its two directions, and
each of its draws follows one of them, chosen at random. A vine can be drawn
in $2^{d-1}$ orders, and along each one the product of one direction per pair
is a density: its `logpdf` and `pdf` are the average of those densities, from
one evaluation of each pair, and each draw of its `sample` follows one of the
orders, chosen at random. The draws take one pass over the pairs per order
drawn, so up to $2^{d-1}$ of them. Two more methods read the same fit:

- `pair_average_logpdf` multiplies the pairs' averaged densities. For
  $d \geq 3$ that product is in general not a density.
- `sample_along_order` draws along the structure's own order alone, in one
  pass. `rosenblatt`, `inverse_rosenblatt` and `sample_conditional` follow
  that one order too, so they are not the transforms of `pdf`.

The average over the orders needs an untruncated vine and pairs without the
optional Sinkhorn projection (`sinkhorn_iters`); it is refused otherwise.

## Backends

| `backend=` | Model | Setting | Extra | Native levels | Maximum context |
| --- | --- | --- | --- | --- | --- |
| `"tabpfn-quantiles"` | TabPFN (v3 by default) | i.i.d. | none | 21 by default | the training cases |
| `"tabicl"` | TabICL | i.i.d. | `tabicl` | 21 by default | the training cases |
| `"nori"` | Synthefy Nori | i.i.d. | `nori` | 21 by default | the training cases |
| `"timesfm"` | TimesFM 3 | time series | `timesfm` | 9 (0.1 to 0.9) | 15360 steps |
| `"tsicl"` | TS-ICL v2 | time series | `tsicl` | 99 (0.01 to 0.99) | 8192 steps |
| `"timestral"` | Timestral | time series | `timestral` | 21 (0.01 to 0.99) | 32768 steps |

An i.i.d. learner's context is the training cases; a forecaster's is the
case's own past window. Every backend returns conditional quantiles, and one
read-out turns them into a distribution function, a density and a quantile
function that agree with one another, with the same settings for every
backend; `QuantileTableConfig(native_levels=...)` reads a forecaster from a
subset of its levels, so that forecasters can be compared on one grid. [docs/backends.md](docs/backends.md) has the details, each with the
code path it can be checked against. `available_backends()` lists the
registered names and `register_backend(name, factory)` adds one.

## Out-of-sample pseudo-observations

An in-context learner that holds a training row in its context places that
row's response better than a new one: in-sample transforms crowd toward
0.5, and a copula fitted on them would be fitted on data less dispersed than
any it is evaluated on.
Every pseudo-observation is therefore computed without its own row's
response: the margins' transforms the copula is fitted on, and the
h-functions a vine's second and later trees are fitted on.

- **i.i.d. learners** cross-fit them over `pit_folds` folds, 5 by default:
  each fold is read off the backend fitted on the others, so each of those
  fits sees about `(pit_folds - 1) / pit_folds` of the rows. `pit_folds=1`
  reads them in sample. It is set on each margin,
  `create_backend(..., pit_folds=k)`, and on the copula's controls,
  `FitControlsRosenblattVinecop(pit_folds=k)`.
- **Forecasters** read them prequentially: step $s$'s transform is the
  forecast of step $s$ from the steps before it. There is no in-sample
  switch, and a forecaster refuses any other `pit_folds`.

The same readings give `fitted_logpdf()`, the out-of-sample log density of
every training row, on a margin, a copula of either decomposition, a
mixture and a `RosenblattDist`: a held-out score with no second fit.

A chain-rule factor's response and features are all margins' transforms, so
the chain computes none of its own.

## Example: unconditional and i.i.d.

```python
import pyvinecopulib as pv
import torch

from npcc import (
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
)

gen = torch.Generator().manual_seed(0)
x = torch.rand(500, 2, generator=gen, dtype=torch.float64)
y = torch.randn(500, 3, generator=gen, dtype=torch.float64)
y[:, 1] += 2.0 * x[:, 0] * y[:, 0]  # dependence that moves with x
y[:, 2] += x[:, 1]  # a margin that moves with x

controls = FitControlsRosenblattVinecop(backend="tabpfn-quantiles")


def margins() -> list:
  return [
    create_backend(
      "tabpfn-quantiles",
      transform="identity",  # the data scale; "log" for a positive variable
      quantile_table_config=QuantileTableConfig(),
      eps=controls.eps,
      device=controls.device,
      batch_size=controls.batch_size,
    )
    for _ in range(3)
  ]


copulas = {
  "chain": RosenblattChaincop([1, 2, 3]),
  "vine": RosenblattVinecop(None, pv.RVineStructure.from_order([1, 2, 3])),
  "chain mixture": RosenblattMixture(d=3, decomposition="chain"),
  "vine mixture": RosenblattMixture(d=3, decomposition="vine"),
}
for name, copula in copulas.items():
  dist = RosenblattDist(copula, margins()).fit(y[:400], controls, x=x[:400])
  print(name, dist.logpdf(y[400:], x=x[400:]).mean())

draws = dist.sample(100, x=x[400:], seeds=[1])  # one draw per covariate row
```

The covariates reach every margin, chain factor and pair copula. Drop `x=`
everywhere for the unconditional setting, and give each margin a
`noise_feature_seed`, as below. `RosenblattDist` also has `pdf`,
`loglik` and the marginal transforms, and `rosenblatt` and
`inverse_rosenblatt` when the copula is not a mixture, a vine's along its
structure's own order. A copula can be fitted
on its own, on copula-scale data, with the same `fit(u, controls, x=x)`.

**Unconditional margins.** TabPFN, TabICL and Nori cannot be fitted on no
feature, nor on a constant one, so a margin fitted without `x` on one of
them needs `noise_feature_seed`, and refuses the fit without it. The margin
is then fitted on one auxiliary feature $\xi_i \sim N(0, 1)$, drawn
independently of the responses from that seed, and every prediction averages
the backend's quantile functions over five fixed quantiles of $N(0, 1)$.
Since $\xi$ is independent of $\mathbf Y$, it leaves $F_{Y_j}$ unchanged.
The chain factors and pair copulas need nothing: their features include
copula scores. Any pyvinecopulib margin, such as `Kde1d()`, also works,
passed as `RosenblattDist(copula, Kde1d())`. The
[unconditional notebook](notebooks/unconditional.ipynb) uses TabPFN margins.

## Time series

In the forecasting setting $\mathbf Y = \mathbf Y_{t+1}$ and $\mathbf Z$ is
the past window, $\mathbf Y_{t-L+1:t}$ and the covariates over it, with
$\mathbf X_{t+1}$ where it is known at $t$. A forecaster is a
`ConditionalMargin` like the others, with three differences: its fit rows
are time steps, oldest first, on a regular clock, and a missing step stays
as a `NaN` row; its `context_length` $L$ is required, with no default, and
a window longer than the model's maximum is refused; and its
pseudo-observations are prequential. `pending_rows` and `min_history` say
which rows of a window are not yet known at issue and how many observed ones
a forecast needs. The same two decompositions and mixtures then apply, and
`forecast_at(rows)` reads a query as the forecast of a fitted step rather
than of the step after the series.
[docs/time-series.md](docs/time-series.md) states the contract and gives
the example.

## Notebooks

[`notebooks/unconditional.ipynb`](notebooks/unconditional.ipynb) and
[`notebooks/iid_regression.ipynb`](notebooks/iid_regression.ipynb) fit the
chain, the vine and both mixtures with TabPFN at $d = 3$, score them on
held-out rows against the true density, sample from them, and compare
`pit_folds`. `make test-notebooks` executes them and needs a TabPFN token.
On eight idle CPU cores, each takes one to one and a half minutes.
On cores shared with other heavy jobs, the same run can take many times
longer.

## Experiments

`npcc-study` runs the paper's simulation study from a config in `configs/`
([docs/running-the-study.md](docs/running-the-study.md)), and
`npcc-application` runs the weather application. Both need the
`experiments` extra. The experiments of the paper's earlier drafts, and their
descriptions, are at commit `bb9b686`.

## Setup

```bash
# Pick exactly one PyTorch flavor: cpu, cu126, cu128, cu130, cu132.
uv sync --extra cpu
# Add the i.i.d. learners TabICL and Nori, or a forecaster:
uv sync --extra cpu --extra backends
uv sync --extra cpu --extra timesfm
```

The declared dependencies are `pyvinecopulib>=1.0.0`, `tabpfn>=9.0` and
`torch>=2.5`, all from PyPI. TS-ICL needs Python 3.12 or later, and a
forecaster reads a local checkpoint (`model_path`, see
[docs/backends.md](docs/backends.md)).

**TabPFN token.** TabPFN runs locally but authenticates once: accept the
license at <https://ux.priorlabs.ai>, then put the API key in a `.env` file
at the repository root as `TABPFN_TOKEN="..."` and call
`dotenv.load_dotenv()`, or export it. The first fit downloads the checkpoint
into `~/.cache/tabpfn/` (`TABPFN_MODEL_CACHE_DIR` overrides it).

**CPU sample-size cap.** TabPFN refuses more than 1000 training rows on a
CPU unless `TABPFN_ALLOW_CPU_LARGE_DATASET=1` is set or
`backend_kwargs={"model_kwargs": {"ignore_pretraining_limits": True}}` is
passed.

## Development

```bash
make help             # list the targets
make check            # ruff, numpydoc, codespell, then ty
make test             # pytest -n auto, hermetic
make test-notebooks   # executes the notebooks; needs a TabPFN token
make hooks            # install the pre-commit hooks
```

The engineering rules are in [AGENTS.md](AGENTS.md).
