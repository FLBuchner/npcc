# One-step forecasting

The forecasting setting uses the same classes as the i.i.d. and
unconditional ones. The response is $Y = Y_{t+1}$ and the conditioning set is
$Z = (Y_{t-L+1:t}, X_{t-L+1:t+1})$: the last $L$ steps of the series and the
covariates, the next step's included where they are known in advance. Only
the backend changes. Every univariate regression -- each margin, each
chain-rule factor, each pair-copula direction -- is a one-step forecaster
(`tsicl`, `timesfm` or `timestral`), whose context is the case's own past.

## The series

Fit a chronological series as rows in time order on a regular clock: `y` of
shape `(T, d)` and `x` of shape `(T, p)`. A step without a record stays in the
series as a gap row, NaN in `y` and `x`, so that every window keeps its
spacing. A row missing any variable is a gap for every variable. Tabular
backends refuse gap rows.

```python
from npcc import (
    FitControlsRosenblattBicop, QuantileTableConfig, RosenblattDist,
    RosenblattMixture,
    create_backend, forecast_at,
)

window = {
    "model_path": "~/.cache/npcc/tsicl-v2.ckpt",
    "context_length": 256,   # required: L
    "history_columns": 0,    # trailing past-only columns of x
    "pending_rows": 1,       # rows not yet verified at issue
    "min_history": 64,       # observed rows a forecast needs
}
margins = [
    create_backend("tsicl", transform="identity",
                   quantile_table_config=QuantileTableConfig(),
                   eps=1e-6, device="cuda", batch_size=None,
                   backend_kwargs=window)
    for _ in range(d)
]
copula = RosenblattMixture(d=d, decomposition="vine", k=5)  # or "chain"
controls = FitControlsRosenblattBicop(
    backend="tsicl", backend_kwargs=window, feature_transform="logit",
)
dist = RosenblattDist(copula, margins).fit(y, controls, x=x)
```

## The contract

**Window.** Row $s$ is forecast from rows $s-L, \dots, s-1$ (every earlier
row while $s < L$). The last `pending_rows` of them are gaps, response and
features alike: with a 24-hour lead and a one-hour reporting delay,
yesterday's observation is not known when today's forecast is issued. A row
whose window holds fewer than `min_history` observed responses gets no
forecast. The query is row $s$'s own features, with its `history_columns`
replaced by zero placeholders.

**Pseudo-observations.** `fitted_cdf()` of a forecaster is the prequential PIT
series, $\hat F(y_s \mid \text{window of } s)$, so no response is ever in its own
context. `RosenblattDist.fit` fits the copula on the margins' PITs. The chain
rule's factors regress each PIT series on the earlier ones, which are the
current step's known covariates. Each vine tree is fitted on the conditional
PIT series of the tree below, read the same way. Every pseudo-observation is
one-step-ahead, as cross-fitting makes each i.i.d. one out of fold. There is
no in-sample switch: a forecaster refuses any `pit_folds` but the default.
Gap and warm-up rows are NaN, and each level adds its own warm-up.

**Scores without refitting.** `fitted_logpdf()` is the prequential log density
at every fitted row, read from the same forecasts in the same passes: on a
margin, on a chain (the sum over its factors), on a vine (the average over
the orders it can be drawn in, as its `logpdf`), on a mixture (the log of the
members' mean, each member's still available), and on a `RosenblattDist`
(margins plus copula). One fit of the whole series scores a test period, with
no fit per origin. A vine's `fitted_pair_average_logpdf()` is the product of
its pairs' averages, in general not a density for $d \geq 3$, which the
weather application's vine arms score.

**Forecasts at any row.** `pdf`, `logpdf`, `cdf`, `icdf` and `sample` read a
query as the step after the series, $T+1$. Inside `forecast_at(rows)`, query
$i$ is instead the forecast of fitted row `rows[i]`, issued from its own
window. A fitted row's covariates can be passed as they are:

```python
rows = torch.as_tensor(test_rows).repeat_interleave(500)
with forecast_at(rows):
    draws = dist.sample(len(rows), x=x[rows])   # 500 scenarios per test row
```

Windows of one length and one missing pattern are batched through
`forecast_windows`, so a forecast does not depend on what shares its batch.

**Read-out.** Each forecaster's table is read on its native levels: TimesFM's
nine (0.1 to 0.9), Timestral's 21 and TS-ICL's 99 (0.01 to 0.99).
`QuantileTableConfig(native_levels=...)` keeps a subset of them, so heads can
be compared on one grid, for instance all three on TimesFM's nine, or TS-ICL
thinned to Timestral's 21. The model is still called once on its whole grid;
only the columns read change, at every margin, chain factor and pair
direction, and in every read-out above. A level must be on the native grid
(to within $10^{-6}$), and a backend without a native head refuses the
setting.

## Choosing Z

Two choices, expressible at every level, since `x` reaches margins, chain
factors and vine edges alike:

- **PIT history only.** `x` holds the known covariates and `history_columns =
  0`. Each regression still reads its own response's past, and a copula
  regression the past of the scores it conditions on.
- **PIT history plus original-scale history.** Append past-only series to
  `x`, for instance the $d$ responses themselves, and set `history_columns` to
  their number. A window reads them at past rows, and a query never at its own.

To give the copula a different `x` than the margins, fit the two halves
separately: the margins, then `copula.fit(RosenblattDist.fitted_copula_data(
margins, y), controls, x=x_copula)`.

## Warm-up cost

A warm-up row, $s < L$, has a window of its own length, and a window holding
a gap has a missing pattern of its own, so each such row is one forward pass.
Padding short windows with leading gap rows would let them share a call, but
not without changing numbers. Measured on one series ($L = 730$, 986 rows,
three gap rows, shared A100 vGPU), a padded window alone gives the unpadded
answer exactly with TS-ICL and TimesFM, and within $2 \times 10^{-5}$ with
Timestral. Batched with windows of other missing patterns, it moves by
$2 \times 10^{-6}$ (TS-ICL), $4 \times 10^{-5}$ (Timestral) and $0.23$
(TimesFM). The windows are therefore not padded.

| backend | `fitted_cdf` | warm-up rows (725 calls) | full windows (256 rows) |
|---|---|---|---|
| TS-ICL | 56 s | 33 s | 14 s (55 ms per row) |
| TimesFM 3 | 239 s | 176 s | 55 s (215 ms per row) |
| Timestral | 39 s | 24 s | 8.5 s (33 ms per row) |

Start the series $L$ steps or more before the first row you score, and keep
in mind that each level of a decomposition adds `min_history` rows of
warm-up. The full-window rows took 252 calls for 256 rows: a gap anywhere in the
window gives a row a pattern that no other row shares.

## Model A1: daily weather forecasts

[`configs/application_a1.toml`](../configs/application_a1.toml) forecasts
temperature, relative humidity and pressure at each of the 131 MeteoSwiss
stations, one issue a day (00 UTC, +24 h, a one-hour reporting delay), with
2017-2020 as history and 2021 as the test year. The dew point and the mixing
ratio are derived from each draw. One backend serves every regression
(`backend`, or `--backend`), and the context length is an axis
(`context_lengths = [365, 730]`): one cell per station and $L$. The arms are
the chain-rule and R-vine mixtures, their first members, and the
independence copula, all on the same margins. The chain mixture holds
$K = 5$ orders; the vine mixture holds $\min(K, \text{number of vines})$
distinct structures, drawn as the simulation study draws them, which at
$d = 3$ is all three. Structures come from training rows verified before the
first test issue. Relative humidity is modeled as a fraction on the probit
scale, so no draw exceeds saturation; a humidity of exactly 100 % is moved
to 99.95 % when the series is built. `past_observations`
chooses $Z$. The copulas are fitted with the simulation study's controls:
the probit response, the default read-out of every quantile table (the
margins' too), and `feature_transform`, `"identity"` or `"probit"`, which the
configuration must set.

```bash
cfg=configs/application_a1.toml
uv run npcc-application preflight --config "$cfg" --stations 0
uv run npcc-application run --config "$cfg" --out results/a1 --stations 0
```

Every arm has the joint log score at every test issue. Draws are taken
only for the two mixtures and the independence copula, `n_draws = 100` per
issue, at the first test day and every `draw_stride = 7`-th day after it (52
days of 2021), under common random numbers: for a given station, day and
draw, every arm inverts the same uniforms, and both mixtures read the same
member choice, each against its own number of members, seeded from
`(base_seed, station, day)`. Each draw is mapped to the variables' scales by
the margins' own quantile functions, so its margins are the ones the log
score evaluates. The draw scores are fair estimates, unbiased for the
forecast's score whatever the number of draws. The energy and variogram
scores read the three measured variables, each divided by its training
standard deviation (`energy`, `variogram`); the same over all five variables
are `energy_all` and `variogram_all`. The margins, which every arm shares,
are scored at every test issue without draws: the PIT, the log density, and
the CRPS of the read-out's quantile function, integrated on 239 levels that
reach $10^{-6}$ into each tail.

`run` takes `--resume` and `--shard I/K` like `npcc-study`. Each cell keeps its
arrays under `cells/<key>/` (`predictions.npz`, `logs.npz`, `draws.npz`). The
tables are `log_scores` (every arm's joint log score at every test issue),
`draw_scores` (the energy and variogram scores, the dew point's and mixing
ratio's CRPS and the physical violations of each sampled arm at each scored
issue), `margins` (PIT, log density and quantile CRPS), `members` (each
mixture member's copula log density) and `timing`, with the summaries
`summary_scores`, `summary_paired` (the vine mixture minus each other arm,
with date-block intervals), `summary_margins` and `summary_timing`, all per
$L$.

A sixth arm, the recalibrated independence copula `recal` (each margin's
PIT regressed once more on the covariates alone; see the simulation study's
arm of that name), is added to a finished run rather than fitted with it:

```bash
uv run npcc-application run --config "$cfg" --out results/a1 --add-arm recal
uv run npcc-application run --config "$cfg" --out results/a1 --resume
```

The first command fits it on every finished cell that lacks it, from the
PITs in the cell's `predictions.npz`, with the chain factors' controls and
covariates and no copula score; no margin is fitted again and nothing is
drawn, so it has the log score only. It writes the arm's log density into
`logs.npz`, its fit into `timing` and its log scores into `log_scores`, last.
A cell that holds the arm is skipped, a finished cell without
`predictions.npz` is refused before anything is fitted, `--shard` splits the
cells, and the run's signature is checked, not rewritten. The second command
collects the tables, the arm among the others. It also writes `summary_paired_recal`
(each arm less recal, and recal less independence, with date-block
intervals) and `summary_station_recal` (the same per station).

Before every cell is done, `collect` writes the same tables and summaries
for the finished cells of a selection into a folder of its own, and writes
nothing in the run folder:

```bash
uv run npcc-application collect --config "$cfg" --run results/a1 \
  --out results/a1-L365 --context-lengths 365 [--stations 0 1] [--format csv]
```

`selection.json` in `--out` lists the cells read, the selected cells left
out unfinished, the arms, and whether recal entered: it does where every
cell read holds it, and where only some do it is left out of every table,
with a warning, so that every arm covers the same cases.
