# Backends: the univariate conditional distributions

Every univariate conditional distribution npcc estimates comes from one of
six in-context learners: the margins, the chain-rule factors, and the two
directions of every pair copula. This page lists what each one is and how it
is called, with the code path every fact can be checked against. Where a fact
comes from outside this repository, the source is named; **[unverified]**
marks what could not be checked.

Paths are relative to `src/npcc/core/`. Versions are the ones `uv.lock`
resolves; the lower bounds are in `pyproject.toml`.

## The six backends

| `backend=` | Model | Package (extra) | Locked | Adapter |
| --- | --- | --- | --- | --- |
| `tabpfn-quantiles` | TabPFN, v3 by default | `tabpfn>=9.0` (core) | 9.2.0 | `backends/tabpfn_quantile.py` |
| `tabicl` | TabICL | `tabicl>=2.0` (`tabicl`, `backends`) | 2.1.1 | `backends/tabicl.py` |
| `nori` | Synthefy Nori | `synthefy-nori>=0.12` (`nori`, `backends`) | 0.12.0 | `backends/nori.py` |
| `timesfm` | TimesFM 3 | `timesfm>=3.0.2` (`timesfm`) | 3.0.2 | `backends/timesfm.py` |
| `tsicl` | TS-ICL v2 | `tsicl==0.3.1`, Python >= 3.12 (`tsicl`) | 0.3.1 | `backends/tsicl.py` |
| `timestral` | Timestral | `timestral` 1.0.0, git commit `a534bdb` (`timestral`) | 1.0.0 | `backends/timestral.py` |

- Nori resolves from the `allow-newer-torch-cuda` branch of a fork,
  `tvatter/synthefy-nori` (`[tool.uv.sources]` in `pyproject.toml`), locked
  at commit `f992591`. The adapter passes neither `model` nor `model_path`
  to `NoriRegressor`, so it loads the package's default variant `"nori"`,
  which `synthefy_nori/hf.py` (0.12.0, the locked commit) resolves to the
  Hugging Face repository `Synthefy/Nori`, commented there as the base
  model of about 6M parameters. The environment variable
  `SYNTHEFY_NORI_HF_REPO` overrides that repository; npcc does not set it.
- TabPFN's version is `ModelVersion.V3` unless `backend_kwargs` names
  another (`DEFAULT_MODEL_VERSION`, `backends/tabpfn_quantile.py`).
- The registry (`registry.py`, `_register_builtin` calls) is the list above,
  and imports an adapter only when it is requested.

## How each is called

**i.i.d. learners** (`tabpfn-quantiles`, `tabicl`, `nori`). The context is
the training cases. `fit` hands the backend the fitted rows' features and
transformed responses (`ConditionalMargin.fit` → `_fit_model`); a prediction
asks for quantiles at new feature rows (`_predict_quantiles`): TabPFN's and
TabICL's `predict(..., output_type="quantiles")`, Nori's the same. The
features are the covariates `x` for a margin; `[u, x]` for a pair-copula
direction, with the conditioning-set scores before `x` in a non-simplified
vine's later trees; and `[u_pi(1), ..., u_pi(k-1), x]` for a chain factor.
Every copula score among them, the conditioning-set ones included, passes
through the controls' `feature_transform` first; `x` never does. With no
covariates, a margin's feature is one constant column
(`ConditionalMargin._conditioning`).

**Time-series forecasters** (`timesfm`, `tsicl`, `timestral`). The context is
the case's own past window. All three subclass `OneStepMargin`
(`backends/_history.py`). Fit rows are time steps, oldest first, on a regular
clock; a step with a missing response stays in the series as a `NaN` row.
A forecast reads the last `context_length` rows of the response and of the
features, and the query row's features. The last `pending_rows` of the window
(default 0) are gaps, responses and features alike, for a response not yet
verified at issue time, and a window with fewer than `min_history` observed
responses (default 2) gets no forecast. Prediction at new rows reads each row
as a scenario for the step after the last fitted one, `T + 1`; inside
`forecast_at(rows)` (`_forecast.py`), query `i` is the forecast of fitted row
`rows[i]` from its own window. [time-series.md](time-series.md) states the
whole contract.

| | Native levels | Maximum context | Source of the maximum |
| --- | --- | --- | --- |
| TimesFM 3 | 9: 0.1, 0.2, ..., 0.9 | 15360 | `global_context`; asserted in timesfm 3.0.2's own test |
| TS-ICL v2 | 99: 0.01, 0.02, ..., 0.99 | 8192 | `max_context_len` in the v2 checkpoint |
| Timestral | 21: 0.01, 0.05, 0.10, ..., 0.95, 0.99 | 32768 | `context_length` in the checkpoint's `config.json` |

- TimesFM's levels are read from the checkpoint's `config.json`
  (`quantiles`), falling back to 0.1, ..., 0.9 when it names none
  (`_DEFAULT_LEVELS`). The published `google/timesfm-3.0-pytorch` config
  names those nine, and 20 transformer layers.
- TS-ICL's 99 levels are fixed in the adapter (`_LEVELS`). The 8192 was read
  from the `tsicl-v2.ckpt` checkpoint's pickled model config, beside
  `max_target_len` 720.
- Timestral's levels and maximum come from `config.json` (`quantile_knots`,
  `context_length`); both values were checked in the published
  `mistralai/Timestral-209M` config, the adapter's default checkpoint, and in
  the 5M one.
- `context_length` is required, with no default, and must be at least 2. A
  window longer than the model's maximum is refused, not truncated
  (`OneStepMargin.__init__`; each adapter's `_forecast_windows`).
- Default inference batch size: 16 windows (`ONE_STEP_BATCH_SIZE`,
  `registry.py`).

**Covariates.** The leading features are known-future covariates, read over
the window and at the query; the trailing `history_columns` are past-only,
read over the window alone, and a query carries zero placeholders for them.

| | Known-future | Past-only | Missing slots |
| --- | --- | --- | --- |
| TimesFM | `past_future_covariates` | `past_only_covariates` | npcc interpolates covariate gaps linearly over the window, never using the query; target gaps go to TimesFM as `NaN` |
| TS-ICL | `covars`, window and query | the same `covars`, `NaN` at the query | `NaN`, with `nan_fill="batch"` |
| Timestral | `known_covariates` | `past_covariates` | `NaN`, masked by Timestral |

- That TimesFM fills target gaps itself is the adapter's docstring;
  timesfm 3.0.2 ships a `linear_interpolation` of `NaN` values
  (`timesfm3/torch/timesfm3_forecaster.py`), but where it is applied is
  **[unverified]**.
- Timestral is called with `clip_nonnegative=False`, since the margin's
  transform owns the support, and keeps its default
  `symmetric_averaging=True`: the forecast of the window averaged with the
  reflected forecast of its negation (timestral 1.0.0,
  `forecaster.py`, `forecast`).
- TS-ICL is called with `tta="none"`, `allow_covar_forecast=False` and
  `allow_auto_complete=False`, at `fp32`.
- TS-ICL is called with a horizon of 8 steps, and only its first step is
  read (`_HORIZON`, `backends/tsicl.py`). On every step of that horizon the
  known covariates are the query's own, the value known at issue time, and
  the past-only ones are `NaN`. This works around the package: with tsicl
  0.3.1 and `tsicl-v2.ckpt`, a known covariate observed at a single horizon
  step is not used. The evidence is a toy series `y = 2x + 0.2e` with `x`
  known, 365 past steps and 48 windows. At a one-step horizon, moving `x`
  from -3 to +3 moved the median by about ±0.1, where the truth moved by ±6.
  The step-1 median's RMSE stayed at the no-covariate level: 9.7 noise
  standard deviations for an i.i.d. `x` and 3.1 for a smooth one. The
  package's reference attention head (`TSICL_FAST_HEAD=0`) gives the same
  numbers, and so does a longer horizon whose later covariates are `NaN`.
  With the later covariates set to the query's value, the RMSE is 3.1 and
  1.4 at H = 2, and 0.22–0.24 and 0.18–0.20 for every H from 3 to 32. The
  step-1 forecast still moves slightly with H, mostly in the lower tail. On
  the same toy (tsicl 0.3.1, `tsicl-v2.ckpt`, 48 windows, all 99 levels),
  the largest single-quantile shift was at the 0.01 level in both cases. For
  an i.i.d. `x` it was 1.01 noise sd between H = 4 and 8, and 1.31 between
  8 and 16. For a smooth `x` it was 0.11 and 0.23. The median moved by at
  most 0.06 / 0.15 (i.i.d.) and 0.03 / 0.05 (smooth), and by 0.011–0.018 on
  average. Since the forecast depends a little on H, the horizon is a
  constant, kept above the smallest one that works, and not a setting. No
  later row's covariate enters a forecast:
  `tests/test_tsicl.py::test_horizon_repeats_the_query` pins the call, and
  the no-look-ahead tests in `test_forecasting.py` and `test_prequential.py`
  run on this call path through a fake model.

## One read-out for every backend

Every backend returns a table of conditional quantiles, and one read-out
turns it into a distribution function, a density and a quantile function
that agree with one another (`_quantile_table.py`, module docstring):

1. **Levels.** An i.i.d. learner is asked for 21 levels
   `alpha_k = Phi(t_k)`, `t_k` equally spaced on `[-3.25, 3.25]`, so from
   0.00058 to 0.99942 (`QuantileTableConfig`, `margin.py`). A forecaster's
   own levels are used at their own normal scores (`_native_levels`), all of
   them or the subset `QuantileTableConfig.native_levels` keeps, for example
   TS-ICL's 99 thinned to TimesFM's nine; the model is still called on its
   whole grid. A forecaster's margin refuses a changed `n_quantiles` or
   `normal_limit` (`OneStepMargin._check_grid`), and an i.i.d. learner's
   refuses `native_levels` (`ConditionalMargin._native_subset`).
2. **Smoothing.** The sorted row is fitted by penalized least squares on
   its second differences, weighted by the precision of a sample quantile,
   with bandwidth `smoothing` (0.65 normal-score units) at the median; slopes
   are floored at `min_slope` (0.2) times the row's mean slope.
3. **Interpolation.** Linear in the normal score `t`, so
   `F(z) = Phi(t(z))`, `f(z) = phi(t(z)) / Q'(t)` and
   `F^{-1}(p) = Q(Phi^{-1}(p))` hold exactly.
4. **Tails.** The mass beyond the outermost levels, `Phi(-3.25)` per side on
   the default grid and the endpoint probability on a native one (0.1 per
   side for TimesFM), goes uniformly toward a finite end of the support and
   exponentially toward an infinite one, at a rate read from the outer three
   cells (`TAIL_CELLS`) and floored (`TAIL_MIN_SLOPE`).

The same settings serve every backend: no backend has a tuning of its own.
The read-out works on the modeled scale, after the response transform
(`identity`, `log`, `logit` or `probit`, `_transform.py`), whose Jacobian
the density includes.

## Pseudo-observations are out of sample

A copula is fitted on probability integral transforms of the training rows,
and an in-context learner that holds a row in its context places that row's
response better than a new one. So every such transform is computed without
its own row's response.

- **i.i.d. learners: cross-fitting.** `ConditionalMargin.fitted_cdf`
  (`margin.py`) splits the fitted rows into `pit_folds` folds and reads each
  fold off a copy of the margin fitted on the others; the margin's own
  model, fitted on every row, is the one evaluated afterwards. The partition
  is a uniform random one with near-equal folds, from a generator seeded
  with 0, and rows equal in features and response share a fold
  (`fold_assignment`, `_crossfit.py`). `pit_folds` defaults to 5
  (`PIT_FOLDS`); 1 reads every row in sample. Each fold's fit sees about
  `(pit_folds - 1) / pit_folds` of the rows, which must lie in the backend's
  documented sample-size range: TabICL's `n_range` starts at 300
  (`registry.py`), so 375 rows at five folds. It is set on a margin (`create_backend(...,
  pit_folds=...)`) and on the copula's controls
  (`FitControlsRosenblattBicop.pit_folds`).
- **Forecasters: prequential.** `OneStepMargin.fitted_cdf`
  (`backends/_history.py`) forecasts row `s` from at most `context_length`
  rows before it, with row `s`'s features as the query (past-only ones
  zeroed). Rows after `s`, and row `s`'s own response, never reach the
  model. A row with a missing response, or whose window holds fewer than
  `min_history` observed responses, gets `NaN`, and each level of a
  decomposition adds its own warm-up. There is no in-sample switch: a
  forecaster refuses any `pit_folds` but the default.
- **Scores from the same readings.** `fitted_logpdf()` is the out-of-sample
  log density of every fitted row, read off the tables `fitted_cdf` uses:
  on a margin, a chain, a vine, a mixture and a `RosenblattDist`
  (`margin.py`, `chaincop.py`, `vinecop.py`, `mixture.py`, `dist.py`). It
  estimates the density `logpdf` evaluates, for a vine the average over the
  orders it can be drawn in. For a forecaster it is the prequential log
  score, with no refit per origin.
- **Where they are used.** The margins' transforms, which the copula is
  fitted on (`RosenblattDist.fitted_copula_data`, `dist.py`); a vine's
  pseudo-observations for its second and later trees, the out-of-fold
  h-functions `RosenblattBicop.fitted_hfunc1` / `fitted_hfunc2`
  (`bicop.py`, read through `_TrainingPair` by the vine's fit cascade,
  `vinecop.py`); and the data a vine mixture selects its structures on. A
  chain-rule factor's response and features are all columns of the margins'
  transforms, so a chain computes no pseudo-observation of its own
  (`chaincop.py`, module docstring).

The tests that pin the rule: `test_iid_cross_fitting_never_puts_a_rows_response_in_its_own_context`,
`test_identical_rows_share_a_fold` and
`test_the_vine_fits_its_second_tree_on_out_of_fold_h_functions`
(`tests/test_crossfit.py`); `test_the_copula_is_fitted_on_the_out_of_fold_transforms`
(`tests/test_dist.py`); `test_no_look_ahead_at_every_level`,
`test_pending_rows_are_gaps_in_every_window`,
`test_min_history_withholds_thin_windows` and
`test_one_step_margin_refuses_other_fold_counts`
(`tests/test_forecasting.py`).

## Unconditional margins

With no covariates, TabPFN 9.2, TabICL 2.1.1 and Nori 0.12.0 all refuse a
margin's fit: each drops a feature constant across the fit rows and cannot be
fitted on none (TabPFN and Nori with "All features are constant", TabICL with
an `IndexError`), and none documents an option for it. Their adapters declare
`requires_features`, and an unconditional fit on one is refused unless the
margin's `noise_feature_seed` is set. With it, the backend is fitted on one
auxiliary feature, $\xi_i \sim N(0, 1)$ i.i.d., drawn on a CPU generator
seeded with `noise_feature_seed` and independent of the responses, and every
prediction (pointwise, and at the cross-fitted folds) averages the backend's
quantile functions at the five nodes $\Phi^{-1}((k - 1/2)/5)$. Since $\xi$
is independent of $Y$, $F_{Y \mid \xi} = F_Y$: the feature leaves the
estimand unchanged. Such a margin is evaluated without `x`, and refuses one.
The chain factors and pair-copula directions need no such feature, since
theirs include copula scores, and a one-step forecaster refuses the setting.

Averaging rather than reading at $\xi = 0$ was measured for each backend on
three laws (normal, gamma, Student $t_3$), $n \in \{500, 2000\}$, and three
seeds: equal for TabPFN, slightly better for TabICL, and for Nori at $n = 500$ an excess log score of 0.007 rather
than 0.038 nats on a normal law, with a third of the seed-to-seed spread.
