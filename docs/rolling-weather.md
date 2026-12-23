# Single-horizon weather forecasts with Model A2

Each station issues one joint forecast per day. The default lead is 24 hours
from 00 UTC. Three variables enter the vine in the order temperature, relative
humidity and surface pressure. Each simulated triple determines dew point and
water vapor mixing ratio through the same MeteoSwiss equations as the tabular
study. These five outputs have a three-dimensional joint density on the
measured variables only.

## Run a small study

Use Python 3.12 and a dedicated environment. The two optional packages can
share one installation. TS-ICL 0.3.1 requires Torch below 2.10. Replace
`cpu` with `cu126`, `cu128` or `cu130` for a supported CUDA environment.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/npcc/a2-env"
uv sync --locked --python 3.12 --extra cpu --extra experiments --extra tsicl --extra timesfm
```

Choose one backend per run in [the study configuration](../configs/application_a2.toml).
Use a trusted local checkpoint and a separate output directory for each study.
The command reads local weights without downloading models.

| backend | model_path | Native probabilities |
|---|---|---|
| `tsicl` | `~/.cache/npcc/tsicl-v2.ckpt` | 0.01 to 0.99 by 0.01 |
| `timesfm` | `~/.cache/npcc/timesfm-3.0-pytorch` | 0.1 to 0.9 by 0.1 with the published weights |

The [TS-ICL v2 checkpoint](https://huggingface.co/taharnbl/TS-ICL/tree/main)
and code have a non-commercial license. For
[TimesFM 3](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572)
place `config.json` and `model.safetensors` in the same directory.

Set `data_dir` to the verified weather archive containing `x.nc` and `y.nc`,
or use the application's `fetch` command. For a quick pipeline check use
these settings in a copy of the configuration. The short history and small
number of draws are for testing only.

```toml
stations = [0]
train = [2020-12-19, 2020-12-31]
test = [2021-01-01, 2021-01-02]
context_length = 10
min_history = 3
n_draws = 6
```

```bash
cfg=configs/application_a2.toml
run=results/a2-tsicl
uv run --no-sync npcc-application preflight --config "$cfg" --stations 0
for stage in margins copulas evaluate; do
  uv run --no-sync npcc-application "$stage" --config "$cfg" --out "$run" --stations 0 || break
done
```

Use `--resume` on margins or copulas to reuse completed station stages.
The configuration, archive, checkpoint and stored file digests are checked.
The first training days warm up the margin, first-tree and second-tree
histories. Start training early enough for all three to reach `min_history`
before the first test issue. Evaluation requires every test issue.

## Batched execution

The `margins` stage batches variables and issue dates. The `copulas`
stage first replays the six directional forecasts for each eligible issue.
It retains each conditional rank and reads the directional density from the
same forecast. Once the rank histories are available, it evaluates the
second tree on the test dates. Each stage applies the verification cutoff
separately for every issue. Histories with different lengths or missing
slots run in separate batches.

Simulation uses the same base uniforms and mixture allocation for each
station and issue regardless of batching. It first inverts the upper edge
for every root. Both leaf ranks are then known, so all first-tree inversions
can run together. The number of simulated draws stays fixed.

`batch_size` caps the number of forecast rows per model call across dates,
directions and draws. The engine gathers only the history windows needed
for that call. Larger batches can require substantially more memory with
a long context. If memory is tight, reduce `batch_size` before shortening
the history. Changing the batch size can produce small floating-point
differences. Use a separate output directory when comparing settings.

## Information available at issuance

Write $Y_t=(T_t,R_t,P_t)$ for the measurements verifying the forecast
issued at $t$, and $X_t$ for its known weather and calendar predictors.
At lead $h$ with reporting delay $d$, a previous issue $s$ enters the
history only if $s+h+d\le t$. At +24 h and the default one-hour delay,
yesterday's observation is still pending. Set the delay to zero if it is
available exactly at issue time. Keep gaps on the daily grid. TS-ICL
masks missing targets. TimesFM interpolates within historical rows and
extends the closest observed value at a boundary. Current query values
never enter this interpolation.

Each margin forecasts one variable from its own history, the histories of
the other two measurements and the known predictors. Historical marginal
PITs $U_{j,s}=\widehat F_{j,s}(Y_{j,s})$ come from forecasts made with the
information available at $s$. Both directions of each pair receive all three
past observations and all three past PITs alongside the known predictors.
The future slot of each historical-only channel is unavailable. The queried
conditioning PIT is supplied separately. An upper-tree edge also gets the
root PIT and its own historical conditional ranks.

For root $r$ and leaves $i,j$, define
$W_{i|r,t}=\widehat F_{i|r,t}(U_{i,t}\mid U_{r,t})$ and likewise for $j$.
The replay produces six such ranks per day. A rank enters later histories
on the same verification schedule as its observation. Each pair density
averages both Rosenblatt directions without a Sinkhorn projection.

$$
c_t^{(r)}(u)=c_{ir,t}(u_i,u_r)c_{jr,t}(u_j,u_r)
 c_{ij|r,t}(w_{i|r},w_{j|r}\mid u_r),\qquad
c_t^{\rm mix}(u)=\tfrac13\sum_{r=1}^3 c_t^{(r)}(u).
$$

The three structures share their first-tree estimators. The mixture uses
a balanced random allocation of base draws across roots. The density score
uses the log of the mean density. Directional sampling and the averaged
density can disagree when the two estimated directions are incompatible.
Check sample calibration separately. As in the tabular study, simulation
uses linear interpolation of 199 stored marginal quantiles with constant
endpoints. Density evaluation uses the native quantile reconstruction.

## Library interface

The existing `ConditionalMargin` and `RosenblattBicop` APIs take chronological
fit rows. All prediction rows describe scenarios at the same next origin.
Refit with updated history when the clock advances. Pass the count of
trailing historical-only feature columns as `history_columns` and use zeros
for these columns at prediction. The adapter excludes their future values.

```python
from npcc import FitControlsRosenblattBicop, fit_rolling_vines

controls = FitControlsRosenblattBicop(
    backend="tsicl",
    backend_kwargs={"context_length": 256, "history_columns": 6},
    feature_transform="logit",
    batch_size=16,
)
# u_history (n, 3), x_history (n, p + 6), verified_ranks (n, 3, 2).
# The final six columns hold past measurements and marginal PITs.
fit = fit_rolling_vines(
    u_history, controls, x=x_history, conditional_history=verified_ranks
)
log_density = fit.vines[0].logpdf(u_now, x=x_now)
```

Omit `conditional_history` during warm-up. Call
`fit.conditional_pits(u_now, x=x_now)` to compute ranks at each historical
origin. Axis 1 selects the root and axis 2 lists the two leaves in ascending
variable order. Ordinary batch vine fitting computes ranks in sample, so
use the chronological helper for this study.

## Results

The station directory `stations/000/a2/` holds the measured marginal PITs,
log densities, quantiles, replayed ranks, scores and optional five-variable
draws. The `tables/` directory contains `rolling_margins.csv` for marginal
calibration, `rolling_scores.csv` for all three roots, the mixture, independence
and a Gaussian reference, and `rolling_paired.csv` for paired score differences
with date-block intervals. The Gaussian correlation uses training PITs
available by the first test issue. Only the measured triple enters the log
score. The energy and variogram scores cover both the triple and all five
outputs, and the sample CRPS covers each output.

## TimesFM dependence study

With a single-station TimesFM run from `rolling_study.py` and its 100-draw
score file, run the following command from the repository root.

```bash
uv run python scripts/paper/application/timesfm_dependence.py results/a2-crossed results/timesfm-dependence
```

The script uses the saved marginal forecasts for every comparison and scores
observed outcomes without generating draws. It defaults to CPU. With
`--device cuda`, it caps the PyTorch allocator at 25% of device memory and
pauses for one third of each batch’s runtime, targeting a 75% duty cycle.

Each pair uses logit or probit for both the conditioning coordinate and
response. Minimal inputs retain the pair history and the current conditioning
coordinate, including the root PIT in the second tree. Intermediate inputs
add weather predictors and all three historical marginal PITs. Full inputs
also include past measurements.

`calibration.csv` and `dependence.csv` describe marginal PITs before and
during testing. The historical cutoff respects the reporting delay.
`daily.csv` contains joint negative log likelihoods for the three observed
variables. In `summary.csv` the reference is the saved full logit fit.
In `comparisons.csv` a negative difference favors the model over the named
reference. Both files report exploratory 95% date-block bootstrap intervals.

### Dependence context length

To compare intermediate and full probit on the same forecast dates, reuse the
previous study's 256-day scores and the original 256-day TimesFM margins.

```bash
uv run python scripts/paper/application/timesfm_dependence.py results/a2-crossed results/timesfm-context --context-study results/timesfm-dependence
```

Both trees use the same rolling window of 32, 64, 128, 256 or 512 calendar
days. The minimum verified history is capped at three quarters of the
window to accommodate the reporting delay and gaps in short windows.
Every test date must qualify for both trees. The summary gives joint NLL,
copula NLL (the difference from independence), and the difference from the
256-day result for the same feature set. Negative differences favor the
candidate. The intervals are paired by date.

For each new length the NPZ files include native transformed quantiles by
issue, directed pair and probability level. First-tree forecasts include
the warm-up needed for the second tree. Both trees' log contributions are
stored by test issue and root. The 256-day scores come from the earlier
study, which saved only combined root logs and conditional ranks.
