# Time-series NPCC with TS-ICL

The sequence API produces a separate multivariate forecast for each lead.
A single conditioning scenario gives all leads in one prediction per direction.
The station study uses a three-variable C-vine with temperature as its root
at +3, +6, +9, +12, +15, +18, +21 and +24 hours. Draw numbers are local
to a lead. These forecasts do not define a joint trajectory.

## What the weather study tests

The comparison asks whether modeling dependence improves forecasts when
all methods use the same marginal distributions. It uses the
[MeteoSwiss station data and physical formulas](../scripts/paper/application/README.md)
from the +24 h application. The sequence study has its own forecast history,
configuration and reports.

| Stage | What it computes | What a later forecast can use |
|---|---|---|
| Margins | Temperature, relative humidity and pressure quantiles at every lead | The marginal probability integral transform (PIT) of each verified observation |
| First tree | Humidity and pressure ranks conditional on temperature, replayed at each historical issue | Both conditional ranks after verification |
| Second tree | Dependence between those ranks given the temperature PIT | A density estimate and simulated triples for each lead |

The two trees run in the `copulas` stage. A missing observation keeps
its time slot. Scoring requires all eight leads and both derived variables
for an issue. The configuration uses 2016 for warm-up, 2017–2020 for
training the Gaussian reference and computing score scales, and 2021
for testing. TS-ICL weights stay fixed throughout. Verified test outcomes
can enter the history of later forecasts.

## Install

Use Python 3.12. The optional [TS-ICL 0.3.1 package](https://pypi.org/project/tsicl/0.3.1/)
requires Torch below 2.10. Use a separate environment for the study.
The CPU example also works with a supported CUDA extra in place of
`cpu` (cu126, cu128 or cu130). Keep one Torch flavor per environment.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-a3
uv sync --locked --python 3.12 --extra cpu --extra experiments --extra tsicl
```

The [TS-ICL v2 checkpoint](https://huggingface.co/taharnbl/TS-ICL/tree/main)
and code have a non-commercial license. Place a trusted copy of
`tsicl-v2.ckpt` at `~/.cache/npcc/tsicl-v2.ckpt` or change the path in
[the configuration](../configs/application_a3.toml). The tested checkpoint
has SHA-256 `937e4970faca4f81eb722152c9e7f1c8377f40d3a7373b520eae88e8d67b3d0f`.
The application reads the local file without downloading weights.

## Forecast a margin and a pair

```python
from pathlib import Path
import torch
from npcc import (
    SequenceContext, SequenceMargin, SequenceRosenblattBicop,
    create_sequence_backend,
)

engine = create_sequence_backend(
    "tsicl", model_path=Path.home() / ".cache/npcc/tsicl-v2.ckpt",
    device="cpu", batch_size=8,
)
# One origin, 64 observed steps, eight forecast steps.
x = torch.arange(72, dtype=torch.float64).reshape(1, 72, 1)
y = (x[:, :64, 0] / 8).sin()
margin = SequenceMargin(backend=engine)
forecast = margin.forecast(SequenceContext(y, x), horizon=8)
medians = forecast.icdf(torch.full((1, 8), 0.5))

# Illustrative historical PITs. In an application these must come from
# the marginal forecasts issued before each observation was known.
history = torch.rand(1, 64, 2).clamp(0.001, 0.999)
pair = SequenceRosenblattBicop.from_data(history, backend=engine, x=x)
uv = torch.full((1, 1, 8, 2), 0.5)
density = pair.pdf(uv)  # (origin, scenario, lead)
```

Time runs along axis 1 of each history, oldest first. Use NaN for missing
observations and retain their time slots. Supply known covariates across
the history and future, with finite future values. The margin accepts a
shared probability grid or per-origin, per-lead queries. All probability
levels are reconstructed on the model's native grid, with 1% in each
tail for TS-ICL. The same reconstruction produces CDFs, densities and
inverse CDFs.

For a three-variable vine, pass `[B,L,3]` marginal PIT histories to
`SequenceRosenblattVinecop.from_data`. Also pass `conditional_history`
of shape `[B,L,2]` in the order humidity given temperature, pressure given
temperature. Generate it by evaluating `first_tree(...).rosenblatt(...)`
at each historical issue using only earlier information. Keep the last two
columns and release them once verified. Other fixed structures accept an
explicit mapping of higher-tree edges to paired conditional histories.

**A3 conditioning.** Ordinary margins use the pretrained forecaster. In a
pair both the conditioning rank and every raw conditioning-set PIT have
their own channel. NPCC takes their logits, standardizes from observed
history and hides future scores in the encoder using zero placeholders.
The regressor receives each actual query at its corresponding step.
Weather predictors remain available across leads. This uses private
TS-ICL interfaces, so the version is pinned. Weights stay frozen.
The pair density averages both directions. The directional h-functions
used for sampling can disagree with that average. Check calibration and
sample quality independently. No Sinkhorn correction is applied.

## Run the application

Set `data_dir` to the verified MeteoSwiss files or use the application's
`fetch` stage. Use a small date window and a few draws for a first run.
The study config requests 500 draws per issue and lead for each arm.

```bash
cfg=configs/application_a3.toml
run=results/a3
uv run --no-sync npcc-application preflight --config "$cfg" --stations 0
for stage in margins copulas evaluate; do
  uv run --no-sync npcc-application "$stage" --config "$cfg" --stations 0 --out "$run" || break
done
```

The panel uses 00 UTC issues and scheduled lead hours. By default an
observation verifying exactly at issuance becomes available later.
Only verified observations, marginal PITs and replayed conditional ranks
enter subsequent histories. Use `--resume` on margins or copulas to reuse
completed blocks from the same configuration. The `a3-v2` block records
identify the stage or comparison arm. Start a fresh run directory for
results generated with the earlier pilot schema. Set `--min-free-gb`
on the copulas command to check disk space before each replay or arm block.

The three arms share TS-ICL margins and base uniforms. Independence and
a Gaussian copula fitted separately by lead provide comparisons. The
five-variable draws include derived dew point and water vapor mixing ratio.
Only the three measured variables contribute to the joint log score.
Under `tables/`, `sequence_margins.csv` gives marginal calibration and scores.
`sequence_scores_all.csv` gives arm scores by lead. `sequence_paired_all.csv`
gives A3 minus reference differences with date-block bootstrap intervals.
Negative differences favor A3 for the reported losses. Both files give
each station equal weight. The overall comparison averages the eight
paired differences per issue before resampling dates. The corresponding
`unshifted` files omit issues with disagreement between scheduled and
ensemble leads. They contain only column headers if no issues remain.

## What remains to validate

1. Compare both directional densities and check the marginal PITs of
   simulated draws by lead. The scoring and sampling formulas can disagree
   when the two conditional forecasts are inconsistent.
2. Compare the +24 h results with the scalar study on matching stations
   and issue dates. Compare copulas on shared margins first, then test
   the contribution of the marginal forecaster separately.
3. Measure runtime and memory at the configured 256 steps and 500 draws
   before launching the full panel. If repeated encoding dominates,
   test whether reusing the history encoding preserves quantiles and
   lead isolation across different queries.

To include the optional real-weight isolation test set
`NPCC_TSICL_CHECKPOINT` to the absolute checkpoint path when running
`make test` in the sequence environment.

## Pilot and runtime

For a small end-to-end check, set these entries in a copy of the configuration
and run the four stages above against a fresh output directory.

```toml
stations = [0]
warmup_start = 2020-12-23
train = [2020-12-25, 2020-12-31]
test = [2021-01-01, 2021-01-01]
context_length = 24
min_history = 8
batch_size = 4
block_size = 8
n_draws = 4
```

This pilot produced 24 score rows across three arms. On one CPU run the
margin block for eight origins took 11.0 s, the first-tree replay for six
origins took 6.3 s and the A3 block for one test origin took 9.2 s.
These times exclude model loading. The A3 block includes scoring, simulation
and writing the results. Each block records elapsed seconds in `block.json`.
Timing depends on hardware, context length, batch size and concurrent work.

Each simulated conditioning scenario still requires model evaluation.
The batch size bounds how many scenarios enter TS-ICL at once. Measure
runtime with the intended context and draw count before scaling to all
stations. Four draws and one test date only check the pipeline.

### GPU pilot

The same station and 24-step history were timed with TS-ICL 0.3.1 in FP32
on a GeForce RTX 2070 SUPER (8 GiB, Torch 2.9.1+cu130) and on the CPU
(Torch 2.9.1+cpu, three OpenMP threads). Each row covers all eight leads.
Simulation includes the inverse Rosenblatt transform and inverse margins
for the three measured variables. It excludes scoring and file output.

| Operation | CPU, batch 4 | GPU, batch 4 | GPU, batch 32 |
|---|---:|---:|---:|
| Margins and output for eight origins | 8.84 s | 0.516 s | 0.507 s |
| First-tree replay for six origins | 4.52 s | 0.321 s | 0.247 s |
| Copula log density for one origin | 2.28 s | 0.324 s | 0.309 s |
| Simulate 4 draws per lead | 4.96 s | 0.316 s | — |
| Simulate 32 draws per lead | 33.40 s | 2.029 s | 1.247 s |
| Simulate 500 draws per lead | — | — | 17.71 s |

The GPU timings use synchronized wall time and medians of three calls
except for 500 draws, where the two calls took 18.04 and 17.71 s.
CPU times use one call. Margins and simulations had a warm-up call.
Model loading is separate. Peak PyTorch allocation during simulation
was 396 MiB at batch 4 and 945 MiB at batch 32. The study configuration
uses a longer 256-step history, so its runtime and memory use need a
separate measurement.
