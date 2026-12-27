# Running the simulation study

`npcc-study` runs the paper's simulation study, from a TOML file in
`configs/`. Its code is `src/npcc/experiments/study/`. The module docstrings
of `config.py` (the grid) and `runner.py` (what a cell computes) are the
reference, and every key this page names is documented on `StudyConfig`.

## Install

```bash
# One PyTorch flavor (cpu, cu126, cu128, cu130, cu132), the experiment
# tooling, and TabICL and Nori:
uv sync --frozen --extra cu128 --extra experiments --extra backends
# The forecasting configs also need the forecasters (TS-ICL: Python >= 3.12):
uv sync --frozen --extra cu128 --extra experiments --extra tsicl \
  --extra timesfm --extra timestral
```

`--frozen` installs the committed `uv.lock` as it is. TabPFN needs a token,
as the README's *Setup* says. A missing token fails inside the first fit, not
at startup. The forecasters each read a local checkpoint, `model_path` in
`[study.backend_kwargs]` ([backends.md](backends.md)).

The study's tests are hermetic: a linear-Gaussian fake stands in for every
backend, and the CLI test writes every table. They need no token and no GPU:

```bash
uv run pytest tests/experiments/test_study_config.py \
  tests/experiments/test_study_runner.py \
  tests/experiments/test_study_forecasting.py
```

## One config

A study is a `[study]` table, with an optional `[run]` table that holds only
`device`. The axes are lists, swept as a product, and one point of the
product is a cell:

    setting x DGP x d x n x margin backend x pit_folds x replicate

A forecasting study sweeps the context length and the native levels in place
of `pit_folds`. Within a cell, the margins are fitted once. Every copula is
then fitted on the same out-of-fold transforms:

- each decomposition (`chain`, `vine`), as a mixture of `k_max` members;
- on each copula backend;
- and the independence copula.

A key the file leaves out takes the field's default; an unknown key is
refused. The smallest config is `configs/study_example.toml`:

```toml
[study]
name = "example"
settings = ["iid"]
d = [3]
n = [200]
reps = 1
backends = ["tabpfn-quantiles"]
k_max = 2
test_points = 1024

[[study.dgps]]
label = "vine"
kind = "vine"
```

| Config | What it is |
| --- | --- |
| `study_example.toml` | One tiny i.i.d. cell, every step of the runner. |
| `study_p0.toml` | The timing pilot: one cell per tabular backend and `d`. It sizes S1 and S5 and picks the test size. |
| `study_s1.toml` | The conditional i.i.d. study. |
| `study_s1_tabicl.toml`, `study_s1_d20.toml`, `study_s1_tabpfn_nori.toml` | S1 split by the GPU its cells need, each part holding S1's own cells: TabICL and `d = 20` on an 80 GB A100, TabPFN and Nori at `d <= 10` in 20 GB. `study_s1_d20_rep0.toml` is the `d = 20` pilot. |
| `study_s2.toml` | The unconditional check, with the TLL reference. |
| `study_s2_tabicl.toml`, `study_s2_tabpfn_nori.toml` | S2 split the same way: TabICL on an 80 GB A100, TabPFN and Nori in 24 GB. |
| `study_s3_smoke.toml`, `study_s3_d3.toml`, `study_s3.toml`, `study_s3b.toml` | Forecasting; see below. |
| `study_s4_k.toml`, `study_s4_pit.toml` | Slices of S1 under S1's seeds: `K` up to 10, and `pit_folds` 1 against 5. |
| `study_s5.toml` | Cost, one replicate, up to `d = 50`. |

## Launch

```bash
uv run npcc-study --config configs/study_s1.toml --out results/s1
# After an interruption, the same command with --resume:
uv run npcc-study --config configs/study_s1.toml --out results/s1 --resume
```

Each cell writes its rows to `<out>/cells/<key>/` as it finishes, with a
`DONE` marker written last. `--resume` reads the finished cells back, but
first it checks the study's signature against `<out>/manifest.json`. If the
signatures differ, it refuses: use a fresh `--out` or drop `--resume`.

The signature hashes what changes a cell's results, but not the axes: a
cell's key names its own axes, so growing an axis resumes on the cells
already finished. `batch_size`, `device` and the reference arm are left out
too, so they can change partway through a run. Seeds derive from the
study's name, or from `seed_name` when it is set. So two studies under one
name or one `seed_name` face the same truths and samples: S4 takes S1's name,
and S3b names S3 as its `seed_name`. Within that name, a DGP's seeds also
derive from its own key, so a DGP with other parameters draws other
truths. `seeds_from = { label = "vine", kind = "vine" }` in a
`[[study.dgps]]` table makes its cells draw with the named DGP's seeds
instead: `study_s4d.toml` draws S1's vine with constant dependence that
way, so its replicate r shares every draw of S1's but the pair copulas'
shapes.

The other flags:

- `--workers N` runs `N` cells at once in threads, which share one device.
- `--shard I/K` computes every `K`-th cell, from the `I`-th, and collects
  no tables. To use `K` processes (one per GPU, each with its own
  `CUDA_VISIBLE_DEVICES` or `--device`), run `K` of these with `--resume`.
  Then run the same command once more without `--shard`, still with
  `--resume`, to collect the tables.
- `--reps R` computes only replicates `R` (`5`, `0-4`, `0-2,7`) and, like
  `--shard`, collects no tables; `--shard` then splits those cells alone.
  It splits a study between machines by replicate. Their output
  directories do not see each other, so `--resume` cannot stop two of them
  computing one cell: give each replicate to one machine at a time. Copy
  the parts' `cells/` into one directory and run the full config there with
  `--resume` to collect the tables.
- `--list-cells` prints the cells the command would compute, after `--reps`
  and `--shard`, and computes nothing. Each line holds the cell's position,
  its replicate, its key and `done` or `pending` in `--out`. With `K`
  lines, `--reps R --shard I/K` computes the cell at position `I` alone,
  which is how a Slurm array runs one cell per task. A finished cell whose
  arms are pending reads `partial:<arms>`.
- `--skip-arms vine` (or `vine,svine`) computes each cell without that
  decomposition's arm. See [Adding an arm later](#adding-an-arm-later).
- `--add-arm vine` adds an arm to finished cells, and computes no others.
- `--device` overrides the config's.
- `--base-seed` (default 317) is the seed every cell derives its seeds from.
- `--format csv|parquet` (default parquet) sets the table format.
- `--gpu-mem-fraction` caps this process's share of VRAM.

The inference chunk is `batch_size` in `[study]`. Left out, it is the
backend's default, else 400 rows on CPU and 2000 on CUDA. TabPFN refuses more
than 1000 training rows on a CPU unless `TABPFN_ALLOW_CPU_LARGE_DATASET=1` is
set.

## Outputs

Under `--out`:

| Path | Contents |
| --- | --- |
| `cells.*` | One row per cell: its axes, seeds and DGP. |
| `pits.*` | One row per cell and variable: the spread of the training transforms the copulas are fitted on. |
| `members.*` | One row per mixture member: its order or vine structure. |
| `scores.*` | One row per arm, mixture size `k`, metric (`kl`, `copula_kl`) and test size: the mean over the test points and its standard error. |
| `timing.*` | One row per timed step, with the device and peak memory. |
| `arms.*` | One row per arm: `done` or `pending`, its training and settings, and the commit, device and time it was fitted with. |
| `scores_summary.*` | Each arm over replicates, and its paired difference from `[study.reference]`. |
| `timing_summary.*` | Each step's seconds per cell, over replicates. |
| `prefix_summary.*` | With `test_prefixes`: every two arms' paired differences on the nested test sizes. |
| `cells/<key>/` | The cell's own rows, its `points` and `pointwise` tables (one row per test point), `copula_data.npz` (what an arm added later is fitted on) and `DONE`. |
| `pending_arms.*` | Written when any cell holds an arm pending: how many replicates wait for each arm. |
| `config.json` | The resolved configuration and the run's options. |
| `manifest.json` | The resume signature. |
| `provenance.jsonl` | Per launch: the options, the commit, and the uncommitted files. |

The timed steps are:

- `data`, `test_points` and `truth_eval`;
- `margin_fit`, `copula_data` and `margin_eval`;
- `structure`, `copula_fit`, `copula_eval` and `copula_eval_true`;
- `sample`, with `sample_draws`, and `score`.

So P0's timing table sizes a grid before it runs. A concurrent job on the
same machine distorts those times.

## Adding an arm later

A cell can be finished without one of its arms, and the arm can be added
later to the same cell, on the same margins.

```bash
# Margins, chain, independence (and TLL where configured); the vine pending:
uv run npcc-study --config C --out O --resume --skip-arms vine
# Later: fit the vine on every finished cell that lacks it.
uv run npcc-study --config C --out O --add-arm vine
# Collect the tables.
uv run npcc-study --config C --out O --resume
```

- **What a skipped cell holds.** It is finished: its `DONE` marker is
  written, and its other arms are those a run without the skip fits. Its
  `arms` table records the skipped arm as `pending`. Its
  `copula_data.npz` holds everything an added arm needs:
  - the margins' out-of-fold transforms of the training rows, in float64,
    exactly as the chain received them;
  - the covariates;
  - the test points' transforms and margin log-densities;
  - each margin's fold assignment;
  - the global random state the margins left.
- **How an arm is added.** `--add-arm` fits the arm on that stored data,
  with the members `member_seed` draws, starting from that random state. It
  refits no margin; on a GPU, a refit would not reproduce the margins. It
  draws the truth and the test design again from the cell's seeds, and
  writes the arm's rows where a full run puts them. Every arm starts from
  the margins' random state, in a full run too, so an added arm is the one
  a full run fits.
- **Resume.** A `--resume` without `--skip-arms` first adds every pending
  arm this way, then computes the unfinished cells. A `--resume` with it
  leaves pending arms pending. A finished cell is never computed again.
  An interrupted `--add-arm` leaves the arm pending, and running the same
  command again replaces its rows.
- **Another training.** `--add-arm vine:<training>` adds a variant beside
  the study's vine, from the same stored data and random state. A training
  is a named entry of `npcc.experiments.study.runner.TRAININGS`: the copula
  controls it overrides. The variant is labeled `vine-<training>` in every
  table. Its settings are hashed into the arm's `arm_key`, not into the
  study's signature. To add only the variant to a cell whose vine is
  pending, pass `--skip-arms vine` as well.
- **Without covariates.** `--add-arm chain:noz` adds `chain-noz`, the
  chain with the cell's covariates left out of its factors, fitted and
  evaluated without them. The margins still condition on them, and the
  arm draws the chain's orders from the chain's seed, so `chain-noz` less
  `chain` is the covariates' effect on the copula alone. The training `noz`
  overrides no copula setting. It is refused for `recal`, whose factors
  condition on nothing else, and in a forecasting cell, whose window
  columns ride with the covariates.
- **A study's own training and outputs.** `trainings = { vine = "folds10" }`
  (or a table by `d`, `{ default = "folds10", 20 = "folds20" }`) fits the
  vine with that training in the run itself, labeled `vine-folds10`, in
  place of the study's vine. `outputs = { vine = ["onedir"] }` also writes
  the vine's one-direction density, `vine-folds10-onedir`, from the
  evaluation that scores the vine: no second fit, and no timing rows of
  its own. A vine skipped with `--skip-arms vine` is pending with its
  outputs, and a resume adds them from one fit, as `--add-arm
  vine:folds10 --add-arm vine:folds10:onedir` would. Both keys enter the
  study's signature. `configs/study_s5.toml` uses both.
- **A cell without stored margins.** A cell computed before arms could be
  added holds no `copula_data.npz`, and `--add-arm` refuses before fitting
  anything when one would get an arm. `--add-arm ... --refit-margins` fits
  such a cell's margins again from its seeds and adds the arm on the refit.
  On a GPU a refit does not reproduce the margins, so it is checked: the
  cell's `margin_refit` table holds each test point's stored and refitted
  margin log densities, and the cell is refused when the summed margin KL
  moves by more than 0.005. The `arms` table's `margins` column says
  `fitted`, `stored` or `refit`; a refit arm's joint scores are on the
  refitted margins, so compare it with the other arms on the copula alone.
- **Recalibrated independence.** `--add-arm recal` adds the arm
  `recal`: one member of `d` regressions, each of one variable's transform
  on the covariates alone, with the chain's copula controls. Its log density
  is the sum of theirs, so it is the independence copula after each margin
  is recalibrated on the covariates. A study adds it this way without naming
  it in `decompositions`. To add it to cells computed without the chain and
  the vine, keep both pending with `--skip-arms chain,vine`.
- **Summaries.** A pending arm enters no paired difference:
  - `scores_summary` counts, in `ref_pending`, the replicates whose
    reference arm is pending;
  - `npcc-summary` lists every pending arm in `pending_arms.csv`, and
    counts partial cells in `progress.csv`.

  An arm of another training is read only when asked for with `--arm
  vine-<training>`.
- **Commit.** In a source tree copied out of git, export `NPCC_COMMIT` so
  that each arm records the commit it was fitted with.

## Unconditional cells

A tabular learner drops a constant feature and cannot be fitted on none. So
an unconditional study with ICL backends must set `noise_feature_seed`, the
seed of the auxiliary `N(0, 1)` feature each margin is fitted on. A study
without unconditional ICL margins must leave it out. Each DGP fixes its covariate through
`unconditional_params`, as `study_s2.toml` does with `fixed_x`.
`references = ["tll"]` adds an arm to every unconditional cell: a TLL vine from
pyvinecopulib (Dissmann's structure, TLL pairs), fitted on the out-of-fold
transforms the chain and vine are fitted on. It shares the cell's margins, so
its joint score differs from theirs in the copula alone. Its rows read
`decomposition = "vine"` and `copula_backend = "tll"`, and `[study.reference]`
can name it with `copula_backend = "tll"`.

## Forecasting cells

`settings = ["forecasting"]` runs alone, on the series DGP `seasonal`, and
`pit_folds` stays at its default: every pseudo-observation is prequential. The
series' first `n` steps train and its last `test_steps` are scored one step
ahead, from one fit, with no refit per origin. The forecasters serve only
this setting, and the tabular backends only the other two.

```toml
[study.forecasting]
context_lengths = [365, 730]   # an axis, each >= 2
test_steps = 365
history = "pit"                # or "pit+original"
native_levels = ["native"]     # an axis
```

`history = "pit+original"` adds the series on its original scale as past-only
covariates. `native_levels` reads every regression from a subset of the
backend's native quantile levels. The presets are `"native"` (all of them),
`"timestral21"` and `"timesfm9"`. An explicit list of levels also works, and
each level must be one of the backend's own.

Run `study_s3_smoke.toml` first; it checks the pipeline in minutes on a GPU.
`study_s3_d3.toml` is S3's `d = 3` part under S3's name, so `study_s3.toml`
resumes on its cells in the same `--out`. Both compare every arm with
TimesFM's vine at `L = 730`. `study_s3b.toml` reads TS-ICL out at the coarser
grids, under S3's seeds.

A cell's key also carries a digest of the truth it draws, so a resumed run
never reads back a cell drawn before a DGP default changed, as S3's
dependence did. It computes that cell afresh, under a new key.
