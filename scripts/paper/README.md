# Reproducing the paper's experiments

Every number, table and figure of the reframed paper comes from a committed
file under `summaries/<study>/`, written by `npcc-summary` from the finished
cells of an `npcc-study` (S1 to S5) or `npcc-application` (A1) run. The plan
those tables answer is npcc-paper's `paper/jcgs/experiments.md` (PR #8, at
02251c3), whose "Results the paper shows" fixes them before the results.

The earlier record (E1 to E13, the November application and their scripts)
is in git history: `git show bb9b686:scripts/paper/README.md`.

## How a study becomes its tables

1. **Cells.** `npcc-study --config configs/<study>.toml --out <OUT>` (or a
   part config, split by `--reps` and `--shard` between machines) writes one
   folder per cell under `<OUT>/cells/`, `DONE` last. A cell depends only on
   its config, the base seed (317) and the npcc commit, which every process
   appends to `<OUT>/provenance.jsonl`. Cell folders are not committed; the
   run's output directory and its commit regenerate them.
2. **Summary.** `npcc-summary <study> --in <OUT> [--in <OTHER PART>] --out
   summaries/<study> [--config <part config> ...] [--projections <file>]`
   reads the finished cells, never writing under an `--in` directory, and
   writes CSV tables. It runs on a CPU, on a partial set of cells as well:
   every entry has `units`, the replicates (S1, S2, S4, S5), series (S3) or
   stations (A1) it holds, and `--config` adds `progress.csv`, finished
   against configured replicates per cell. A cell found under two `--in`
   directories is the same cell and is read once.
3. **Commit** `summaries/<study>/` from the npcc commit that wrote it. Its
   `manifest.json` names the inputs, the configs, the number of cells and
   that commit (`npcc_commit`, with any uncommitted files); rerunning the
   same command at that commit on the same cells writes the same tables.

Conventions of every table: each entry is the mean over units, `se` their
standard deviation over the square root of `units`, differences between arms
are paired within a unit, and an entry pooled over cells averages each unit
first (`cells` counts what it pooled). The reference arm is the vine with
TabPFN (S1, S2, S4), the vine with TimesFM at L = 730 (S3) and the vine
mixture (A1). The gain over independence is KL(independence) - KL(arm). Arms
are named `chain`, `vine`, `independence`, or `vine-tll` for the TLL vine.
`metric` is `kl` (joint) or `copula_kl` (at the true transforms).

## Layout of `summaries/<study>/`

| file | what |
|---|---|
| `table_*.csv`, `figure_*.csv` | the plan's tables, and the data of its figures |
| `check_flags.csv` | the plan's stop rules that fired (empty: none) |
| `check_table.csv`, `check_units.csv`, `check_costs.csv` | what the rules read: KL per cell and per replicate, wall time and peak memory per cell |
| `cells.csv` | every finished cell, its wall time, peak GPU and resident memory and device |
| `progress.csv` | finished against configured replicates (with `--config`) |
| `manifest.json` | inputs, configs, cell count, npcc commit |

Baobab paths below: `R=/srv/beegfs/scratch/users/v/vattert/npcc-runs`. Run
`npcc-summary` with `uv run --no-sync` from a checkout of the commit to
record, on a CPU node.

## S1, conditional i.i.d. (main text, Section 3)

Cells: `$R/s1` (Baobab: TabICL, TabPFN at d = 20, TabPFN and Nori reps 5-9)
and text-analytics-vm2's `~/rx/npcc/results/s1` (TabPFN and Nori reps 0-4),
copied into `$R/s1/cells` as `$R/s1/README.txt` says under COLLECTING, or
given as a second `--in`.

```bash
npcc-summary s1 --in $R/s1 --out summaries/s1 \
  --config configs/study_s1_tabicl.toml --config configs/study_s1_d20.toml \
  --config configs/study_s1_tabpfn_nori.toml
```

- **Figure S1-a** (KL against n, DGP x d panels, backend x decomposition and
  independence): `figure_s1a.csv`, `metric = kl`, with `lo` and `hi` at
  2 SE. Its `copula_kl` rows are the supplement's copula version, and the
  whole file is the supplement's full table (every DGP x d x n x backend x
  arm, mean and SE).
- **Table S1-b** (chain - vine, paired): `table_s1b.csv`; the main text
  takes `n = 1000`, the supplement the other n; `copula_kl` rows for the
  supplement.
- **Table S1-c** (each arm - the reference, by backend x decomposition and
  d): `table_s1c.csv`, pooled over DGPs and n as `dgp = all`, per DGP
  (pooled over n) for the supplement; the gain over independence is
  `table_s1c_gain.csv`, pooled alike.
- **Margin KL by backend** (supplement): `s1_margin_kl.csv`, summed over
  the variables, per cell and as `dgp = all`. It is the independence arm's
  joint KL less its copula KL, so every cell has it.

## S2, unconditional (supplement)

```bash
npcc-summary s2 --in $R/s2 --out summaries/s2 \
  --config configs/study_s2_tabicl.toml --config configs/study_s2_tabpfn_nori.toml
```

- **Table S2**: `table_s2.csv`, joint and copula KL per arm (chain and vine
  per backend, `vine-tll` on each backend's transforms, independence) by
  DGP x n, with `diff_mean` and `diff_se` against the TLL vine on the same
  backend's transforms.

## S3, forecasting (main text, Section 3)

Cells: `$R/s3-d3-20261223` (d = 3) and the d = 5 part when it runs; the
quantile-grid study S3b (`configs/study_s3b.toml`, seeded as S3) as another
`--in`.

```bash
npcc-summary s3 --in $R/s3-d3-20261223 [--in <S3 d = 5>] [--in <S3b>] \
  --out summaries/s3 --config configs/study_s3.toml
```

- **Table S3-a**: `table_s3a.csv` (KL by backend x arm and d x L, with the
  gain over independence, `gain_*`, and the difference from TimesFM's vine
  at L = 730, `ref_*`) and `table_s3a_chain_vine.csv`.
- **Table S3-b** (margins by backend): `table_s3b_margins.csv`: the summed
  margin KL for every cell (`variable = sum`), the spread of the training
  transforms per variable (`pit_sd`), and, for cells that store them, the
  margin KL and the test-transform spread per variable (`margin_kl`,
  `test_pit_sd`). The per-variable columns enter the cells' `points` table
  from this commit on; the d = 3 cells launched on 2026-12-23 do not have
  them.
- **Table S3b** (quantile grid): `table_s3b_grid.csv`, each native-level
  subset less every native level, paired.
- **A1's backend** (supplement): `a1_backend.csv`, each backend's KL over
  the series (chain and vine mixtures, d and L averaged per series), its
  difference from the best with SE, its seconds per row, and the plan's
  rule applied (`chosen`).

## S4, ablations (supplement)

```bash
npcc-summary s4 --in <S4 PIT run> --in $R/s1 --in <S4 K = 10 run> \
  --out summaries/s4
```

The PIT ablation is named `s1`, so its `pit_folds = 5` cells are S1's own,
read from `$R/s1`.

- **Table S4-a**: `table_s4a.csv` (pit_folds 1 - 5, paired) and
  `table_s4a_pit_sd.csv` (spread of the training transforms; uniform:
  0.289).
- **Figure S4-b**: `figure_s4b.csv`, KL against the mixture size `k`, from
  every cell's stored members; the K = 10 slice adds k = 6 to 10.
- **Table S4-c** (simplified against non-simplified vine) is not produced:
  the runner has no simplified-vine arm yet.

## S5, cost (main text, Section 3)

```bash
npcc-summary s5 --in <S5 run on gpu053> --out summaries/s5 \
  --config configs/study_s5.toml
```

- **Figure S5**: `figure_s5.csv`, per backend, decomposition, d and n, the
  seconds of fitting (`fit`) and of the test evaluation (`eval`), the
  regressions fitted and the seconds per regression; `decomposition =
  margins` rows are the margins'. `device_name` names the GPU.

## A1, rolling weather forecasts (main text, Section 4)

```bash
npcc-summary a1 --in <A1 run, one per backend> --out summaries/a1
```

- **Table A1-a**: `table_a1a.csv`, per L, score and arm (vine and chain
  mixtures, their member 0, independence): the mean over station means
  (`joint_nll` on every test day; `energy`, `variogram` and the derived
  variables' `crps_*` on the scored days), with `diff_mean` and `diff_se`
  against the vine mixture, SE over the stations.
- **Figure A1-b**: `figure_a1b.csv`, per station and L, the log-score gain
  of the vine and chain mixtures over independence.
- **Supplement**: `a1_margins.csv` (per L and variable: CRPS, log score
  and the margins' test transforms in ten bins) and `a1_violations.csv`
  (share of draws breaking each physical check, Td > T among them).

## Earlier results kept here

- `summaries/qnorm_screen_2026-11-11/` (`pairs.csv`, `groups.csv`,
  `report.txt`, `COMMIT`): the screen of TabPFN's conditioning feature, run
  on 2026-11-11 by the November bivariate runner at a42716a, the tip of
  PR #49. `scripts/paper/README.md` at 524daf1 carries its run line, rule
  and verdict, and regenerates it (`scripts/paper/qnorm_screen/run.sh`,
  `report.py` and `configs/qnorm_screen.toml` at that commit). Verdict:
  keep u (identity); qnorm(u) gains overall (z = -10.43) but loses by more
  than 2 SE in the Frank family. It is the recorded reason for S1's and
  S2's `feature_transform = "identity"`.
