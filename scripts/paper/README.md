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
   against configured replicates per cell. An input may carry a label,
   `--in LABEL=DIR`, so runs that reuse another's keys under other settings
   (S4's reruns of S1's cells) take labels of their own. A key finished in
   two directories of one label is refused unless `--supersede OLD=NEW`
   names the pair: then it is read from `NEW` alone, `OLD`'s other cells
   are still read, and `manifest.json` lists every copy left unread under
   `superseded`. Input order never decides between two copies.
   `--adopt [PART:][D=]LABEL` reads a training of the vine (or svine) as
   the vine itself, by d and part, and refuses a cell holding the vine
   without it (`adoption_refused.csv`). The S1, S2, S4 and S5 commands
   below are run as written, by `tests/experiments/test_summary_readme.py`,
   on stub cells holding the arms their prepared jobs leave; change one and
   that test reads the new one.
   The stop rules are in `check_*.csv`. Rule 5 projects a cell's wall time
   from the other cells on its device with its backend and d, by a line in
   n, and falls back to `--projections` when the device has fewer than two;
   `check_costs.csv` names the source. Cells whose wall time is not theirs
   are listed with the reason in `TIMING_EXCLUSIONS`
   (`npcc.experiments.summary.sanity`): their scores stand, their time is
   neither checked nor a reference.
3. **Commit** `summaries/<study>/` from the npcc commit that wrote it. Its
   `manifest.json` names the inputs, the configs, the number of cells and
   that commit (`npcc_commit`, with any uncommitted files); rerunning the
   same command at that commit on the same cells writes the same tables.

Conventions of every table: each entry is the mean over units, `se` their
standard deviation over the square root of `units`, differences between arms
are paired within a unit, and an entry pooled over cells averages each unit
first (`cells` counts what it pooled). The reference arm is the
one-direction vine with TabPFN (S1), the averaged vine with TabPFN (S2,
S4), the one-direction vine with TimesFM at L = 730 (S3) and the vine
mixture (A1), as `REFERENCES` in `npcc.experiments.summary.simulation`
fixes them; a table that names its own comparison uses that one instead,
such as S2's TLL vine. The gain over independence is KL(independence) - KL(arm). Arms
are named `chain`, `vine`, `independence`, or `vine-tll` for the TLL vine.
`metric` is `kl` (joint) or `copula_kl` (at the true transforms).

**Mass.** A vine member is not normalized for d >= 3, so its KL is
understated by the log of its mass. `mass.csv` (per replicate:
`mass_units.csv`) gives every arm's and member's mass, the mean of c_hat / c
at the true transforms of the test points, plain (`mean`) and with the
cell's chain, whose ratio has mean one, as control variate (`mean_cv`). A
replicate's mass is kept if the ESS of its ratios is at least 10% of the
test points, and an entry is reported if at least 80% of its replicates are
kept (E12's rule). A replicate below the ESS rule has no mass: its row in
`mass_units.csv` is `nan` with `estimable = False`, never a number. The
plain mean is skewed low on a design of 2^13 points (a few points carry
much of it), and its test-point SE understates the spread over designs, so
no plain test-point SE is reported; `mass_side.csv` sets each cell's chain
mass, whose true value is one, beside the vine's plain and control-variate
masses and the independence copula's, also exactly one. Every chain - vine table comes raw and mass-corrected,
KL + log(mass) within each replicate before averaging, with either estimate
(`*_mass_corrected.csv`, `*_mass_cv_corrected.csv`). The plain version
corrects both arms by their own plain masses, on the replicates where both
pass the ESS rule: the two estimates share their sampling error, which
cancels in the difference, so plain is given for chain - vine alone. The
control-variate version uses the chain's mean, so a replicate enters it
only where the chain passes the ESS rule, and the vine only where it passes
too; it leaves the chain, recal and the independence copula as scored,
their mass being one. `mass_reporting.csv` gives both counts per arm
(`<arm>_estimable`, `<arm>_cv_estimable`: for the vine, the replicates
where the chain and the vine pass) and whether each is reported. The
per-arm tables (`figure_s1a.csv`, `table_s3a.csv`) carry each arm's
control-variate-corrected KL beside its raw one (`cv_units`, `cv_mean`,
`cv_se`), withheld where fewer than 80% of the entry's `units` have it.

## Layout of `summaries/<study>/`

| file | what |
|---|---|
| `table_*.csv`, `figure_*.csv` | the plan's tables, and the data of its figures |
| `check_flags.csv` | the plan's stop rules that fired (empty: none) |
| `check_table.csv`, `check_units.csv`, `check_costs.csv` | what the rules read: KL per cell and per replicate, wall time and peak memory per cell |
| `cells.csv` | every finished cell, its wall time, peak GPU and resident memory and device |
| `progress.csv` | finished against configured replicates (with `--config`) |
| `cell_commits.csv` | per part x backend x d x n, the commits that computed the cells read (`source = cell`) and that added arms to them (`added`), with cell counts and arm labels, from the cells' `arms` tables |
| `manifest.json` | inputs, configs, cell count, npcc commit of the summary, and `commits`: `cell_commits.csv` per part x backend x d x n |

Baobab paths below: `R=/srv/beegfs/scratch/users/v/vattert/npcc-runs`. Run
`npcc-summary` with `uv run --no-sync` from a checkout of the commit to
record, on a CPU node.

## S1, conditional i.i.d. (main text, Section 3)

Cells, in six directories; five of them hold keys another one holds too,
so each such pair is named by a `--supersede`:

| directory | what it holds | superseded by |
|---|---|---|
| `$R/s1` | Baobab: TabICL, TabPFN at d = 20, TabPFN and Nori reps 5-9 | `$R/s1-folds10-rerun`, `$R/s1-rebuild-samecard` |
| `$R/s1-folds10-rerun` | Baobab's cells first computed on an older source, rerun whole under the release's code (the d = 20 reruns too) | |
| `$R/s1-vm2` | a copy of text-analytics-vm2's `~/rx/npcc/results/s1`: TabPFN and Nori reps 0-4 | `$R/s1-vm2moved-nori-d10`, `$R/s1-vm2-folds10-rerun` |
| `$R/s1-vm2moved-nori-d10` | the 45 Nori cells at d = 10 (reps 3-4: 18, reps 0-2: 27) whose chain vm2 computed, copied here with their vine added on Baobab; vm2's copies hold no `vine-folds10` | |
| `$R/s1-vm2-folds10-rerun` | a copy of vm2's `~/rx/npcc/results/s1-folds10-rerun`: vm2's old-source cells, rerun whole | |
| `$R/s1-rebuild-samecard` | copies of `$R/s1`'s two cells at mixture, d = 10, n = 1000, rep 5 (TabPFN, Nori) whose refit failed its rebuild check on an A100, rebuilt on the card type of the stored vine (TabPFN: RTX 3090, job 15423643, equal to the stored vine at every point) | |

A superseded copy stays on disk and is listed in `manifest.json`; the rerun
is read in its place, never beside it. So the same-card rebuild's
one-direction and refit-averaged vines are the ones read for its cells,
never the A100's failed ones; its Nori copy holds neither until its
rebuild (job 15424454) has run, and its rep 5 is then missing from the
one-direction tables rather than counted as `refit_failed`. vm2's two directories reach Baobab
through the hub, which can pull from vm2 and push to Baobab (an upload to
vm2 stalls, so nothing is sent there), once vm2's last add (the
one-direction vine, `s1-vm2-onedir`) and its reruns have finished:

```text
M=~/Dropbox/thibault/npcc-runs-mirror/vm2-s1
rsync -a text-analytics-vm2:rx/npcc/results/s1/ $M/s1/
rsync -a text-analytics-vm2:rx/npcc/results/s1-folds10-rerun/ $M/s1-folds10-rerun/
rsync -a $M/s1/ baobab:$R/s1-vm2/
rsync -a $M/s1-folds10-rerun/ baobab:$R/s1-vm2-folds10-rerun/
```

Each target holds vm2's cells alone, so a repeat copy after a late add
updates the cell's `arms` table and overwrites nothing of Baobab's. The
summary reads no `*.npz`, which may be left behind (`--exclude '*.npz'`).

TabICL's cells at d = 10 come from two commits of one signature: ae70f98
(n = 1000, on 80 GB cards) and d5d48f8 (n = 500 and 2000, on 24 GB cards,
with every regressor sharing one network); their values agree up to
TabICL's free-memory batching. The summary reads cells by key and refuses
no mix of commits; `cell_commits.csv` and the manifest's `commits` list,
per backend x d x n, which commit computed the cells and which added arms.

The vine is one series across d, with the training adopted at each d:
10 folds for the h-functions at d <= 10 (`vine-folds10`), 20 at d = 20
(`vine-folds20`), the margins at 5 throughout. `--adopt` reads each as
`vine` at its d and leaves out the study's own 5-fold vine there; a cell
without its adopted arm is left out of every table and listed in
`adoption_refused.csv` (an add still to run, or a failed one), never read
with another training. Every table with a `d` column carries
`vine_training`, and `manifest.json` the map:

```bash
npcc-summary s1 --in $R/s1 --in $R/s1-folds10-rerun --in $R/s1-vm2 \
  --in $R/s1-vm2moved-nori-d10 --in $R/s1-vm2-folds10-rerun \
  --in $R/s1-rebuild-samecard \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1=$R/s1-rebuild-samecard \
  --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun \
  --adopt vine-folds10 --adopt 20=vine-folds20 \
  --arm vine-folds10-onedir --arm vine-folds20-onedir \
  --arm vine-folds10-refit --arm vine-folds20-refit --out summaries/s1 \
  --config configs/study_s1_tabicl.toml --config configs/study_s1_d20.toml \
  --config configs/study_s1_tabpfn_nori.toml
```

**With the constant copulas.** The constant pass
(`scripts/paper/constant_copulas/baobab.sbatch`) writes a copy of every
cell it covers, its constant rows merged in, under a folder of its own:
`$R/constant-20261226/s1` for Baobab's cells at d <= 10 (job 15430971,
from 102ec49, the corrected evaluation; its package is
`$R/constant-20261226-package`), and `$R/constant-20261226-s1vm2` for
the first 55 of vm2's cells (vm2's pass from 102ec49, a copy of vm2's
`~/rx/npcc/results/constant-20261226-vm2`). The d = 20 job and vm2's
other cells will each get a later folder of their own. Each such folder
joins the command above with `--constant C` and `--arm constant`: only
the copies' constant rows are read, beside the cell the `--in` folders
give, so an arm added to a cell after its copy was made (a one-direction
vine from a later refit) is still read. A copy whose chain or
independence scores differ from the cell's was made from other margins
(a cell rerun whole since) and is not read, with a warning;
`constant_overlays.csv` lists every copy with its `status` (`read`,
`stale`, or `unheld`, a copy of a cell no `--in` folder holds, such as
vm2's while vm2's own copies are not on Baobab). The same-card rebuild's
own pass (see *Constant copulas*) is one more `--constant`, named by a
`--supersede` pair as read in place of the main pass's copy of its cell:
TabPFN's in `$R/constant-samecard-20261226-tabpfn/s1` (job 15431105,
from 102ec49); Nori's, still to run, joins the same way. A superseded
`--in` copy that holds an asked-for arm the copy read lacks is listed in
`hidden_arms.csv`, with a warning. The command reads S2's summary
(`--s2-summary`, written first by S2's command with the constant
copulas) for Table S1-d's control:

```bash
npcc-summary s1 --in $R/s1 --in $R/s1-folds10-rerun --in $R/s1-vm2 \
  --in $R/s1-vm2moved-nori-d10 --in $R/s1-vm2-folds10-rerun \
  --in $R/s1-rebuild-samecard \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1=$R/s1-rebuild-samecard \
  --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun \
  --constant $R/constant-20261226/s1 --constant $R/constant-20261226-s1vm2 \
  --constant $R/constant-samecard-20261226-tabpfn/s1 \
  --supersede $R/constant-20261226/s1=$R/constant-samecard-20261226-tabpfn/s1 \
  --adopt vine-folds10 --adopt 20=vine-folds20 \
  --arm vine-folds10-onedir --arm vine-folds20-onedir \
  --arm vine-folds10-refit --arm vine-folds20-refit --arm constant \
  --s2-summary summaries/s2 --out summaries/s1 \
  --config configs/study_s1_tabicl.toml --config configs/study_s1_d20.toml \
  --config configs/study_s1_tabpfn_nori.toml
```

**Committed:** `summaries/s1_2026-12-27/`, the command above with two
more constant folders, `$R/constant-20261226-s1vm2-b` and
`$R/constant-samecard-20261227-nori/s1` (the latter superseding
`$R/constant-20261226/s1` as TabPFN's does), with `--s2-summary` reading
`summaries/s2_2026-12-27`, run read-only on Baobab (`shared-cpu`, job
15440995) from 5e742ce; its `COMMIT` gives the exact command, the inputs
and their signatures, the constant folders with the cells read from each,
and the supersedes. `check_units.csv` and `mass_units.csv` are left out
and stay in `$R/summaries-5e742ce-20261227/s1/`. Its d = 20 rows are
partial, since the d = 20 runs are unfinished, and are not to be read.
The final summary, `summaries/s1_2026-12-31/` (below), replaces this folder and
`summaries/s2_2026-12-27/`: read it instead. The replaced folders are removed
(`git rm`) once the paper no longer names them. The `vine-folds10-refit` arm, at
1 unit in the rebuilt cells, is a rebuild check, not a result.

**Committed, final:** `summaries/s1_2026-12-31/`, from a245904 (#169; Baobab, job
15489380). **This is the folder to read and to cite for S1.** It is the summary of
`s1_2026-12-30` made again with the last 45 vines of Nori (d = 5, replicates 0-4;
text-analytics-vm2, `$R/s1-nori-orders-vm2-5499f38`), each of which equals the
stored one at every test point. Its `COMMIT` gives the command, the inputs and the
checks; `check_units.csv` and `mass_units.csv` stay in
`$R/summaries-a245904-20261231/s1/`. It replaces the four S1 folders described
below (`s1_2026-12-27`, `s1_2026-12-29`, `s1_test_points_2026-12-29`,
`s1_2026-12-30`); its files have the names of `s1_2026-12-30`.

- **Units.** Ten at d = 5 and 10; five (replicates 5-9) at d = 20, TabPFN alone.
  Nori's vine averaged over the orders is not computed at d = 10, by decision
  (cost), and no other vine is read in its place.
- **What differs from `s1_2026-12-30`:** Nori's rows at d = 5 that read the vine
  averaged over the orders, and the lists of cells. Its chain less that vine, over
  ten replicates:

  | process | n | joint, mean (SE) | copula, mean (SE) |
  |---|---|---|---|
  | `mixture` | 500 | -0.0071 (0.0056)\* | -0.0296 (0.0035) |
  | `mixture` | 1000 | -0.0043 (0.0054)\* | -0.0226 (0.0030) |
  | `mixture` | 2000 | -0.0055 (0.0045)\* | -0.0244 (0.0039) |
  | `nsvine` | 500 | -0.0046 (0.0054)\* | -0.0166 (0.0036) |
  | `nsvine` | 1000 | -0.0046 (0.0037)\* | -0.0107 (0.0040) |
  | `nsvine` | 2000 | -0.0005 (0.0029)\* | -0.0087 (0.0036) |
  | `vine` | 500 | -0.0032 (0.0063)\* | -0.0154 (0.0049) |
  | `vine` | 1000 | -0.0041 (0.0044)\* | -0.0082 (0.0025) |
  | `vine` | 2000 | -0.0008 (0.0040)\* | -0.0067 (0.0024) |

  \* not clear.
- **The chain less the paper's vine** (`chain_vine.csv`), over 54 entries: in the
  joint score 35 are clear, all negative, and 19 are not; in the copula score 48 are
  clear, all negative, and 6 are not. Without the clipped points (joint score) 36
  are clear, all negative: the entry gained is `vine`, d = 5, n = 500, TabPFN.
- **On fewer test points** (`table_s1_test_points.csv`, 810 entries): 6 verdicts
  change on 2,048 points and 3 on 4,096, and none changes sign. See the
  description of the two tables below.

**Committed, with the vine averaged over its orders and d = 20:**
`summaries/s1_2026-12-29/`, run read-only on Baobab (`shared-cpu`, job
15459942) from 3d26161 (#169). It is the command above with
`--paper-vine orders` and the arms of that vine, d = 20 on replicates 5-9
(`--reps 20=5-9`) with its constant copulas (`$R/constant-20261227-d20/s1`),
the vines refitted for that density (`--added`, 418 cells; 75 of them named by
`--accept-refit`, see "CPUs per run, and exact refits"), the three cells of
`$R/s1-recal-fill-20261227`, and `summaries/s2_2026-12-29` as `--s2-summary`.
Its `COMMIT` gives the exact command, the inputs and the checks;
`check_units.csv` and `mass_units.csv` stay in
`$R/summaries-3d26161-20261229/s1/`. The vine the paper reads is
`vine-folds10-orders` at d = 5 and 10 and `vine-folds20-orders` at d = 20.

- **Units.** Ten at d = 5 and 10; five at d = 20, TabPFN alone, where `clear`
  (the 95% t interval leaves zero out) asks for 2.78 SE.
- **Nori, missing in this folder:** the vine averaged over the orders at d = 5,
  replicates 0-4, 45 cells (three processes, three n), read in `s1_2026-12-31`.
  Its d = 5 rows of that vine rest on replicates 5-9 here: do not cite them.
  `chain_vine.csv`, `chain_vine_densities.csv`,
  `table_s1b_paper_vine.csv` and `table_s1b_s2.csv` show their units and no mean;
  the other files show a mean over five units.
- **Nori, not computed, by decision:** that vine at d = 10, at every n, because
  of its cost. No row shows it there, and none will: `table_s1_vines.csv` says
  `no cell holds it`, and no other vine is read in its place. Nori's
  one-direction vine and stored averaged vine are there for all 90 cells at
  d = 10, under their own labels. In `table_s1c.csv` and `table_s1c_n.csv`,
  `reference = orders` is TabPFN's vine, the reference of every learner.
  `paper_vine_missing.csv` lists the 45 and the 90 cells.
- **What Nori's 45 cells change** (`s1_2026-12-31`): its d = 5 rows alone, those of
  the vine averaged over the orders. Those of the one-direction vine, read from the
  same refits, stay the same but for the last digit of a few standard errors:

  | file | Nori's rows at d = 5 that change |
  |---|---|
  | `chain_vine.csv`, `table_s1b_paper_vine.csv`, `table_s1b_paper_vine_averaged.csv`, `table_s1b_s2.csv`, `table_s1_paper_vine_averaged_cv.csv`, `table_s1_paper_vine_averaged_cv_pooled.csv` | all |
  | `chain_vine_densities.csv` | all (both vines) |
  | `table_s1d.csv`, `table_s1d_s2.csv` | `versus = orders` (`s1_versus` in the second) |
  | `figure_s1a.csv`, `check_table.csv`, `mass.csv`, `s1_copula_per_term.csv`, `table_s1c.csv`, `table_s1c_n.csv`, `table_s1c_gain.csv` | the arms `vine-folds10-orders`, `vine-folds10-onedir` and, in `check_table.csv`, `vine-folds10-refit` |
  | `table_s1_vines.csv` | all: each version is set against the paper's vine |
  | `table_s4b_s1.csv` | the arm `vine-folds10-orders` |
  | `mass_reporting.csv`, `mass_side.csv` | the columns of these arms |
  | `table_s1_unclipped.csv` | the same rows as in the tables it repeats |
  | `added_arms.csv`, `cell_commits.csv`, `paper_vine_missing.csv`, `manifest.json` | the lists of cells |
  | `cells.csv`, `check_costs.csv` | `added_seconds` |

  No row of TabPFN or TabICL, of Nori at d = 10, or of a chain, a constant copula
  or the independence copula on its own changes.
- **File names.** The code names each file for the vine it reads:

  | `s1_2026-12-27` | `s1_2026-12-29` |
  |---|---|
  | `table_s1b.csv`, `table_s1b_mass_corrected.csv`, `table_s1b_mass_cv_corrected.csv` | `table_s1b_stored_vine.csv`, `..._mass_corrected.csv`, `..._mass_cv_corrected.csv`: the chain less the averaged vine the runs stored |
  | `table_s1b_onedir.csv` | `table_s1b_paper_vine.csv`: the chain less the paper's vine |
  | `table_s1b_onedir_vine.csv` | `table_s1b_paper_vine_averaged.csv` |
  | `table_s1_onedir_cv.csv`, `table_s1_onedir_cv_pooled.csv` | `table_s1_paper_vine_averaged_cv.csv`, `..._pooled.csv` |
  | none | `chain_vine.csv`, `chain_vine_densities.csv`: the chain less the paper's vine, and less each vine density; `table_s1b_s2.csv`, the first beside S2's; `table_s1_vines.csv`, every vine and the chain side by side; `table_s1c_n.csv`, Table S1-c by n; `table_s4b_s1.csv`, the KL by number of members; `table_s1_cpu_rule.csv` |

- **Against `s1_2026-12-27`**, at d = 5 and 10 (its d = 20 rows were partial):
  every number that reads neither the vine averaged over the orders nor what
  follows is the same, to 4e-16. What differs: the one-direction vine, now read
  from the refits, most of them on another card type (its means in
  `figure_s1a.csv` move by at most 0.0013); the recalibration arm (`recal`) of
  TabPFN at d = 5, n = 1000, on ten units, there eight (`mixture`) and nine
  (`vine`); Table S1-c's reference; and the rows of the refit arm, which the
  per-arm tables no longer hold.
- **The d = 20 vines fitted with 3 CPUs** (`table_s1_cpu_rule.csv`): one verdict
  of 144 changes, that of the constant Gaussian copula less the paper's vine on
  `mixture` at n = 500, joint score. See the end of "CPUs per run, and exact
  refits".

**Committed, with the two refits of the CPU rule:** `summaries/s1_2026-12-30/`,
the summary of `s1_2026-12-29` made again from a0a5247 (#169; Baobab, job
15462834) with the d = 20 vines of `mixture`, n = 500, replicates 7 and 8 fitted
with 2 CPUs. It holds the tables of `s1_2026-12-29` and
`s1_test_points_2026-12-29`; what is said of them above and below, Nori's rows
included, holds for it. `s1_2026-12-31` replaces all three.

- **What differs from `s1_2026-12-29`:** the entry `mixture`, d = 20, n = 500
  (TabPFN) wherever a vine is read, and the d = 20 rows pooled over it (`dgp =
  mixture` or `all`) in `table_s1_vines.csv`, `table_s1c.csv`,
  `table_s1c_n.csv`, `table_s1c_gain.csv` and `table_s1_unclipped.csv`. The
  means of `chain_vine.csv` and `table_s1d.csv` move by at most 0.0008, and no
  verdict changes in any table.
- `cpu_refits.csv`: refit less stored, for each cell, vine and score.

**Committed, on fewer test points:** `summaries/s1_test_points_2026-12-29/`,
two tables that `npcc-summary s1` writes from a0a5247 (#169), run read-only on
Baobab (`shared-cpu`, job 15460951) with the command of `s1_2026-12-29`. They
say how much the verdicts depend on the number of test points. The final folder,
`s1_2026-12-31`, holds both tables with Nori's vine at d = 5; the numbers below are
its own.

- **Designs.** Every cell stores its scores on its 8,192 test points and on the
  first 2,048 and 4,096 of them. The points are one scrambled Sobol sequence, so
  the three designs are nested: the smaller ones are part of the larger.
- **Comparisons**, in the joint and in the copula score: the chain less the
  paper's vine (`chain_vine.csv`), and each constant copula (`constant-vine`,
  `constant-gaussian`, `constant-tll-vine`) less the chain and less the paper's
  vine (`table_s1d.csv`). All are densities read as scored, so no corrected
  score enters. The averaged vine renormalized by its mass (`averaged_cv`) is
  left out: its mass is stored on the 8,192 points alone.
- `table_s1_test_points.csv`: one row per `arm` less `versus`, `metric`,
  `n_test` and `d` (`all`: every d); `arm = constant` takes the three constant
  copulas together. `entries` counts the entries (process, d, n, learner) and
  `left_out` those that lack a replicate; `full_clear`, those clear on the 8,192
  points; `changes`, those whose verdict (clear and positive, clear and
  negative, not clear) is another on fewer points, in three parts: `lost`,
  `gained` and `flipped`. `largest_shift_se` is the largest change of an entry's
  mean, in standard errors of the 8,192 points' entry, which `largest_*` names.
- `table_s1_test_points_entries.csv`: the entries behind it. The `full_*` columns
  equal `chain_vine.csv` and `table_s1d.csv` of the same folder to the last digit.
- **Nori** has no vine averaged over the orders at d = 10, so the comparisons with
  the paper's vine have 54 entries per arm and score, those with the chain 63.
  `s1_test_points_2026-12-29` leaves out its 9 entries at d = 5 too.
- **What they give.** Of 810 entries, 6 verdicts change on 2,048 points and 3 on
  4,096, and none changes sign. All are near the threshold on the 8,192 points:

  | entry | score | on 8,192 | on 4,096 | on 2,048 |
  |---|---|---|---|---|
  | chain less vine, `vine`, d = 5, n = 500, TabPFN | joint | not clear | negative | negative |
  | chain less vine, `vine`, d = 5, n = 2000, TabICL | copula | negative | not clear | not clear |
  | chain less vine, `vine`, d = 5, n = 2000, Nori | copula | negative | negative | not clear |
  | chain less vine, `nsvine`, d = 5, n = 2000, Nori | copula | negative | negative | not clear |
  | chain less vine, `nsvine`, d = 10, n = 1000, TabICL | joint | negative | not clear | not clear |
  | `constant-vine` less vine, `mixture`, d = 20, n = 2000, TabPFN | copula | not clear | not clear | positive |

- **The largest changes of a mean** are those of the TLL vine at d = 20 (`vine`,
  n = 2000, copula score, less the paper's vine): 2.61 SE on 2,048 points and
  1.00 on 4,096, with no verdict changed. Without the TLL vine they are 0.64 SE
  (chain less vine, `nsvine`, d = 5, n = 2000, TabICL) and 0.42 SE (chain less
  vine, `nsvine`, d = 10, n = 1000, TabPFN), both in the joint score.

- **Figure S1-a** (KL against n, DGP x d panels, backend x decomposition and
  independence): `figure_s1a.csv`, `metric = kl`, with `lo` and `hi` at
  2 SE. Its `copula_kl` rows are the supplement's copula version, and the
  whole file is the supplement's full table (every DGP x d x n x backend x
  arm, mean and SE).
- **Table S1-b** (chain - vine, paired): `table_s1b.csv`, and
  `table_s1b_mass_corrected.csv` and `table_s1b_mass_cv_corrected.csv`;
  the main text takes `n = 1000`, the supplement the other n; `copula_kl`
  rows for the supplement. A replicate's mass counts only where its
  importance ratios' ESS is at least a tenth of the test points, and an
  entry's mass and corrected divergences are given where 80% of its
  replicates pass; `mass_reporting.csv` gives, per DGP x d x n x backend
  and for each arm, the replicates with a mass (`<arm>_units`), those
  passing (`<arm>_estimable`) and whether the entry is reported
  (`<arm>_reported`), from `mass.csv`'s full-mixture rows.
- **Table S1-c** (each arm - the reference, the one-direction vine with
  TabPFN, by backend x decomposition and d): `table_s1c.csv`, pooled over
  DGPs and n as `dgp = all`, per DGP (pooled over n) for the supplement;
  the gain over independence is `table_s1c_gain.csv`, pooled alike. A
  replicate without the reference (a failed refit, or a one-direction
  vine still to add) has no difference.
- **Table S1-d** (the constant copulas, read with `--arm constant`):
  `table_s1d.csv`, by DGP x d x n x backend, metric (`kl`, `copula_kl` for
  the supplement) and constant copula (`arm`: `constant-vine`,
  `constant-gaussian`, and `constant-tll-vine` for the supplement), each
  constant copula less a conditional arm on the same margins, paired
  within a replicate. `versus` names the conditional arm's role and
  `versus_arm` the arm: `chain`; `onedir`, the one-direction vine of the
  training read at that d (`vine-folds10-onedir`, `vine-folds20-onedir`);
  `averaged_cv`, the averaged vine (`vine`) renormalized by its
  control-variate mass, on the replicates where that mass is estimable
  with its control. Columns: `units`, `mean`, `se`, `all_units` (the
  replicates holding both arms as scored; an `averaged_cv` entry is
  withheld below 80% of them), and `beyond_2se`, whether the mean is more
  than 2 SE from zero. Positive means the conditional arm is the closer to
  the truth. The constant copulas are densities, read as scored. The main
  text takes n = 1000.
  `table_s1d_s2.csv` (with `--s2-summary`): at S2's d = 5 and n = 500 and
  2000, S1's difference less S2's (`table_s2_constant.csv`), by DGP,
  backend, metric and constant copula, each role against the same role in
  S2 (`s1_versus`, `s2_versus`): `chain`, `averaged_cv` (the vine basis
  both studies share while S2 holds no one-direction vine) and, once an S2
  summary reading a one-direction vine is given, `onedir`. Each study's
  `*_versus_arm`, `*_units`, `*_mean` and `*_se` name and give its side,
  then `mean` (S1 - S2), `se` (the two SEs combined as independent, the
  studies not being paired) and `beyond_2se`, the plan's condition for
  putting S1's gain down to the covariates. The same control for the vine
  process at d = 5 and 10 is `table_s4d.csv` (S4-d).
- **Margin KL by backend** (supplement): `s1_margin_kl.csv`, summed over
  the variables, per cell and as `dgp = all`. It is the independence arm's
  joint KL less its copula KL, so every cell has it.
- **Copula KL per term** (supplement): `s1_copula_per_term.csv`, each arm's
  copula KL per pair-copula edge, d(d-1)/2, and per chain factor, d-1;
  `per_term` is the vine's per edge and the chain's per factor, and the
  independence arm carries both for comparison.
- **High-dimensional view**: `s1_high_d.csv`, for d >= 10, per DGP x d x n
  x backend x metric, each arm beside the independence arm, with its paired
  gain over independence on `gain_units` replicates (`gain`, `gain_lo`,
  `gain_hi` at two SE): whether the vine still beats independence in every
  DGP and at every n.
- **The one-direction vine** (main text, S1-b): `vine-folds10-onedir` and
  `vine-folds20-onedir`, read off one Rosenblatt direction of the vine, and
  `vine-folds10-refit`, the averaged vine of a cell whose vine was rebuilt
  to read it. Each is asked for with `--arm` (one flag per label; not asked
  for, it is left out) and is its own arm in every per-arm table. The
  one-direction vine is a density, so it is never corrected for mass; the
  refit, a vine, is corrected by its own. A cell holding a one-direction
  vine but not its adopted vine is refused, as any other training is.
  `table_s1b_onedir.csv`: chain - one-direction vine, paired, by DGP x d x
  n x backend and metric, with `reps` and `complete`; the mean and SE are
  given only where all ten replicates hold it. This is S1-b's main
  comparison. `table_s1b_onedir_vine.csv`: one-direction - averaged vine,
  raw and with the averaged vine CV-corrected (`version`), withheld as in
  the other corrected tables. In a rebuilt cell both sides come from the
  rebuild: the averaged side is `vine-folds10-refit`, never the stored
  `vine-folds10` (`rebuilt` counts those units). A cell whose refit has
  `rebuild_check = fail` in the `arms` table is left out of both tables,
  with a warning, and counted in each as `refit_failed`; its chain -
  one-direction entry then falls short of ten replicates and shows no mean.
  `--accept-refit KEY` (repeatable, never a default) reads the named cell's
  failed refit all the same, in both tables, and `manifest.json` records
  each accepted key under `accept_refit`. The own-sampler mass
  (`sampler_mass`) enters no table.
- **Which vine is the estimator** (first S1 read): the one-direction vine
  less the averaged vine CV-corrected, paired within a replicate; positive
  means averaging the two directions helps. The corrected KL is an upper
  bound, which favors the one-direction vine. `table_s1_onedir_cv.csv`,
  per DGP x d x n x backend and metric: `units`, the replicates that pass
  the mass rule, `all_units`, `passes` (at least 80% of them), and `mean`
  and `se` where it passes. `table_s1_onedir_cv_pooled.csv`, per backend,
  d and metric: within a DGP, each replicate's mean over the n that pass
  (`ns`), then its mean and SE over the replicates (`reps`), one row per
  DGP; then `dgp = all`, the mean over those DGPs with their SEs combined
  as independent, `dgps` naming them and `dgps_left_out` the DGPs with no
  entry that passes. `metric = kl` is the joint KL, `copula_kl` the same
  at the true PITs.
- **Without the clipped points** (supplement; the check was fixed on
  December 25, before the first S1 read): `table_s1_unclipped.csv`
  repeats every paired comparison of the joint KL above (`table_s1b`, its
  two mass-corrected versions, the one-direction tables, `table_s1c`,
  `table_s1c_gain`, `table_s1d` and, with `--s2-summary`, `table_s1d_s2`
  from both studies' points kept), and names the table each row repeats
  in `table`. It leaves out each cell's test points
  that have a fitted PIT outside [1e-6, 1 − 1e-6] in any coordinate,
  where every copula clamps its arguments. Every arm of the cell (chain,
  averaged and one-direction vine, constant copulas, independence) drops
  the same points. A corrected row keeps each density's mass, which
  depends on no test point. The fitted PITs are the `points` tables'
  `u_<j>`; a cell without them has no row. The main tables keep every
  point. `s1_clip_share.csv`, per d and learner: the share of test points
  outside the interval, at the fitted PITs (`share_fitted`) and at the
  true ones (`share_true`). The true share counts only the cells whose
  `arms` rows carry `clipped_true`, as the constant copulas' pass writes
  them (`true_cells` of `cells`), and is blank where no cell does.

## S2, unconditional (supplement)

`$R/s2-8192` holds the cells on the 8192-point test design; the older
`$R/s2` (4096 points) is superseded as a whole and is never an input. The
TabICL cells rerun whole under the release's code supersede their copies.
The vine is the one on 10 folds (`vine-folds10`), as in S1; the TLL vine
is S2's reference and is kept as it is:

```bash
npcc-summary s2 --in $R/s2-8192 --in $R/s2-8192-folds10-rerun \
  --supersede $R/s2-8192=$R/s2-8192-folds10-rerun --adopt vine-folds10 \
  --out summaries/s2 \
  --config configs/study_s2_tabicl.toml --config configs/study_s2_tabpfn_nori.toml
```

S2's reference is the constant copulas' TLL vine, `constant-tll-vine`, so
every study shares one implementation. Its arms come from the constant
pass's folder, `$R/constant-20261226/s2` (job 15430970, from 102ec49),
read beside the cells as in S1 (`--constant`); the table is read with them, and without them its
differences are blank. Run it before S1's command with the constant
copulas, which reads its `table_s2_constant.csv` and
`table_s2_unclipped.csv` (`--s2-summary`):

```bash
npcc-summary s2 --in $R/s2-8192 --in $R/s2-8192-folds10-rerun \
  --constant $R/constant-20261226/s2 \
  --supersede $R/s2-8192=$R/s2-8192-folds10-rerun \
  --adopt vine-folds10 --arm constant --out summaries/s2 \
  --config configs/study_s2_tabicl.toml --config configs/study_s2_tabpfn_nori.toml
```

**Committed:** `summaries/s2_2026-12-27/`, the command above with `--out
summaries/s2_2026-12-27`, run read-only on Baobab (`shared-cpu`, job
15440691) from 5e742ce; its `COMMIT` names the source, the inputs and
their signatures and the constant folder. `check_units.csv` and
`mass_units.csv` are left out and stay in
`$R/summaries-5e742ce-20261227/s2/`. S2's one-direction pass is in since
(`summaries/s2_2026-12-28/`, below); this folder, the control that
`s1_2026-12-27` read, is replaced and goes with it (see S1).

- **Table S2**: `table_s2.csv`, joint and copula KL per arm (chain and vine
  per backend, `vine-tll`, the runner's own TLL vine on each backend's
  transforms, the constant copulas, independence) by DGP x n, with
  `diff_mean` and `diff_se`: the arm less `constant-tll-vine` on the same
  backend's transforms, paired. `chain_vine*.csv` and `mass.csv` as above.
- **The constant copulas against the chain and the vine** (Table S1-d's
  control at d = 5): `table_s2_constant.csv`, as `table_s1d.csv` (see
  S1), with `versus` `chain` and `averaged_cv`, the runs holding no
  one-direction vine; read with `--arm vine-folds10-onedir`, a pass that
  adds it gives the `onedir` rows too.
- **Without the clipped points**: `table_s2_unclipped.csv` and
  `s2_clip_share.csv`, as in S1. The comparisons are Table S2's paired
  columns, the chain less vine tables and `table_s2_constant`.

**Committed, with the vine averaged over its orders:**
`summaries/s2_2026-12-28/`, the same cells read with the arms of the pass
that refitted every stored vine (`$R/s2-onedir-8d71897`, 180 of 180 cells):
`vine-folds10-orders`, which the paper reads, and `vine-folds10-onedir`, for
the supplement. It was run read-only on Baobab (`shared-cpu`, job 15455190)
from 5415dab (#169), whose `npcc-summary` has the options `--paper-vine
orders`, `--added` and `--accept-refit`; its `COMMIT` gives the exact command,
the inputs and their signatures, the cards and CPUs of the stored fits and of
the refits, and the checks. `check_units.csv` and `mass_units.csv` stay in
`$R/summaries-5415dab-20261228/s2/`. `summaries/s2_2026-12-29/` (below) holds
the same numbers under file names that say which vine each reads: read that
one, and give it to S1. Beside the files above this folder holds:

- `chain_vine_densities.csv` (`orders_tables.py`, in the folder): the chain
  less each of the two vines, per process, n, learner and metric, paired
  within a replicate. A negative value says the chain is the closer to the
  truth. `npcc-summary s2` has no such table: its `chain_vine*.csv` set the
  chain against the stored averaged vine whatever `--paper-vine` says, and are
  the files of 2026-12-27 byte for byte. Both vines read here are densities,
  so they have no mass-corrected version.
- `table_s2.csv` with a row for each of the two vines, `table_s2_constant.csv`
  with each constant copula and independence less the `orders` vine
  (`versus = orders`), and `table_s2_vines.csv`, every vine and the chain side
  by side, pooled over processes and n.
- `clear`, beside `beyond_2se`: whether the 95% t interval (`units - 1` degrees
  of freedom, 2.26 SE at ten units and 2.31 at nine) leaves zero out.
- `refit_shifts_cells.csv` and `refit_shifts_entries.csv`: how far the refitted
  averaged vine is from the stored one, refit less stored, per cell and per
  entry (mean over the ten replicates, and SE).
- `dropped_arms.csv`: the arms a failed rebuild check would leave out. It has
  no row, so no arm of the 180 cells is missing, `orders` included. The pass
  marked 16 refits (12 TabPFN, 4 Nori) because their mean moved by more than
  0.001; that limit has been dropped, and the command accepts the 16 by key
  (`--accept-refit`, listed in `manifest.json`). `run_check` in
  `refit_shifts_cells.csv` marks them.

**Refit shifts.** The refits ran on another card than every stored fit. The
largest shift of an entry is 0.0006 (Nori, `nsvine`, n = 500, copula), 0.0004
for TabPFN and 0.00005 for TabICL; the largest of a cell is 0.0045 (TabPFN,
`mixture`, n = 500, replicate 0, joint). Five entries of 36 are beyond two SE,
none of them above 0.0007, and none is flagged (beyond two SE and above 0.002).

**Against the tables of 2026-12-27.** Those compare the chain with the averaged
vine, another estimator. It is not a density: its estimated mass is 1.009 on
average, and above one in 163 of the 175 cells where it can be estimated, so
its raw divergence is too low by the log of that mass. The version to set beside
the new rows is the one corrected by the control-variate mass
(`chain_vine_mass_cv_corrected.csv`): it renormalizes the vine and leaves the
chain as scored, as the new rows do. The plain correction also moves the chain,
by an estimate of a mass that is one, and the raw rows leave the vine's mass in.
A difference that remains is the estimator's, not the correction's: the one
averages the two directions within each pair and is renormalized, the other
averages whole densities over the orders. The refit adds at most the shifts
above.

Against the control-variate version, 12 of the 36 entries change sign, or gain
or lose a rule. None is clear on both sides with opposite signs. "2 SE" is an
entry beyond two SE and not clear:

| process, n, learner, metric | old mean (SE) | old units | old rule | new mean (SE), ten units | new rule | sign |
|---|---|---|---|---|---|---|
| `mixture`, 2000, Nori, joint | +0.0019 (0.0023) | 10 | none | -0.0043 (0.0016) | clear | changes |
| `mixture`, 2000, TabPFN, joint | +0.0001 (0.0025) | 10 | none | -0.0046 (0.0019) | clear | changes |
| `nsvine`, 500, TabICL, joint | +0.0051 (0.0032) | 10 | none | -0.0006 (0.0039) | none | changes |
| `vine`, 500, Nori, joint | +0.0013 (0.0029) | 9 | none | -0.0051 (0.0019) | clear | changes |
| `nsvine`, 500, Nori, joint | +0.0086 (0.0035) | 9 | clear | +0.0026 (0.0028) | none | |
| `nsvine`, 500, TabPFN, joint | +0.0094 (0.0032) | 10 | clear | +0.0075 (0.0035) | 2 SE | |
| `vine`, 500, TabPFN, copula | -0.0099 (0.0026) | 9 | clear | -0.0075 (0.0034) | 2 SE | |
| `vine`, 500, TabICL, copula | -0.0072 (0.0036) | 9 | 2 SE | -0.0074 (0.0044) | none | |
| `nsvine`, 500, TabICL, copula | -0.0068 (0.0031) | 10 | 2 SE | -0.0096 (0.0031) | clear | |
| `nsvine`, 2000, TabICL, joint | +0.0067 (0.0033) | 10 | 2 SE | +0.0070 (0.0019) | clear | |
| `vine`, 2000, Nori, copula | -0.0012 (0.0015) | 10 | none | -0.0037 (0.0018) | 2 SE | |
| `vine`, 2000, TabICL, copula | -0.0026 (0.0020) | 10 | none | -0.0030 (0.0014) | 2 SE | |

The old corrected rows leave out a replicate whose mass cannot be estimated:
ten entries at n = 500 rest on nine units (`mixture` and `nsvine` with Nori,
`vine` with all three), four of them in this table. On those nine replicates the
new means and rules are:

| entry | new, nine units | rule | with ten units |
|---|---|---|---|
| `vine`, 500, Nori, joint | -0.0049 (0.0021) | 2 SE | clear |
| `nsvine`, 500, Nori, joint | +0.0018 (0.0030) | none | none |
| `vine`, 500, TabPFN, copula | -0.0059 (0.0033) | none | 2 SE |
| `vine`, 500, TabICL, copula | -0.0057 (0.0045) | none | none |

So the tenth replicate is what makes the first of them clear; its change of sign
does not depend on it.

Against the plain correction (`chain_vine_mass_corrected.csv`) the same entries
change, in the same way, but for two of `vine` at n = 500, both on nine old
units: TabICL's copula does not change, and TabPFN's joint loses the two-SE rule
(+0.0054 (0.0027) to +0.0047 (0.0031)).

Against the raw rows (`chain_vine.csv`, ten units everywhere) 22 entries change,
15 of them in sign. Four are clear on both sides with opposite signs, the old
one positive: `mixture`, 2000, Nori, joint; `vine`, 500, Nori, joint; `nsvine`,
2000, TabICL, copula; `vine`, 2000, TabPFN, copula.

| process, n, learner, metric | old mean (SE) | old rule | new mean (SE) | new rule | sign |
|---|---|---|---|---|---|
| `mixture`, 500, TabICL, joint | -0.0045 (0.0036) | none | -0.0196 (0.0040) | clear | |
| `mixture`, 2000, Nori, joint | +0.0065 (0.0024) | clear | -0.0043 (0.0016) | clear | changes |
| `mixture`, 2000, TabICL, joint | +0.0018 (0.0025) | none | -0.0091 (0.0016) | clear | changes |
| `mixture`, 2000, TabPFN, joint | +0.0058 (0.0027) | 2 SE | -0.0046 (0.0019) | clear | changes |
| `nsvine`, 500, Nori, copula | +0.0016 (0.0027) | none | -0.0088 (0.0026) | clear | changes |
| `nsvine`, 500, Nori, joint | +0.0187 (0.0023) | clear | +0.0026 (0.0028) | none | |
| `nsvine`, 500, TabICL, copula | +0.0031 (0.0028) | none | -0.0096 (0.0031) | clear | changes |
| `nsvine`, 500, TabICL, joint | +0.0150 (0.0025) | clear | -0.0006 (0.0039) | none | changes |
| `nsvine`, 500, TabPFN, copula | -0.0055 (0.0025) | 2 SE | -0.0107 (0.0028) | clear | |
| `nsvine`, 500, TabPFN, joint | +0.0185 (0.0024) | clear | +0.0075 (0.0035) | 2 SE | |
| `nsvine`, 2000, Nori, copula | +0.0097 (0.0031) | clear | -0.0011 (0.0026) | none | changes |
| `nsvine`, 2000, TabICL, copula | +0.0051 (0.0013) | clear | -0.0055 (0.0015) | clear | changes |
| `nsvine`, 2000, TabPFN, copula | +0.0023 (0.0012) | none | -0.0038 (0.0014) | clear | changes |
| `vine`, 500, Nori, copula | -0.0021 (0.0031) | none | -0.0166 (0.0030) | clear | |
| `vine`, 500, Nori, joint | +0.0108 (0.0016) | clear | -0.0051 (0.0019) | clear | changes |
| `vine`, 500, TabICL, copula | +0.0071 (0.0041) | none | -0.0074 (0.0044) | none | changes |
| `vine`, 500, TabICL, joint | +0.0161 (0.0032) | clear | +0.0011 (0.0041) | none | |
| `vine`, 500, TabPFN, copula | +0.0003 (0.0029) | none | -0.0075 (0.0034) | 2 SE | changes |
| `vine`, 500, TabPFN, joint | +0.0153 (0.0021) | clear | +0.0047 (0.0031) | none | |
| `vine`, 2000, Nori, copula | +0.0068 (0.0017) | clear | -0.0037 (0.0018) | 2 SE | changes |
| `vine`, 2000, TabICL, copula | +0.0078 (0.0011) | clear | -0.0030 (0.0014) | 2 SE | changes |
| `vine`, 2000, TabPFN, copula | +0.0038 (0.0009) | clear | -0.0027 (0.0008) | clear | changes |

**Committed, with the paper's vine in `chain_vine.csv`:**
`summaries/s2_2026-12-29/`, the same cells, arms and options summarized again
on Baobab (`shared-cpu`, job 15455275) from 2d3c188 (#169). Every number of
`summaries/s2_2026-12-28/` is here, equal but for the last digit of 34 standard
errors of `chain_vine_densities.csv` (at most 9e-19). What changes is which
file holds what:

| file | `s2_2026-12-28` | `s2_2026-12-29` |
|---|---|---|
| `chain_vine.csv` | chain less the stored averaged vine | chain less the paper's vine, `vine-folds10-orders`, named in `vine` |
| `chain_vine_mass_corrected.csv`, `chain_vine_mass_cv_corrected.csv` | the same, mass-corrected | none: the paper's vine is a density |
| `chain_stored_vine.csv`, `chain_stored_vine_mass_corrected.csv`, `chain_stored_vine_mass_cv_corrected.csv` | none | chain less the stored averaged vine: the earlier folder's three `chain_vine*.csv` |
| `chain_vine_densities.csv` | from `orders_tables.py` | from `npcc-summary` itself |
| `table_s2_unclipped.csv` | no row for the two densities | rows for `chain_vine` and `chain_vine_densities` |

The last row is why S1's command takes this folder as its `--s2-summary`: S1's
check without the clipped points reads those rows. `refit_shifts_*.csv` are the
same files. `check_units.csv` and `mass_units.csv` stay in
`$R/summaries-2d3c188-20261229/s2/`. Its `COMMIT` gives the command, the inputs
and the comparison with the earlier folder.

## Pseudo-observations for the constant copulas (S1, S2)

The constant copulas are fitted on the training transforms the other
copula estimators of a cell got, and evaluated at the cell's test
transforms, the margins' and the truth's. `npcc-summary <study> --pseudo-obs`
writes all three for every cell the study's summary reads, into a root of
its own: the same `--in`, `--supersede`, `--adopt` and `--config`, so each
cell comes from the copy whose scores are reported (the rerun's, where
one supersedes the first run). It fits nothing and runs on a CPU. The
training and test transforms are the cell's `copula_data.npz`; the true
test transforms are drawn again from the cell's seeds, and checked against
the truth's log densities the cell stored. A cell without
`copula_data.npz` is listed as `unstored`, and one whose check fails is
written under `failed/`, never under `cells/`, and the command exits with
an error. Run it again into the same root once a rerun has finished.
`tests/experiments/test_pseudo_obs.py` checks that these commands read the
summaries' inputs:

```bash
npcc-summary s1 --pseudo-obs --in $R/s1 --in $R/s1-folds10-rerun --in $R/s1-vm2 \
  --in $R/s1-vm2moved-nori-d10 --in $R/s1-vm2-folds10-rerun \
  --in $R/s1-rebuild-samecard \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1=$R/s1-rebuild-samecard \
  --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun \
  --adopt vine-folds10 --adopt 20=vine-folds20 --out $R/pseudo-obs-20261225/s1 \
  --config configs/study_s1_tabicl.toml --config configs/study_s1_d20.toml \
  --config configs/study_s1_tabpfn_nori.toml
npcc-summary s2 --pseudo-obs --in $R/s2-8192 --in $R/s2-8192-folds10-rerun \
  --supersede $R/s2-8192=$R/s2-8192-folds10-rerun --adopt vine-folds10 \
  --out $R/pseudo-obs-20261225/s2 \
  --config configs/study_s2_tabicl.toml --config configs/study_s2_tabpfn_nori.toml
```

- `<root>/cells/<key>/pseudo_obs.npz`: `train`, `(n, d)`, the cell's
  out-of-fold training transforms exactly as every copula estimator got
  them; `test` and `test_true`, `(8192, d)`, the margins' and the truth's
  transforms of the test points; `meta`, JSON, with the run folder the cell
  was read from, the commit and device of its margins, `pit_folds` and
  `clip`. Every value is stored as the estimators got it, already clamped
  into `[1e-10, 1 - 1e-10]` by the runner (`clip`), so clamping there again
  changes nothing.
- `<root>/pseudo_obs_check.csv`: one row per cell, `status` (`pass`,
  `fail`, `unstored`), and the largest differences between the truth drawn
  again and the stored one (`true_copula_logpdf_diff`, `true_logpdf_diff`,
  `x_diff`), and between `test` and the stored `u_<j>` where the cell has
  them (`u_test_diff`); a cell passes when each is at most 1e-8.
  `pseudo_obs_check.json` counts the cells per status.

A forecasting cell (S3) is read the same way; its `train` holds the days
before the test year with all `d` transforms, after the margins' warm-up.

## S3, forecasting (main text, Section 3)

Cells: `$R/s3-d3-20261223-probit` (d = 3) and `$R/s3-d5-20261224-probit`
(d = 5); the quantile-grid study S3b (`configs/study_s3b.toml`, seeded as S3) as
another `--in`. The configs run probit features, TS-ICL without test-time
augmentation and `min_history = 64`, on reps 3-12 (`first_rep = 3` of 13):
reps 0-2 chose the feature transform and the augmentation (see "S3's feature
transform" below), so no run, resume or summary reads them. The logit run
in `$R/s3-d3-20261223` (8 TimesFM cells) is superseded and cited nowhere.

Three commits computed the d = 3 cells, all with the config
`$R/s3-d3-20261223-probit.toml` (`study_s3_d3.toml` with the checkpoint
paths) and the stored signature `08235324...`; every run is listed, with
its Slurm job, source, shard and replicates, in
`summaries/s3_2026-12-24/runs.tsv`:

- 9d2a68c: replicate 3 at L = 365, one cell per backend (jobs 15409907,
  15409909, 15409910). Its `src/` is identical to 9a72a20's; the later
  commits only add the pilot's configs.
- 9a72a20: the other 48 cells but TimesFM's at L = 730, replicates 4-12,
  and all 20 S3b cells (`$R/s3b-20261223-probit.toml`).
- 622dc5d: those nine, as a plain `--resume` (the runner with
  `--skip-arms` and `--add-arm`). The add-arm change's acceptance tests are
  i.i.d. and do not reach the forecasting path, so the two commits were
  compared there: `src/npcc/core` is identical, the series and truth code
  only moved from `_fit_series` into `_series_design`, and the member
  seeds and copula settings are unchanged; `--list-cells` gives both the
  same keys and shard positions. The nine store their copula data
  (`copula_data.npz`), so an arm added later fits on their stored margins;
  every other cell needs `--refit-margins` for it.

**Recalibrated independence at d = 3** was added to all 60 cells in place,
one cell per task (`recal-cell.sbatch` on shared-gpu, cards of 24 GB or
more, nice 100), with the venv `$S/npcc-recal-ts-venv-7a1d7c4` (the lock
of 9a72a20: torch 2.9.1+cu130, timesfm 3.0.2, tsicl 0.3.1, timestral
1.0.0):

```bash
npcc-study --config $R/s3-d3-20261223-probit.toml \
  --out $R/s3-d3-20261223-probit --add-arm recal --skip-arms chain,vine \
  --refit-margins --format csv --device cuda --reps <rep> --shard <pos>/6
```

- 7a1d7c4: job 15412900, the pilot, replicate 3 at L = 365, one cell per
  backend.
- ff03b9e: job 15413034 (the other 27 cells at L = 365) and 15413035 (the
  30 at L = 730). ff03b9e computes the same signature and shard positions
  as 7a1d7c4, and on a scratch copy of the Timestral pilot cell gives its
  recal joint KL to 3e-7 (job 15412927).

51 cells refit their margins; each refit moved the summed margin KL by at
most 3.9e-7, under the runner's 0.005 stop (`margin_refit.csv` in each
cell). The nine 622dc5d cells used their stored margins. The cells' tables
before the add are in `$R/s3-d3-20261223-probit.pre-recal-20261224-042949.tgz`
(md5 6c9ee60236a86809275807233684bd1b).

**The one-direction vine and recal at d = 3, one fit.** The d = 3 cells
were computed before the one-direction output, and 51 of them store no
transforms, so the one-direction vine came from a refit pass of its own
into `$R/s3-d3-onedir-1b69cf6` (from 1b69cf6, `--add-arm vine:onedir
--add-arm recal --refit-margins --refit-tolerance 0.001 --into ...`,
one cell per task; `$R/onedir-1b69cf6/`). It fitted the margins again
where none were stored, held at 0.001 on the summed margin KL, rebuilt
the vine (`vine-refit`) beside its one-direction output and fitted recal
again with its recalibrated PITs, each rebuild checked against the stored
arm at 1e-3 (`rebuild_check`). The overlay (`python -m
npcc.experiments.study.overlay`) copies each cell into a root of its own,
`$R/s3-d3-onedir-overlay-<date>`, read in place of the cell with
`--supersede`, and takes, arm by arm:

| piece | from |
|---|---|
| `vine-onedir` (scores, pointwise, members, timing, arms) | the refit pass |
| `recal` (every table's rows, replacing the cell's) | the refit pass |
| `recal_pits.npz`, the transforms `V` | the refit pass |
| `copula_data.npz`, the margins' transforms | the refit pass |
| the chain, the averaged vine, independence, every other arm and file | the cell |

```bash
python -m npcc.experiments.study.overlay --in $R/s3-d3-20261223-probit \
  --added $R/s3-d3-onedir-1b69cf6 --out $R/s3-d3-onedir-overlay-<date> \
  --format csv --arm vine-onedir --arm recal --file recal_pits.npz \
  --file copula_data.npz
```

The recalibrated reference is recal times `c(V)`, so recal and `V` come
from one fit; a cell whose refit-pass copy lacks any of the four pieces is
left out rather than mixed. The refit margins' test transforms equal the
cell's `u_<j>` to 1e-9, which the constant pass checks, so the chain and
the averaged vine stay on the margins the overlaid arms use. The recal
arm read is therefore the refit pass's, not the in-place add's above;
the two differ by at most 1e-3 on each cell's mean. At d = 5 the cells
hold all of it (`vine-onedir` from the run, recal from `--add-arm recal`).

**The constant copulas.** One CPU pass per d writes them into a folder
of its own, read beside the cells with `--constant`
(`$R/s3-constant-package`, from the commit in its `COMMIT`):

```bash
python -m npcc.experiments.study.constant --format csv \
  --in $R/s3-d3-20261223-probit --in $R/s3-d3-onedir-overlay-<date> \
  --supersede $R/s3-d3-20261223-probit=$R/s3-d3-onedir-overlay-<date> \
  --d 3 --config $R/s3-d3-20261223-probit.toml --base-seed 317 \
  --out $R/constant-s3-d3-<date>/s3
python -m npcc.experiments.study.constant --format csv \
  --in $R/s3-d5-20261224-probit --d 5 \
  --config $R/s3-d5-20261224-probit.toml --base-seed 317 \
  --out $R/constant-s3-d5-<date>/s3
```

The pair lists, the fitted and the recalibrated constant vines', are in
`$R/constant-s3-d<d>-<date>-pairs`.

```bash
npcc-summary s3 --in $R/s3-d3-20261223-probit \
  --in $R/s3-d3-onedir-overlay-<date> \
  --supersede $R/s3-d3-20261223-probit=$R/s3-d3-onedir-overlay-<date> \
  --in $R/s3-d5-20261224-probit --in $R/s3b-20261223-probit \
  --constant $R/constant-s3-d3-<date>/s3 \
  --constant $R/constant-s3-d5-<date>/s3 --arm vine-onedir \
  --arm constant --out summaries/s3 \
  --config configs/study_s3.toml --reps 3-12 --format csv
```

`--arm vine-onedir` reads the one-direction vine, S3's reference, and
`--arm constant` the constant copulas, on the fitted and on the
recalibrated transforms; without the first, `table_s3a.csv`'s `ref_*`
columns are blank, with a warning.

S3's cells hold CSV tables, which `--format csv` reads; without it the
summary looks for Parquet and finds no finished cell.

**Committed at d = 3:** `summaries/s3_2026-12-24/`, the command above
with S3b as the second `--in` and without the d = 5 cells, which were
still running (they go to a later folder):

```bash
npcc-summary s3 --in $R/s3-d3-20261223-probit \
  --in $R/s3b-20261223-probit --out summaries/s3_2026-12-24 \
  --config configs/study_s3.toml --reps 3-12 --format csv
```

run read-only on Baobab (`shared-cpu`, job 15414834) from 4866842; its
`COMMIT` names the source, the inputs and their signatures.

**Committed at d = 3 and 5 (constants and one-direction vine):**
`summaries/s3_2026-12-27/`, both dimensions, the d = 3 cells read through
the one-direction overlay, which supersedes the d = 3 run, with S3b and
both dimensions' constant copulas beside them:

```bash
npcc-summary s3 --in $R/s3-d3-20261223-probit \
  --in $R/s3-d3-onedir-overlay-20261227 \
  --supersede $R/s3-d3-20261223-probit=$R/s3-d3-onedir-overlay-20261227 \
  --in $R/s3-d5-20261224-probit --in $R/s3b-20261223-probit \
  --constant $R/constant-s3-d3-20261227/s3 \
  --constant $R/constant-s3-d5-20261227/s3 \
  --arm vine-onedir --arm constant --out summaries/s3_2026-12-27 \
  --config configs/study_s3.toml --reps 3-12 --format csv
```

run read-only on Baobab (`shared-cpu`, job 15441097, after the constants'
jobs 15441021 and 15441096) from 8e38a69; its `COMMIT` names the source,
the inputs and their signatures, the overlay, the constant folders and the
checks. It replaces `summaries/s3_d3_2026-12-27/`, whose d = 3 rows it
holds unchanged. Experiments' comparison does not cover `check_*.csv`,
`mass_units.csv`, `mass_side.csv`, `table_s3_split_units.csv` or
`table_s3b_grid.csv`.

- **Table S3-a**: `table_s3a.csv` (KL by backend x arm and d x L, with the
  gain over independence, `gain_*`, and the difference from TimesFM's
  one-direction vine at L = 730, `ref_*`) and `table_s3a_chain_vine.csv`, with its
  mass-corrected versions `chain_vine_mass_corrected.csv` and
  `chain_vine_mass_cv_corrected.csv`. The recalibrated independence copula
  (`recal`, added to the d = 3 cells with `--add-arm recal
  --refit-margins` and to the d = 5 cells with `--add-arm recal`) has its
  row in `table_s3a.csv` like every arm, and `table_s3a_recal.csv` gives,
  at each d, its KL and the gains over it (`quantity`: `recal`, `chain -
  recal`, `vine - recal`, `recal - independence`), paired within a series,
  by backend x L and metric (`kl`, `copula_kl`);
  `table_s3a_recal_pooled.csv` is the same with each series averaging its
  two L. A d enters where every one of its cells holds recal; where only
  some do, as while the add runs, that d is left out of both tables with a
  warning. `table_s3a_backends.csv` gives TimesFM (`reference`) less each
  other backend (`backend`), paired within a series, for every arm and
  every gain over recal (`quantity`), by d x L and metric: `kl` is the
  joint, so a gain over recal there is read at the fitted transforms, and
  `copula_kl` reads at the true ones; `table_s3a_backends_pooled.csv` is
  the same with each series averaging its two L.
- **The constant copulas and the one-direction vine** (with `--arm
  vine-onedir --arm constant`): `table_s3a_constant.csv`, by d x L x
  backend, metric and `quantity`: `chain - vine-onedir`, and each constant
  copula on the fitted transforms (`constant-vine`, `constant-gaussian`,
  `constant-tll-vine`) and on the recalibrated ones (`constant-recal-vine`,
  `constant-recal-gaussian`) less the chain and less the one-direction
  vine, paired within a series; `units`, `mean`, `se`, `beyond_2se`. A
  constant copula less a conditional arm is positive where the
  conditional arm is the closer to the truth; on the recalibrated
  transforms it is what varying dependence adds once the margins are
  repaired, the comparison that decides the S3 sentence.
  `table_s3a_constant_pooled.csv` is the same with each series averaging
  its two L. These arms and comparisons also enter
  `table_s3a_backends*.csv` and, as arms, `table_s3_length.csv`.
- **Table S3-b** (margins by backend): `table_s3b_margins.csv`: the summed
  margin KL for every cell (`variable = sum`), the spread of the training
  transforms per variable (`pit_sd`), and, for cells that store them, the
  margin KL and the test-transform spread per variable (`margin_kl`,
  `test_pit_sd`). The per-variable columns enter the cells' `points` table
  from this commit on; the d = 3 cells launched on 2026-12-23 do not have
  them.
- **S3 split** (main text and supplement): `table_s3_split.csv` (per
  series: `table_s3_split_units.csv`), each arm's joint KL by d x L x
  native levels x backend split into the margins' KL (`margin_kl`, summed;
  `margin_kl_<j>` per variable where the cells store it, and their sum
  `margin_kl_vars`, equal to `margin_kl`) and the copula's KL at the fitted
  transforms (`copula_kl_fitted`, joint less margins), beside the copula's
  KL at the true transforms (`copula_kl_true`). `copula_kl_fitted` may be
  negative. `copula_kl_true` is not a ranking of forecasts: no forecast
  attains it, since every forecast's copula is evaluated at its own fitted
  transforms.
- **Without the clipped points** (the plan's check on the clip):
  `table_s3_unclipped.csv` repeats every paired comparison of the joint
  KL above (`table_s3a`'s `gain_*` and `ref_*` columns, the chain less
  vine tables and their corrected versions, `table_s3b_grid`, the recal,
  backend and renormalized-vine tables and `table_s3_length`), as S1's
  does, and names the table each row repeats in `table`;
  `s3_clip_share.csv`, as in S1 but per d x L x native levels x backend,
  the entries of the tables above, so each share counts only the cells of
  its own entry: S3b's cells, read beside S3's, have rows of their own
  under their native levels. A cell whose `points` table holds no
  transforms and whose constant copulas flag none has no row.
- **Errors.** Every table's SE is over the 10 series, the unit. Where a
  check reads one series alone (`check_units.csv`, and rules 2 and 3 for a
  cell with one replicate), its error over the test days is Newey-West at
  lag 7, as the feature-transform pilot's, since successive one-step
  forecasts are autocorrelated.
- **Table S3b** (quantile grid): `table_s3b_grid.csv`, each native-level
  subset (21 and 9 levels) less TS-ICL's 99 native levels (`native`, from
  S3's own cells), paired; the native levels have no row of their own.
  `summaries/s3_2026-12-24/` predates this and also lists them, each a
  comparison with itself.
- **The vine renormalized** (from the d = 5 folder on): `table_s3a.csv`'s
  `cv_*` columns (see Mass, above), and
  `table_s3a_vine_mass.csv`: by d x L x backend and metric, `vine`, `vine -
  recal` (at each d the recal tables keep), `chain - vine` and
  `independence - vine` (the vine's gain over independence), paired within
  a series, raw and renormalized by the control-variate mass (`version`:
  `raw`, `cv`), and chain - vine also with both arms corrected by their
  plain masses (`plain`); `all_units` is the raw entry's series, and a
  corrected entry is withheld below 80% of them.
  `table_s3a_vine_mass_pooled.csv` is the same with each series averaging
  its two L, over the series that have both.
- **The context length's effect** (from the d = 5 folder on):
  `table_s3_length.csv`, L = 730 less L = 365 (`long_length`,
  `short_length`), paired within a series, by d x backend: the joint KL of
  each arm (`quantity`: `chain`, `vine`, `recal`, `independence`), the
  vine's also renormalized (`version`), and the margins' summed KL
  (`margins`); `units`, `mean`, `se`, and `negative`, the number of series
  whose difference is below zero.
- **A1's backend** (supplement): `a1_backend.csv`, the plan's rule at d = 3
  over reps 3-12, as amended by Experiments on 2026-12-24: among the
  backends whose joint KL is within one paired SE of the best, the fastest
  per whole cell on the RTX 3080, A1's card (the mean over L of each L's
  mean over the cells run there; per forecast row over every card where a
  backend has no 3080 cell at some L). A unit is one backend, L and
  series, its joint KL the mean of the chain and vine mixtures at their
  reported K; a series averages its two L, and the SE is that of the paired
  difference to the best over the 10 series. Only S3's own cells time a
  backend, on every native level. Per backend: `units`, `kl_mean`,
  `diff_mean` and `diff_se` against the best, `seconds_per_row`, `device`,
  `cells_<L>` and `minutes_per_cell_<L>`, `minutes_per_cell`,
  `within_one_se`, `chosen`, and `verdict`. A cell's time is its own run's:
  an arm added later, such as recal, runs on another card and is counted
  apart (`added_seconds` in `cells.csv`). Until all 60 backend x L x rep
  units are in, `chosen` is empty and `verdict` reads "verdict withheld: n
  of 60 backend x L x rep units".

## S3's feature transform: the pilot (supplement)

`summaries/ft_pilot_2026-12-23/` (`pilot_table.csv`, `cells.csv`,
`report.txt`, `COMMIT`) records which transform of the copula-scale features
S3's forecasters condition on. Logit, which the first S3 configs named, was
not a candidate: the paper's copula transform is probit, so the choice was
between probit and identity.

- **Design**: 18 cells, identity and probit x TimesFM, TS-ICL and
  Timestral-209M x S3's series at reps 0-2 (d = 3, L = 365), the chain arm
  only (k up to 5). `configs/pilot_ft_identity.toml` and
  `configs/pilot_ft_probit.toml` are `study_s3_d3.toml` with only the
  feature transform, the reps, the decompositions, L and the reference
  changed. Both keep S3's name, so they face S3's truths and test days and
  pair day by day. The cells ran from 92e5fa3 (`COMMIT`), each on one GPU,
  mostly an A100 80GB; `cells.csv` gives each cell's runner scores, seconds
  and device.
- **Commands**: `bash scripts/paper/ft_pilot/launch.sh prep`, then `gpu`
  (one Slurm job per cell, positions from `npcc-study --list-cells`), then
  ```bash
  python scripts/paper/ft_pilot/table.py --runs $R/ft-pilot-20261223 \
    --summary summaries/ft_pilot_2026-12-23
  ```
  The cell folders, with the per-day `pointwise.csv` the table reads (about
  3.5 MB per arm), stay on Baobab under `$R/ft-pilot-20261223/{identity,probit}`.
- **Rule**, fixed before any result: the metric is the chain mixture's joint
  KL at k = 5, and the difference is probit's less identity's, paired by
  test day. Forecasting uses probit for every backend if probit beats
  identity by more than 2 SE for at least one backend, with the same sign in
  every series run, and is worse by more than 2 SE for none. Otherwise it
  uses identity. One transform serves all three forecasters.
- **SE**: Newey-West, lag 7, Bartlett weights, on the daily differences.
  The autocovariances are taken within each series, so no lag crosses
  one, and the pooled variance of the mean is sum_s T_s LRV_s / T^2.
  `report.txt` also gives the i.i.d. SE. Experiments reproduced the table
  and found the two wins beyond 2.8 SE at lags 14 and 30 as well.
- **Verdict: probit.** It wins for TimesFM (z = -3.28) and Timestral
  (z = -3.79), with the same sign in every series, and loses for none
  (TS-ICL z = -1.81). PR #86 makes a vine's conditioning-set scores follow
  the feature transform as a chain's do, so both arms see one scale.
- **S3 reports on reps 3-12**: reps 0-2 chose the feature transform (and
  TS-ICL's test-time augmentation), so S3's summaries leave them out.

## S4, ablations (supplement)

S4's four runs rerun S1's cells under S1's keys and seeds (configs
`study_s4_k.toml`, `study_s4_svine.toml`, `study_s4_pit.toml`,
`study_s4_pit5.toml`), so each is given its own label beside S1's. The
10-fold training is adopted part by part: S1's and the K = 10 slice's
`vine-folds10` read as their vine (Figure S4-b) and the simplified run's
`svine-folds10` as its svine (Table S4-c), while the in-sample and 5-fold
parts keep their own vine, so Table S4-a sets its three trainings side by
side. S1's cells at d = 20 read their 20-fold vine, as in S1, rather than
being refused for lacking a 10-fold one. S1's part is read from S1's five
directories, with S1's three `--supersede` pairs:

```bash
npcc-summary s4 --in s1=$R/s1 --in s1=$R/s1-folds10-rerun \
  --in s1=$R/s1-vm2 --in s1=$R/s1-vm2moved-nori-d10 \
  --in s1=$R/s1-vm2-folds10-rerun --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun --in k=$R/s4-k \
  --in svine=$R/s4-svine --in pit=$R/s4-pit --in pit5=$R/s4-pit5 \
  --adopt s1:vine-folds10 --adopt s1:20=vine-folds20 \
  --adopt k:vine-folds10 --adopt svine:svine-folds10 --out summaries/s4
```

Every S4 part's replicate pairs with S1's cell of the same replicate, so
the summary refuses while S1 lacks any of them (TabPFN's and Nori's
replicates 0-4 come from vm2), naming what it lacks. `--allow-partial-s1`
goes on with the replicates both hold; `s4_reps.csv` and the manifest's
`s4_reps` give, per part, DGP, d, n and backend, the part's replicates
(`reps`) and those S1 lacks (`s1_lacking`), so no backend's entries rest
on fewer replicates without saying so. Run the committed summary without
it, once S1 is complete.

**Committed:** `summaries/s4_2026-12-27/`, the command above with `--out
summaries/s4_2026-12-27`, as the program wrote it, run read-only on Baobab
(`shared-cpu`, job 15441215) from 5e742ce; its `COMMIT` names the source,
the inputs and their signatures. `check_units.csv` is left out and stays in
`$R/summaries-5e742ce-20261227/s4/`. The chain rule's part (Table S4-a,
Figure S4-b) and the recalibration arm are final, apart from a pending
recal fill of about 15 minutes. Every vine row is the averaged vine (the
mixture) and will be replaced after vm2's one-direction and all-orders
pass (driver `~/s4onedir` on text-analytics-vm2, ending about January
1-3). The later S4 summary supersedes this folder, and the commit that adds
it removes this one (`git rm`), so S4 has one folder again at the end.

**Committed, Table S4-c with the vine averaged over its orders:**
`summaries/s4c_2026-12-30/`, from a0a5247 (#169; Baobab, job 15464061), with S1
and the simplified-vine part alone, `--paper-vine orders` and the refits of both
sides (`--added`). **Read it instead of the `table_s4c*.csv` of `s4_2026-12-27`**,
which hold the averaged vine. The full S4 summary replaces it.

- `table_s4c.csv`: non-simplified less simplified vine, TabPFN, d = 10,
  n = 1000, ten replicates. The non-simplified vine is the closer to the truth on
  both processes, also on the simplified one:

  | process | score | mean | SE | 95% t interval |
  |---|---|---|---|---|
  | non-simplified (`nsvine`) | joint | -0.1305 | 0.0104 | -0.154, -0.107 |
  | non-simplified | copula | -0.1252 | 0.0096 | -0.147, -0.104 |
  | simplified (`vine`) | joint | -0.1093 | 0.0077 | -0.127, -0.092 |
  | simplified | copula | -0.1050 | 0.0070 | -0.121, -0.089 |

- `table_s4c_intervals.csv`: the same from the cells, without npcc, with the
  intervals and `clear`, for the vine averaged over its orders, the one-direction
  vine and the averaged vine, on all replicates and on those whose members have
  the same structures in both runs (seven on the simplified process; see "Same
  structures", #159). All 24 rows are negative and clear.
- `table_s4_vines.csv`: the three versions of the simplified vine side by side.

**Committed, Table S4-a with the vine averaged over its orders:**
`summaries/s4a_2026-12-31/`, from a245904 (#169; Baobab, jobs 15489381 and
15489382), with S1, the in-sample part and the 5-fold part alone and the refits of
all three (`--added`). It is `s4a_2026-12-30` made again with Nori's ten-fold vines
at d = 5 on all ten replicates, and replaces that folder; every other row is the
same. **Read it instead of the `table_s4a*.csv` of
`s4_2026-12-27`**, whose vine is the averaged one; the chain rule's rows are the
same. The full S4 summary replaces it.

- `table_s4a.csv`: the paper's vine alone. Each comparison is a training less
  another, positive where the first is the farther from the truth:
  `insample-folds10`, `insample-folds5` and `folds5-folds10` (the older table has
  `folds10-folds5`). `clear` is whether the 95% t interval leaves zero out. A row
  that lacks a unit is blank, `status` incomplete: Nori's vine against 10 folds at
  d = 10, not computed by decision. The vine, mean (SE)
  over ten replicates:

  | learner | d | n | in-sample less 10 folds, joint | copula | 5 less 10 folds, joint | copula |
  |---|---|---|---|---|---|---|
  | TabPFN | 5 | 500 | 0.078 (0.012) | 0.038 (0.011) | 0.002 (0.003)* | 0.006 (0.003) |
  | TabPFN | 5 | 2000 | 0.014 (0.002) | 0.004 (0.002)* | 0.000 (0.001)* | 0.001 (0.001)* |
  | TabPFN | 10 | 500 | 1.413 (0.225) | 1.192 (0.189) | 0.424 (0.049) | 0.437 (0.053) |
  | TabPFN | 10 | 2000 | 0.082 (0.006) | 0.044 (0.006) | 0.059 (0.010) | 0.067 (0.010) |
  | TabICL | 5 | 500 | 0.103 (0.020) | 0.095 (0.011) | 0.008 (0.003) | 0.012 (0.003) |
  | TabICL | 5 | 2000 | 0.015 (0.004) | 0.020 (0.004) | 0.002 (0.001) | 0.001 (0.001)* |
  | TabICL | 10 | 500 | 0.846 (0.100) | 0.796 (0.067) | 0.705 (0.083) | 0.713 (0.088) |
  | TabICL | 10 | 2000 | 0.204 (0.037) | 0.252 (0.050) | 0.115 (0.013) | 0.107 (0.013) |
  | Nori | 5 | 500 | 2.129 (0.147) | 2.117 (0.138) | 0.010 (0.002) | 0.012 (0.003) |
  | Nori | 5 | 2000 | 2.173 (0.118) | 2.292 (0.137) | 0.0005 (0.0004)* | -0.0002 (0.0004)* |

  \* not clear. At d = 10 the vine on 5 folds loses much of what 10 folds gain,
  and in-sample less 5 folds is clear there only for TabPFN at n = 500 (both
  scores) and for TabICL at n = 2000 (copula score). Nori loses far more in-sample
  than the two others, and almost nothing with 5 folds in place of 10.
- `table_s4a_onedir.csv`: the same with the one-direction vine, an earlier version
  of the paper's, for every learner and size, Nori at d = 10 included.
- `table_s4a_unclipped.csv` and `table_s4a_onedir_unclipped.csv`: the joint score
  without the test points that either cell of a pair clamps. No verdict of the vine
  changes; the chain rule's in-sample effect with TabPFN at n = 2000 is no longer
  clear, at either d.
- `s4a_refit_shifts.csv`: how far refitting the vine moves its score, by training,
  learner, d, n and score. A single in-sample vine of TabPFN or Nori can change by
  0.5 or more with the type of GPU, so only means over the replicates are cited.
  One entry is flagged (Nori, in-sample, d = 5, n = 500); its `COMMIT` names the
  repeat on the stored card type that the rule for flagged entries asks for.

- **Table S4-a**: three trainings at k = 1 of the vine and of the chain
  (`decomposition`), each complete, margins and copula alike. "In-sample"
  is 1 fold for both (`insample`, the `pit` cells' own vine or chain,
  pit_folds 1); "10 folds" is 10 for the h-functions alone, the margins
  kept at 5 (`folds10`, S1's `vine-folds10` first member, from the copy
  of each cell collect reads, so a rerun's where it supersedes); "5 folds"
  is 5 for both (`folds5`, the `pit5` cells' vine or chain). The chain
  reads the margins' transforms alone, which the 10-fold training leaves
  at 5 folds, so its `folds10` is S1's own chain (first order) and its
  `folds10-folds5` sets two fits of one training side by side. Arms are
  picked by label and pit_folds, and each decomposition is paired on its
  own units, under the same columns.
  `table_s4a.csv`: each `comparison` (`insample-folds10`,
  `insample-folds5`, `folds10-folds5`) paired over the units both its
  trainings hold, with `units` per row and both levels (`left_mean`,
  `right_mean`) on those same units; `not_run` counts the group's units
  without one of the two by design (Nori at d = 10 has no 5-fold run,
  `status = not run`), `missing` those lacking a cell that should exist.
  `table_s4a_trainings.csv`: the three levels on the units all three hold,
  which leaves Nori at d = 10 out of all three. `table_s4a_units.csv`:
  every unit some training lacks, `held` / `missing` / `not run` in each.
  `table_s4a_pit_sd.csv`: the spread of each margin's training transforms
  by pit_folds (uniform: 0.289).
- **Figure S4-b**: `figure_s4b.csv`, KL against the mixture size `k`: k = 1
  to 5 from S1's stored members, 6 to 10 from the K = 10 slice, both over
  the replicates S1 and the slice share, so one curve averages one set.
  `s4b_agreement.csv` is `npcc.experiments.study.compare.member_agreement`
  of the slice's members 1-5 against S1's, the largest |difference| of the
  stored log ratios per cell and arm.
- **Table S4-c** (non-simplified - simplified vine): `table_s4c.csv`, S1's
  vine less the simplified vine, paired per replicate, and
  `table_s4c_mass_corrected.csv` and `table_s4c_mass_cv_corrected.csv`
  (the simplified-vine run has no chain, so its control-variate entries are
  empty); `mass.csv` gives the simplified vines' masses.
- **Recalibrated independence in S1** (supplement): `table_s4_recal.csv`,
  from S1's cells, by DGP, d, n, backend and metric: recal's KL and,
  paired by replicate, `recal - independence`, `chain - recal` and `vine -
  recal` (`quantity`), the vine being the adopted `vine-folds10`. A group
  enters where every one of its cells holds recal; where only some do, it
  is left out with a warning. Recal was added to S1's TabPFN cells at n =
  1000, d = 5 and 10, all three DGPs, replicates 0-9 (60 cells), in place,
  with config `study_s1_tabpfn_nori.toml` and

  ```bash
  npcc-study --config configs/study_s1_tabpfn_nori.toml --out <S1 dir> \
    --add-arm recal --skip-arms vine [--refit-margins] --device cuda \
    --reps <rep> --shard <pos>/36
  ```

  `--skip-arms vine` leaves the vine pending where a cell holds it so;
  `--refit-margins` is for a cell that stores no copula data, and stops
  where the refit moves its summed margin KL by more than 0.005.
  - Baobab, `$R/s1`, replicates 5-9 (30 cells), one task per cell
    (`recal-cell.sbatch`, shared-gpu): jobs 15411407-15411434 from dc9199a
    on the cells' stored margins, each after its cell's own chain-only
    task; 15411598 and 15411599 from 7a1d7c4 on refit margins (mixture
    and vine, d = 5, replicate 5, cells finished before the add-arm
    runner; moves +9.2e-6 and +1.9e-7).
  - vm2, `~/rx/npcc/results/s1`, replicates 0-4 (30 cells), from 7a1d7c4
    (`~/recal-vm2.sh`, run per replicate by `~/recal-vm2-watch.sh` once
    the replicate's six cells are done; each key is appended to
    `~/recal-vm2.done`). Mixture, d = 5, replicate 0 was refit (move
    -5.5e-18); the others hold their copula data.

## S4-d, constant dependence (supplement)

S4-d's truth is S1's simplified vine with every edge's shape set to the
constant one, r(s) = 1/2, so that no pair copula depends on the
covariates; the margins still move with x1 and x3. Config
`study_s4d.toml`: TabPFN at d = 5 and 10, n = 1000, 10 replicates, the
chain, the 10-fold vine (`vine-folds10`) with its one-direction density
(`vine-folds10-onedir`) and the independence copula, 20 cells.

**Pairing with S1.** The DGP `cvine` is `kind = "vine"` with
`constant_dependence = true` and `seeds_from = { label = "vine", kind =
"vine" }`, under `seed_name = "s1"`: its truth, training, test and member
seeds are those of S1's vine cell of the same d and replicate (S1's base
seed, 317). `draw_vine_dgp` draws the shapes before replacing them, so
replicate r has S1's structure, families, rotations, margins, training
covariates and uniforms, and test covariates and uniforms; only the
responses differ, through the copula. `tests/experiments/test_study_s4d.py`
checks this against `study_s1.toml` replicate by replicate, and the
summary refuses a cell whose recorded seeds are not its S1 cell's.

```bash
npcc-summary s4d --in s1=$R/s1 --in s1=$R/s1-folds10-rerun \
  --in s1=$R/s1-vm2 --in s1=$R/s1-vm2-folds10-rerun \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun --in s4d=$R/s4d \
  --adopt vine-folds10 --arm vine-folds10-onedir --out summaries/s4d \
  --config configs/study_s4d.toml
```

**With the constant copulas.** S4-d's are fitted on vm2 right after its
run, by `scripts/paper/constant_copulas/s4d_vm2.sh
~/rx/npcc/results/constant-s4d-<date>` (the constant pass on
`~/rx/npcc/results/s4d`, with `--adopt vine-folds10` and the true
transforms drawn again from `configs/study_s4d.toml`), and copied to
Baobab as `$R/constant-s4d-<date>`. Each part reads its constant passes
beside its cells (`--constant LABEL=DIR`), S1's as S1's command does:

```bash
npcc-summary s4d --in s1=$R/s1 --in s1=$R/s1-folds10-rerun \
  --in s1=$R/s1-vm2 --in s1=$R/s1-vm2-folds10-rerun \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun --in s4d=$R/s4d \
  --constant s1=$R/constant-20261226/s1 \
  --constant s1=$R/constant-20261226-s1vm2 \
  --constant s1=$R/constant-20261226-s1vm2-b \
  --constant s4d=$R/constant-s4d-<date> \
  --adopt vine-folds10 --arm vine-folds10-onedir --arm constant \
  --out summaries/s4d --config configs/study_s4d.toml
```

- **Table S4-d**: `table_s4d.csv`, by d, n, backend, metric and
  `comparison`, each `B - A` for two arms both studies hold, `A` first in
  the order chain, one-direction vine, averaged vine, independence, then
  every other arm by name (the constant copulas, once their scores are
  read): a positive value says `A` is the closer to the truth. `quantity`
  is `s4d` and `s1`, the comparison paired within a replicate in each
  study, and `s1 - s4d`, its difference across the two paired by
  replicate. `beyond_2se` says whether the mean is more than two SE from
  zero: on `s1 - s4d` rows of a constant copula less a conditional arm,
  the plan's condition for putting S1's gain down to the covariates.
  `table_s4d_arms.csv`: each arm's divergence in each study on the units
  both hold. The averaged vine is read raw, with no mass correction.
- `s4d_reps.csv` gives S4-d's replicates, those S1 lacks (the summary
  refuses them unless `--allow-partial-s1`) and those whose seeds differ
  from S1's (always refused).
- **Without the clipped points**: `table_s4d_unclipped.csv` repeats
  `table_s4d.csv`'s comparisons of the joint KL, each cell without its
  clipped test points, the same for every arm of the cell, under
  `table`; `s4d_clip_share.csv` gives the share per `study` (`s4d`,
  `s1`), d and backend, over the cells paired.
- The constant copulas (constant vine, Gaussian copula, TLL vine) are
  fitted on the CPU from each cell's stored training pseudo-observations
  (`s4d_vm2.sh`, above); their rows enter the comparisons as arms of their
  own, by label, once they are in the cells' scores.

## The vine's h-function folds: the screen (supplement)

`summaries/vine_folds_screen_2026-12-24/` records why the vine's pair
copulas may cross-fit their h-functions over more folds than the margins
(`TRAININGS` in `npcc.experiments.study.runner`: `folds10`, `folds20`;
opt-in by arm label, the study's training unchanged). S1's TabPFN vine at
d = 20 had a copula KL of 17.70, against 7.49 for independence and 1.88 for
the chain.

- **Cause.** Each tree after the first is trained on the previous tree's
  out-of-fold h-values, which come from fold models fitted on 4/5 of the rows,
  and evaluated at test on h-values from the fit on all rows. The fold models'
  errors and the full fit's agree only in part: overall normal-scale correlation
  about 0.5 between the full fit and a fold model (0.50-0.53) and about 0.2
  between fold models (0.18-0.22), at d = 10 with 5 folds (`error_corr.csv`).
  Deeper trees are therefore trained on noisier, more spread arguments than they
  meet, and they also learn the fold models' particular errors as if they were
  signal, which the full fit does not repeat at test. The mismatch compounds
  with depth: on an independence truth (`null_*.csv`) the vine's KL is 0.012,
  0.097 and 9.60 at d = 5, 10, 20, the chain's 0.016, 0.012 and 0.066, and at
  d = 20 almost all of it is in trees 6-18. More folds help because they bring
  the fold models closer to the full fit, leaving fewer fold-specific errors to
  learn (correlations 0.61-0.65 and 0.40-0.45 with 10 folds).
- **Checks that cleared other causes**, with `cpu_checks.py`,
  `folds_check.py` and `diag.py pair`: the conditioning columns of every
  edge match the data; a vine of the DGP's exact pair copulas reproduces the
  truth's density (KL 0 at d = 5 and 10); the out-of-fold rows line up with
  their observations; a single pair with up to 22 conditioning features
  stays near the truth (KL <= 0.0025).
- **Stage 1** (null, d = 10, seeds 0-2, 2048 test points;
  `stage1_candidates.csv`, `stage1_null_d10_arms.csv`,
  `oracle_2x2_null_d10.csv`): rule (i) of `report.txt`. Only 10 and 20 folds
  pass (1.10x and 0.96x the chain); rank-transformed pseudo-observations,
  in-sample h-values, fold-averaged h-functions, another fold draw and each
  single fold's models fail. The oracle 2 x 2 crosses estimated and true
  conditional PITs as the deeper trees' training and test arguments; its
  entries are vine KLs over the three seeds, against 0.017-0.029 for the
  chain: estimated on both sides, the vine as it runs, 0.051-0.089;
  estimated training and true test arguments, 0.016-0.034; true on both
  sides, 0.027-0.031, level with the chain; true training and estimated
  test arguments, 0.37-0.76.
- **The d = 20 null** (`null_d20.csv`): vine 9.99, 10 folds 0.587, 20 folds
  0.107, chain 0.059. The d = 20 true-structure oracles of S1's cell
  (`oracle_cell_d20_r0.csv`) show the same split as the null.
- **Stage 2** (`configs/study_vd_stage2_{tabpfn,tabicl}.toml`, reps 10-12,
  which S1 does not draw, under S1's name and seeds; `cells.csv`,
  `rule_ii.csv`, `rule_iii.csv`): every cell is computed without the vine
  (`--skip-arms vine`), then `vine` and `vine-folds10` are added on the
  stored margins (`--add-arm vine:folds10`), so the arms differ in the folds
  alone. `vine-folds20` is added to the d = 10 cells by `add_d10.py`, which
  limits `add_arms` to d = 10. The d = 20 cell (`study_vd_stage2_d20.toml`,
  rep 10) carries all three, and `cell_d20_r10_trees.csv` is its per-tree
  table from a refit outside the runner (`diag.py cell --rep 10`, 2048 test
  points; diagnostic). Nori's d = 10 vine cell (`study_vd_stage2_nori.toml`,
  rep 10) is a separate row; `single_cells.csv` pairs the arms of the d = 20
  and Nori cells by test point.
- **Results.** 10 folds pass rules (ii) and (iii): at d = 10 the copula KL
  falls by 0.337 (SE 0.041) for TabICL and 0.195 (SE 0.032) for TabPFN, at
  d = 5 it moves by -0.002 and +0.001 (within 2 SE), and the K = 1 cell costs
  1.09-1.25x. 20 folds gain a further 0.027 (TabICL) and 0.013 (TabPFN) at
  d = 10, more than 2 SE, but the TabICL cell costs 1.75x the original
  (vine arm 1.84x), past rule (iii). In the d = 20 cell the copula KL is
  15.35 (vine), 3.44 (10 folds), 2.18 (20 folds), 2.01 (chain) and 8.54
  (independence); 20 folds cost 1.47x. Nori's d = 10 cell: 1.063 (vine),
  0.821 (10 folds, paired SE 0.004), 0.948 (chain). The choice between
  trainings is the authors' (npcc-paper PR #8); `TRAININGS` only makes each
  one available by label.
- **Commands.** The job scripts are in
  `scripts/paper/vine_folds_screen/` (`job.sbatch` and `job_vd.sbatch` for
  `diag.py`, `stage2*.sbatch` for the study runs), with the job ids and
  sources in `COMMIT`. Then, on a CPU,
  ```bash
  python scripts/paper/vine_folds_screen/tables.py \
    --diag /srv/beegfs/scratch/users/v/vattert/vine-d20-check \
    --stage2 $R/vd-stage2 --summary summaries/vine_folds_screen_2026-12-24
  ```
  The diagnostic scripts are committed as they ran, apart from naming the
  rule of one `noqa`, renaming one variable codespell reads as a typo, and
  formatting them with ruff (as are `scripts/paper/tabicl_repro/`'s), which
  leaves their parsed programs unchanged;
  they are not held to the library's lint rules.

## Constant copulas: the references and their criterion (main text and supplement)

Constant (unconditional) copulas test whether the copula has to be
conditional (npcc-paper PR #8, "Constant copulas"). The three are in
`npcc.experiments.constant`, fitted once per cell on the training
pseudo-observations the other arms get (S1 and S2: the n cross-fitted
PITs; S3 and A1: every step before the test period with all d PITs, after
the warm-up). Nothing is refitted within the test period. Both vines are
fitted and evaluated by one recursion, `TreeVine`, tree by tree over the
given structure: each pair copula is selected by `pyvinecopulib.Bicop` on
its edge, every argument of every tree is clipped into `[1e-6, 1 - 1e-6]`
(`EPS`, the default `eps` of `FitControlsRosenblattBicop`, the clamp of
the chain's and the vine's pair copulas), and the pairs' log densities
are added. pyvinecopulib's own recursion clamps at `1e-10` and multiplies
densities; where no clamp acts the two agree (tested against
`Vinecop.from_data` and `Vinecop.pdf`). The recalibrated PITs are clipped
as well; the uniforms a draw is made from are not. The test points with a
transform outside that interval are the same for every copula of the
cell, the chain's and the vine's included, and are stored for the
summary to count and to mask:
- S1-S3, per cell and constant arm, in `arms`: `clipped_fitted` and
  `clipped_true`, the test points with a coordinate outside, at the
  margins' and at the truth's transforms (`clipped_true` missing where the
  true transforms are not known);
- S1-S3, per test point, in the constant arms' `pointwise` rows: `clipped`
  and `clipped_true`, the same flags by `test_index` (a recalibrated arm's
  flags are those of `V`);
- A1, per test day, in `constant_log_scores`: `clipped`; per cell, in
  `constant_checks`: `clipped_test_days`.

A density of zero or one that is not finite is counted (`nonfinite_*`)
and enters the scores as it is, never floored. So is a pair density at
pyvinecopulib's floor, the smallest normal `float64` (log about -708),
counted for the two vines at the test points and on the training rows:
in S1-S3's `arms`, `floor_fitted`, `floor_true`, `floor_train` and
`nonfinite_train`; in A1's `constant_checks`, `floor_<arm>`,
`floor_train_<arm>` and `nonfinite_train_<arm>`. Every fitted pair copula
of the two vines is stored: member, tree, edge, family, rotation and
parameters, the TLL vine's family alone (S1-S3: each cell's
`constant_pairs` table, gathered at the output's root; A1:
`constant_pairs`), and the distinct parametric ones as
`constant_pairs_parametric.csv` (`family, rotation, p1, p2, p3`, the
families named as in `pv.BicopFamily`, TLL and independence left out),
which an exact-density check reads.

- **The constant vine** (`constant-vine`, main tables): the equal-weight
  mixture of simplified vines on the cell's vine-arm structures, at most
  five (all three at d = 3), without covariates. Each pair family is
  selected among `FAMILIES`, pyvinecopulib's default families without the
  four BB families (below), parametric and TLL, by `SELECTION_CRITERION`. The criterion is an explicit argument everywhere,
  and every output records it.
- **The Gaussian copula** (`constant-gaussian`, main tables): the
  correlation of the normal scores.
- **The TLL vine** (`constant-tll-vine`, supplement, densities only): TLL
  pairs on the first (Dissmann's) structure. S2's table uses it, so every
  study shares one implementation; its clip at `1e-6` is the one the S2
  runner's own TLL vine used.

**The criterion.** The screen
(`scripts/paper/const_copula_screen/const_copulas.py`, committed as it ran
on 2026-12-25, with its logs `orch_const_a.log` and `orch_const_b.log`)
compared the candidates on 30 synthetic truths, by divergence at the true
PITs. Its `bic1` and `bic5` candidates set no `selection_criterion`, so they
used pyvinecopulib 1.0.0's default, `"aic"`: the screen compared AIC vine
fits with the TLL vine and the Gaussian copula, not BIC ones.
`screen_criteria.py` reruns it with the same truths and seeds, every
criterion named: `aic1`/`aic5` are the screen's `bic1`/`bic5`, and
`bic1`/`bic5` are true BIC fits. `rule.py` applies the plan's rule (PR #8
at 6eeb750), fixed before the rerun was read:
- per truth, `bic5 - aic5`, averaged over n for the i.i.d. truths;
- per stratum (process x d), the mean over truths, with weights 2 for each
  of the six i.i.d. strata and 1 for each of the two series strata;
- the estimate `sum w mean / 14`, with SE `sqrt(sum w^2 s^2 / m) / 14`;
- BIC only if the estimate is below -2 SE, AIC otherwise.

**Result: AIC** (`rule.txt`). BIC - AIC = +0.0043, SE 0.0027, against a
threshold of -0.0055; the mean difference is positive in all eight strata.
The rerun's `aic1`/`aic5` give back the screen's logged `bic1`/`bic5` in
all 14 groups within 0.0005, the logs' rounding (`reproduced.csv`), which
confirms that the screen's "bic" was AIC. No training or test point of the
screen's truths lies outside `[1e-6, 1 - 1e-6]`, so its clip at `1e-10`
does not bear on the rule. `SELECTION_CRITERION = "aic"` in
`npcc.experiments.constant` writes the result out, so that no change of
pyvinecopulib's default can change it. The per-truth differences are also
in `scripts/paper/const_copula_screen/truths.csv`.

**The corrected evaluation (2026-12-26).** The first S1 pass
(`$R/constant-20261225`, job 15430491) gave the constant vine non-finite
log densities in a quarter of the cells. Every one was NaN. All came from
pyvinecopulib 1.0.0's BB1, rotated by 270 degrees, with its first
parameter at about 0, at arguments inside `[1e-6, 1 - 1e-6]`. Its density
there is NaN, and `Bicop.select` skips a point whose density is NaN, so
the broken family won the selection. Experiments found more such cases in
BB1, BB6, BB7 and BB8: NaN, a density at the floor of `float64`, wrong
finite values, and a BB8 h-function of 1 where the exact one is `1e-5`.
`reproducer.py` prints each case beside its exact value (`exact_bb.py`,
300-digit arithmetic), for upstream. That pass is superseded and is not
read.

The coordinator fixed the rules before the corrected screen ran:
1. The four BB families leave the candidates in every study, unless the
   averaged constant vine without them is worse by more than 2 SE than
   with them, under AIC.
2. Then AIC against BIC on the remaining list, by the plan's rule.

`screen_corrected.py` draws the screen's 30 truths (48 fits) again and
fits and evaluates every vine with `TreeVine`. "With the BB families"
means pyvinecopulib's fits as they are, with a BB pair's library value
replaced by its exact one wherever the library's is broken: a density
that is not finite or at the floor, or an h-function that is not finite
or at 0 or 1. `rule_corrected.py` applies both rules (job 15430883, 16
CPUs, 11 min):
- **Rule 1, BB out.** Without minus with = +0.0008, SE 0.0009, against a
  threshold of +0.0019.
- **Rule 2, AIC.** BIC - AIC = +0.0059, SE 0.0026, against a threshold of
  -0.0051.
- **Counts.**
  - Without the BB families: no training or test point has a pair log
    density that is not finite or at the floor.
  - With them: one NaN training row (one fit). The AIC fits hold 824 BB
    pairs (46 of 48 fits), the BIC fits 241 (37 fits). One h-function value
    was replaced, and it was wrong, in one AIC fit; no density was.
  - A finite library value away from the floor was kept, so a wrong one is
    not counted.

`summaries/const_copula_screen_corrected_2026-12-26/` holds:
- `fits.csv`, `truths.csv` (per truth, both differences), `strata.csv`,
  `groups.csv`, `counts.csv`, `rule.txt`;
- `pairs_parametric.csv`: the distinct parametric pair copulas of the
  final list's AIC and BIC fits;
- `pairs_parametric_aic.csv`: the AIC fits' alone, for the exact-density
  check;
- `COMMIT`.

```bash
CUDA_VISIBLE_DEVICES="" python scripts/paper/const_copula_screen/screen_corrected.py SCREEN 16
python scripts/paper/const_copula_screen/rule_corrected.py SCREEN summaries/const_copula_screen_corrected_2026-12-26
python scripts/paper/const_copula_screen/reproducer.py
```

`summaries/const_copula_screen_2026-12-25/` holds:
- `fits.csv`: one row per fit;
- `truths.csv`, `strata.csv`, `groups.csv`: the 14 groups, with each group's
  winner;
- `rule.txt`;
- `reproduced.csv`: the rerun's AIC beside the screen's logged "bic";
- `mass.txt`;
- `COMMIT`.

Commands (CPU):

```bash
# the rerun: one shared-cpu job, 8 cores ($R/wsconst-screen-20261225/screen.sbatch)
CUDA_VISIBLE_DEVICES="" python scripts/paper/const_copula_screen/screen_criteria.py fits.csv 8
python scripts/paper/const_copula_screen/rule.py fits.csv summaries/const_copula_screen_2026-12-25
python scripts/paper/const_copula_screen/mass.py summaries/const_copula_screen_2026-12-25/mass.txt
```

**Mass.** `mass.py` fits the constant copulas on the screen's first d = 3
series truth. It integrates them over the cube by Gauss-Hermite in normal
scores (60^3 nodes) and by the midpoint rule (100^3), the TLL vine's TLL
pairs included. The Gauss-Hermite masses are 1.000006 for the BIC vine,
1.000028 for the AIC vine, 1.000032 for the TLL vine and 1.000000 for the
Gaussian copula. The midpoint rule misses the corners and
gives 1.0002-1.0028. `tests/experiments/test_constant.py` checks the same
on every test run.

**S1, S2, S3.** The constant arms are added to finished cells, never
writing into the run, from each cell's `pseudo_obs.npz` (`train`, `test`
and, where known, `test_true`) or else its `copula_data.npz`. The cells
are chosen as `npcc-summary` chooses them. The summaries read each output
folder with `--constant OUT` and `--arm constant` (the S1 and S2 commands
above), the constant rows beside the cells the `--in` folders give,
never a copy in a cell's place; the constant arms are
densities, so no mass of theirs is estimated or corrected for, and
their pass's clip flags (`pointwise`'s `clipped`) mark the points the
sensitivity check leaves out:

```bash
python -m npcc.experiments.study.constant --in $R/<run> [--in $R/<rerun> \
  --supersede $R/<run>=$R/<rerun> --adopt vine-folds10] \
  --config configs/<study>.toml --base-seed 317 --out $R/<run>-constant
npcc-summary <study> ... --constant $R/<run>-constant --arm constant
```

`--config` and `--base-seed` draw the true test PITs again, checked against
the truth's copula log density stored in `points`, where a cell did not
store them. Without them a cell gets the joint divergence alone. In S3 a
cell holding `recal_pits.npz` (`train`, `test`, `test_true`: `V = F(U | Z)`
under recalibrated independence) and the `recal` arm also gets
`constant-recal-vine` and `constant-recal-gaussian`, whose density is
recal's times `c(V)`. The arms are `constant-*` (decomposition
`constant`); `constant.json` lists the cells written, those left out and
the criterion. `--pseudo-obs ROOT` reads each cell's transforms from the
root `npcc-summary --pseudo-obs` wrote (and leaves out a cell it lacks, or
one written from another run folder); `--d` keeps some dimensions.

The jobs, in `scripts/paper/constant_copulas/`:
- `baobab.sbatch SRC OUT COMMIT [D]`: S1 at the dimensions `D` ("5 10"
  by default; "20" for the d = 20 job, once their pseudo-observations are
  written), then S2 when `D` holds 5, from
  `$R/pseudo-obs-20261225/{s1,s2}`, with the summaries' `--in`,
  `--supersede` and `--adopt` (shared-cpu, 16 CPUs, 32 GB). vm2's cells,
  whose transforms stayed on vm2, are left out and listed in
  `OUT/s1/constant.json`. A vm2 folder (`$R/s1-vm2`,
  `$R/s1-vm2moved-nori-d10`, `$R/s1-vm2-folds10-rerun`) is read only if
  it holds a `cells` folder, and a `--supersede` pair only if both of its
  folders do, as in the pseudo-observations job: before vm2's copies
  reach Baobab, the job reads Baobab's folders alone instead of failing
  (job 15430484 failed so; 15430491 ran guarded).
  After the corrected evaluation, the pass was run again in full into
  `$R/constant-20261226` from 102ec49 (S2: job 15430970, 180 cells; S1 at
  d = 5 and 10: job 15430971, 405 cells), with the package
  `$R/constant-20261226-package` (`s1.sbatch`, `s2.sbatch`, their logs);
  `$R/constant-20261225` is superseded and not read.
- `s1_vm2.sh OUT EXCLUDED`: vm2's S1 cells on vm2, inside the agents'
  slice, with the true transforms drawn again from
  `configs/study_s1_tabpfn_nori.toml`. `EXCLUDED` lists the keys Baobab
  covers (its `written`, and `$R/s1-vm2moved-nori-d10`'s cells). Its
  first pass, from 102ec49, wrote 55 cells into vm2's
  `~/rx/npcc/results/constant-20261226-vm2`, read from
  `~/rx/npcc/results/s1` and copied to `$R/constant-20261226-s1vm2`.

**The same-card rebuild.** The constant pass reads each cell's transforms
from the pseudo-observations, and leaves out a cell whose
pseudo-observations were written from another run folder than the copy
it chose. `$R/pseudo-obs-20261225/s1` was written without
`$R/s1-rebuild-samecard`, so its two cells (mixture, d = 10, n = 1000,
rep 5; TabPFN and Nori) hold the A100 copy's transforms. The official
pass, which also leaves the rebuild out, fits the constant copulas on the
A100 copy, consistently. The S1 command reads the rebuild's cell and,
beside it, those constant rows: the rebuild kept the stored margins, so
the copy's chain and independence scores are the rebuild's and the copy
is read. The rebuild's own pass is read in its place where it has run.
Adding the rebuild to the constant pass alone, without new
pseudo-observations, would leave its cells out of the pass (listed in
`constant.json`). `samecard.sbatch` runs the
two steps for one cell: the pseudo-observations of every finished cell
of `$R/s1-rebuild-samecard` into `OUT/pseudo-obs/s1` (the pass's
check must pass), then the constant pass on that root for `KEY` alone
(`--cells`) into `OUT/s1`. Run it from an archive with its `COMMIT`
(shared-cpu, 2 CPUs, under 30 minutes):

```bash
K=iid__mixture-4db11428.6b53d86b__d10__n1000
cd $R/constant-samecard-logs
# TabPFN (job 15431105, from 102ec49: both cells' checks pass)
sbatch $SRC/scripts/paper/constant_copulas/samecard.sbatch $SRC \
  $R/constant-samecard-20261226-tabpfn COMMIT ${K}__tabpfn-quantiles__pf5__r5
# Nori, once its rebuild (job 15424454) has finished
sbatch $SRC/scripts/paper/constant_copulas/samecard.sbatch $SRC \
  $R/constant-samecard-<date>-nori COMMIT ${K}__nori__pf5__r5
```

The S1 command with the constant copulas then reads each output folder
`O` with `--constant O/s1 --supersede $R/constant-20261226/s1=O/s1`: both
constant folders hold the cell, and the pair says which is read.
TabPFN's first such folder, `$R/constant-samecard-20261225-tabpfn` (job
15430591, from fdcf14c), fitted the constant vine with the BB families
before the corrected evaluation; it is superseded by
`$R/constant-samecard-20261226-tabpfn` and not read. That folder's
non-constant rows are the rebuild's own, value for value.

**A1.** `npcc-application constant` adds the constant copulas to the
finished cells, from `predictions.npz` and `draws.npz`, writing only into
`--out`:
- the log score on every test day (`constant_log_scores`);
- 100 draws at each of the 52 scored dates from `common_uniforms`, for the
  constant vine and the Gaussian copula: the choice picks the vine's member, the levels go through the copula's
  inverse Rosenblatt transform, and the draw goes through the margins'
  quantile function. The draws are scored as the other arms are (energy,
  both variogram scores, the derived CRPS), with their own margins and
  under the independence arm's (`constant_draw_scores`, `margins`);
- `summary_added_after_l365_constant_{paired,station_scores,checks}`, which
  `npcc-summary a1` passes through as `a1_added_after_l365_constant_*`.
  These pair the constant copulas with the vine mixture the cells stored,
  which is the AVERAGED vine (`vine-mixture-averaged`) once the
  one-direction pass is read, so they are not the main comparison and are
  not cited for it. The constant copulas less the one-direction vine
  mixture are `table_a1a_supplement.csv` (every test day) and
  `table_a1a_rh_lt100.csv` (without the days at 100% relative humidity).
  The checks' `training_days_with_pseudo_obs` is the training days with
  pseudo-observations, the days the constant copulas are fitted to: every
  training day but each station's first 65 (`min_history` 64 and one
  pending row), which have no forecast and so no PIT. At L = 365 that is
  178,492 = 187,007 - 131 x 65, 65 at every station (at 11 stations the
  65 span up to 76 calendar days, around missing observations). It is not
  the case counts' `training_days`.

The margins' quantile function is the read-out's `QuantileTable`, rebuilt
from the stored quantiles at TimesFM's knots (0.1 to 0.9, `--knots`) with
no smoothing, no slope floor and no clip at the margin's `eps` (a stored
knot may lie beyond it, as RH 99.99990% at s094's 0.9 knot). Two checks refuse a cell before any
score: the rebuilt table must give back all 239 stored quantiles of every
test day within `1e-9 (1 + |q|)`, and the independence copula sent through
the same path must give back the independence arm's stored float32 draws
within `1e-5 (1 + |x|)`. `--check-only` runs these two checks alone on
every selected cell, reading no score and writing nothing, and exits 1
unless all pass. The final both-L job,
`scripts/paper/a1_additions/job.sbatch`, runs the stage after `collect`:

```bash
npcc-application constant --config $R/a1-prepared/application_a1.toml \
  --backend timesfm --format csv --run $R/a1-timesfm-20261224 \
  --out OUT/constant --require-complete \
  --knots 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 --workers 4
```

**Samplers.** `constant_samplers(u_train, structures)` (S1, S3) and
`npcc.experiments.application.constant.constant_samplers_at(cell_dir)` (A1;
the configuration from `NPCC_A1_CONFIG`) give `constant-vine` and
`constant-gaussian` as maps from rows of uniforms to draws (`n_uniforms`,
`simulate(n, uniforms)`: the `d` levels, then, for the vine, the member's
choice), for the figure of Kendall's tau.

## TabICL's reproducibility on one card (supplement)

`summaries/tabicl_repro_2026-12-24/` (`pairs.csv`, `runs.csv`, `runs.tsv`,
`report.txt`, `COMMIT`): one d = 10, K = 1 TabICL vine cell fitted five
times on text-analytics-vm2, with and without the shared network of #124,
and with TabICL's free-memory reads pinned or not. Pinned, shared and private
are bit-identical; unpinned, a run that started beside another job's memory
differs by up to 0.060 per point, because TabICL sizes its batches from the
free GPU memory. Table: `python scripts/paper/tabicl_repro/table.py --root
<run folders> --runs summaries/tabicl_repro_2026-12-24/runs.tsv --summary
summaries/tabicl_repro_2026-12-24`.

## CPUs per run, and exact refits

`summaries/run_settings_2026-12-27/`: `settings.csv`, for every run its jobs,
cards, source, venv, launcher, CPUs, thread variables, `HF_HUB_OFFLINE`,
learners and evidence; `cpu_test.csv`, one S1 cell refitted under other
settings, and `cpu_test_d10.csv`, one at d = 10 (`cpu_test_d10.py`);
`d20_vine_cpus.csv`, the CPUs, card and job of each d = 20 vine of replicates
5-9, and `d20_cells_3cpus.csv`, the ten of them fitted with 3 CPUs;
`insample_refits.csv`, refits of S4's in-sample cells (`insample_refits.py`),
and `hash_column_test.csv`, a test of the learners' hash column
(`hash_column_test.py`); `COMMIT`, their sources. Baobab's CPUs are those Slurm
allocated; on vm2 (16 shared cores) the drivers cap the threads instead.
`summaries/orders_refit_check_2026-12-29/` compares the 388 vines refitted for
S1's all-orders densities (wave 1) with the stored ones: `entries.csv`, the mean
shift per process, d, n and learner; `card_effect.csv`, the spread of the shifts
over the cells, by whether the card type and the CPU count changed;
`identity.csv`, the refits equal to the stored vine; `COMMIT`, their sources.

| run | CPUs |
|---|---|
| S1, S2, S4: margins and chain | 8 (vm2: 8 threads) |
| S1, S2, S4: vines at d <= 10, TabPFN and Nori | 2; 8 in the first tasks of S1 and S4's K = 10 slice; 3 for the simplified vine and one Nori cell; vm2: 8 threads, 4 from December 25, 14:35 |
| S1, S2, S4: vines at d <= 10, TabICL | 3; 8 in the first tasks of S1 and S4's in-sample part |
| S1: vines at d = 20 | 2; 3 in 10 of the 45 cells of replicates 5-9 (see the rule below) |
| S4-d | 4 threads (vm2) |
| chain-noz (S1, S4-d) | 3 |
| all-orders test (30 cells) | 3 threads |
| S3, d = 3 | 4; 8 for the first recalibration; 2 for the one-direction pass and its recalibration |
| S3, d = 5 | 2 |
| S3 and A1 on corrected PITs, S3's tabular pilots | 4 |
| A1 | L = 365: 4 or 2; L = 730: 2; 2 threads for L = 730's recalibration and one-direction pass |
| S5 | 2 |

**The test.** The averaged vine of one S1 cell (non-simplified vine process,
d = 5, n = 500, replicate 9, TabPFN), stored with 2 CPUs on an RTX 3090 and
refitted on that card type (jobs 15443805 and 15443916), on its 40,960 rows:

| refitted with | identical rows | median abs. difference | largest | mean shift |
|---|---|---|---|---|
| 2 CPUs | all | 0 | 0 | 0 |
| 1 CPU | all | 0 | 0 | 0 |
| 3 CPUs | none | 0.0123 | 1.052 | +0.0007 |
| 4 CPUs | none | 0.0130 | 0.798 | +0.0005 |

At 2 CPUs, `uv run npcc-study` or `python -m`, and `HF_HUB_OFFLINE` set or
not, give the same rows. For TabICL (vine process, d = 5, n = 2000,
replicate 1, stored with 3 CPUs on an A100 40 GB), 3 CPUs give the stored
rows back (job 15444138); 2 CPUs do not (15443995): the mean absolute
difference is 4.1e-4 for the averaged vine and 5.4e-4 for the one-direction
vine, the largest 0.112.

**Refitting.** What was checked on the stored card type, by learner (`COMMIT`
lists the jobs; a pin is a cell of `$R/orders-wave1` tied to that card type):

- **TabPFN**: with the stored CPU count, exact in every check: the pins at
  d = 5, 10 and 20, ten more cells of that run and the test above. Of other
  counts, 1 against 2 (above) and 2 against 8 (four S1 vines) are exact, 3
  against 2 (above and at d = 10, `cpu_test_d10.csv`) and 4 against 2 (above)
  are not.
- **Nori**: with the stored count, exact in the one cell checked (d = 5,
  15444030_0). 2 against 8 is exact too, in three S1 vines at d = 10 and the
  averaged vine of the d = 5 pin; that pin's one-direction vine was stored from
  another card type and differs (mean shift +4.6e-4).
- **TabICL**: with the stored count, the d = 5 pin is exact and the d = 10 pin
  (15444139) is not: every row of the joint score moves, by 2.6e-3 (averaged
  vine) and 3.3e-3 (one-direction) in mean absolute difference and at most
  0.122, with a mean shift of -5.0e-5 (averaged). Neither fit logged the free
  GPU memory (see "TabICL's reproducibility on one card"). Seven earlier S1
  refits, 3 CPUs against 8 and six of them on the stored card type, are not
  exact either: in the density averaged over the members, the largest
  difference per cell is 0.002 to 0.047 and the mean shift at most 4.5e-5.

After the TabICL d = 10 pin had failed its limit, a mean absolute difference of
1e-4, the limit for all later pins was changed to 2e-4 on the cell's mean
shift, before the TabPFN pins at d = 10 and 20 and the Nori pin had ended. That
a vine stored from another card type does not decide a pin was settled after the
Nori pin had ended (at 22:58 on December 27; the rule at 23:02).

Over the whole of wave 1 (`identity.csv`), the averaged vines refitted on the
stored card type with the stored CPU count equal the stored ones at every value in
37 of 37 cells of TabPFN (9, 15 and 13 at d = 5, 10 and 20) and 25 of 25 of Nori
(d = 5), and in 34 of 81 of TabICL. So the stored card type and CPU count were
enough for an exact refit in every check of TabPFN and Nori; for TabICL they were
not always.

**S4's in-sample cells** (`pit_folds = 1`, vine process, Nori), refitted from
5499f38; `insample_refits.csv` has one row per refit.

- **Chain**, margins and copula from scratch in one run on another card type,
  replicate 0 of three conditions, all 8,192 test points. The mean joint and
  copula scores move by +1.0e-4 and +1.0e-8 at d = 5, n = 2000, by -2.3e-4 and
  -1.8e-3 at d = 10, n = 500, and by +2.2e-5 and -4.2e-6 at d = 10, n = 2000;
  single points move by up to 1.70 in the joint score.
- **Vine**, d = 5, n = 500. Replicate 1 on its stored card type (RTX 3090) is
  exact at all 8,192 points with the stored 2 CPUs, and within 1e-13 with 4. All
  ten replicates on an RTX 3090 with 2 CPUs, first 1,024 points: the mean joint
  score of the four stored on that card type moves by at most 3.4e-4, that of
  the six others by -0.150 to +0.128 (mean +0.010, SD 0.108). Changing every
  training transform by a relative 1e-7 moves the ten by -0.123 to +0.150 from
  the unchanged refits (mean +0.012, SD 0.094).

`hash_column_test.csv`: Nori and TabPFN-3 both append a hash of each row to the
features. In one regression per learner (d = 5, n = 500, first tree, on the
CPU), two changes of the inputs by a relative 1e-7 move the pseudo-observations
of the fitted rows by these medians; no result was fitted without the column.

| learner | read | with the hash column | without |
|---|---|---|---|
| Nori | in sample | 0.0125, 0.0175 | 3.2e-7, 4.9e-7 |
| Nori | out of 5 folds | 0.0029, 0.0024 | 1.1e-7, 9.2e-8 |
| TabPFN | in sample | 0.0041, 0.0048 | 4.2e-7, 2.7e-7 |
| TabPFN | out of 5 folds | 0.0053, 0.0047 | 4.0e-7, 3.2e-7 |

**Comparisons that mix CPU counts**, each with its smallest standard error in
the committed tables:

| comparison | CPUs | smallest SE |
|---|---|---|
| S4-a, `folds10-folds5` of the vine | 2 to 8 and vm2's 4 or 8 threads against 2 or 3 | 0.00052 |
| chain-noz less chain, S4-d (#164) | 3 against 4 threads | 0.00074 |
| S2, chain less vine | 8 against 2 or 3 | 0.00092 |
| S1, chain less vine (averaged, one-direction) | 8 against 2, 3, 8 or vm2's 4 threads | 0.0015 |
| S4-a, in-sample less `folds10` of the vine | 2, 3 or 8 against S1's | 0.0018 |
| all-orders test, all orders less chain (#162) | 3 threads against 8 | 0.0028 |
| S4-a, in-sample less `folds5` of the vine, TabICL | 8 or 3 against 3 | 0.0046 |
| S3 at d = 3, chain less one-direction vine | 4 against 2 | 0.0051 |
| S3's tabular pilots less stored recalibration (d = 3) or arms (d = 5) (#163) | 4 against 2 | 0.0054 |
| S4-c, non-simplified less simplified vine | S1's against 3 | 0.0062 |
| S3 at d = 3, chain or averaged vine less recalibration | 4 against 2 | 0.0082 |
| chain-noz less chain, S1 (#164) | 3 against 8 | 0.0095 |

A1 reports intervals, not standard errors; its L = 365 cells ran with 4 or 2
CPUs and their recalibration with 2. S1's d = 20 vines mix 2 and 3; the rule for
them, and what it gives, is at the end of this section.

Another CPU count shifted the mean by 0.0005 to 0.0007 on one cell at d = 5 (the
test above), and by 0.0032 in the joint and 0.0033 in the copula score on one
cell at d = 10 (averaged vine, 3 CPUs against 2, `cpu_test_d10.csv`).

The shift at d = 10 is above the six smallest of these standard errors, 0.00052
to 0.0028. It is of the same order as a change of card: over the 15 cells at
d = 10 of the all-orders test, refitted on another card type, the shift in joint
KL has an SD of 0.00173 per cell (`summaries/orders_test_2026-12-27/README.txt`,
#162), though those refits also ran with 3 threads against 2 or 8 CPUs.

**The effect of the card alone**, on the averaged vine, from the cells of wave 1
refitted on another card type with the stored CPU count, or with 2 against 8, which
gives the same fit (`card_effect.csv`, rows `CLEAN`): the SD over the cells of the
shift of a cell's mean.

| learner | d | cells | joint | copula |
|---|---|---|---|---|
| TabPFN | 5 | 21 | 0.0008 | 0.0008 |
| TabPFN | 10 | 14 | 0.0019 | 0.0010 |
| Nori | 5 | 16 | 0.0003 | 0.0003 |
| TabICL | 5 | 47 | 0.00001 | 0.00001 |
| TabICL | 10 | 52 | 0.00003 | 0.00003 |

One cell, at +0.0061, carries much of TabPFN's joint SD at d = 10: without it the SDs
are 0.0011 and 0.0009. At d = 20 no refit changed its card type. The largest shifts
of an entry's mean in wave 1 are +0.0019 in the joint score (one-direction vine) and
+0.0010 in the copula score (averaged vine), both of TabPFN on `vine`, d = 10,
n = 1000, over 5 cells (`entries.csv`). No entry is both beyond two SE and above
0.002, the rule that would have left a refit out.

The shift at d = 5 is as large as the smallest, 0.00052: Nori's `folds10-folds5`
on the vine process at d = 5, n = 2000 (`copula_kl`, mean 0.00049), where
replicate 0 sets 8 threads against 2 CPUs, replicates 1-4 set 4 threads against
2, and replicates 5-9 have 2 on both sides. Both cells are TabPFN's, whose
smallest is 0.00068, in the same table; Nori was compared at 8 and 2 CPUs alone,
which match. An entry averages ten replicates, and what such shifts leave in
that average has been measured for chain-noz on S4-d alone: with the chain
refitted in the same job, its differences move by at most 4.4e-5
(`summaries/s4d_chain_noz`, #164).

**The d = 20 vines fitted with 3 CPUs: how they are read.** This rule was fixed
on 2026-12-29, before any d = 20 value was opened. S1 has 45 cells at d = 20
(three processes, n = 500, 1000 and 2000, replicates 5-9, TabPFN). Ten of them
had their vine fitted with 3 CPUs, the others with 2, which can move a TabPFN fit
slightly (above). In the ten, one fit gave all three vines: the averaged one, the
one-direction one and the one averaged over the orders. All ten ran on an A100
80 GB:

| process | n | replicates with 3 CPUs | jobs |
|---|---|---|---|
| `mixture` | 500 | 7, 8 | 15441414_12, 15441414_18 |
| `mixture` | 1000 | 7, 8 | 15441414_13, 15441414_19 |
| `mixture` | 2000 | none | |
| `nsvine` | 500 | 7 | 15441414_16 |
| `nsvine` | 1000 | 7 | 15441414_17 |
| `nsvine` | 2000 | 5 | 15441415_2 |
| `vine` | 500 | 7 | 15441414_14 |
| `vine` | 1000 | 7 | 15441414_15 |
| `vine` | 2000 | 5 | 15441415_1 |

- **The limit L** is the larger of 0.02 and twice the shift measured in one
  d = 20 refit: `mixture`, n = 500, replicate 8, with 2 CPUs, the shift being the
  larger of its joint and copula shifts in absolute value. Until that refit had
  run, L was 0.02; had it given a larger L, the reading would have been done
  again with it. Its result is below.
- **The reading.** The vine's divergence in an affected cell is moved by L, up
  and down, in the joint score and in the copula score. An entry with one
  affected cell is read at +L and at -L; an entry with two (`mixture`, n = 500
  and 1000) at all four combinations of signs.
- **What it covers.** Every d = 20 comparison that holds a vine from one of the
  ten fits and that the tables call clear or not clear: the chain, a constant
  copula or the independence copula, less such a vine. The vine averaged over
  the orders less the one-direction vine is not moved, since both come from the
  same fit.
- **What follows.** If `clear` changes in any combination of signs, the affected
  cells of that entry are refitted with 2 CPUs before the text cites the entry,
  and the refits count whatever they show.

**What the rule gives, at L = 0.02** (`table_s1_cpu_rule.csv` of `summaries/s1_2026-12-29`,
commit cebbcf1, made before the two refits;
one row per comparison, entry, score and combination of signs). The tables call
these comparisons clear or not clear: the chain less the vine averaged over the
orders, the chain less the one-direction vine, and the independence copula and each
of the three constant copulas less the vine averaged over the orders. Each is read in
the eight entries with an affected cell (all but `mixture`, n = 2000), in the joint
and the copula score, and in the joint score again without the clipped points: 144
readings, 360 rows. The constant copulas less the renormalized averaged vine have no
verdict at d = 20, since the mass of that vine is estimable in no cell there.

**One verdict of the 144 changes:** the constant Gaussian copula less the vine
averaged over the orders, `mixture`, n = 500, joint score, on every test point. It is
clear as stored, +0.753 (SE 0.266, five units), and no longer clear with both
affected vines moved up, +0.745 (SE 0.269); the other three combinations leave it
clear. Without the clipped points the same entry is not clear, as stored (+0.692, SE
0.262) or moved. By the rule, replicates 7 and 8 of `mixture` at n = 500 were refitted
with 2 CPUs before the text cites this entry.

**The two refits** (job 15460845, 2026-12-29, on the stored card type;
`summaries/s1_2026-12-31/cpu_refits.csv`), as the change of a cell's mean
divergence, refit less stored:

| replicate | vine | joint | copula |
|---|---|---|---|
| 8 | averaged | -0.0002 | +0.0012 |
| 8 | one-direction | +0.0015 | +0.0022 |
| 8 | averaged over the orders | +0.0011 | +0.0031 |
| 7 | averaged | +0.0032 | +0.0020 |
| 7 | one-direction | -0.0009 | -0.0053 |
| 7 | averaged over the orders | +0.0026 | +0.0004 |

- **L stays at 0.02.** The largest shift of replicate 8, over the three vines of
  its fit, is 0.0031, and twice that is below 0.02.
- **The entry stays clear.** With the two refits, the constant Gaussian copula less
  the vine averaged over the orders is +0.7527 (SE 0.2662, five units; 95% t
  interval 0.013 to 1.492). Without the clipped points it is not clear, as before
  (+0.692, SE 0.262). All five of its vines now have 2 CPUs.
- **The seven other entries** with a vine of 3 CPUs, read again at L = 0.02
  (`summaries/s1_2026-12-31/table_s1_cpu_rule.csv`, 126 readings, 288 rows): no
  verdict changes.

The chain less the vine averaged over the orders, and less the one-direction vine, is
negative and clear in all 18 entries each at d = 20 (nine, joint and copula), and stays
clear in every combination.

## S5, cost (main text, Section 3)

```bash
npcc-summary s5 --in $R/s5-6e1ffd2 --out summaries/s5 \
  --config configs/study_s5.toml --adopt vine-folds10 --adopt 20=vine-folds20
```

**Committed:** `summaries/s5_2026-12-27/`, the command above with `--out
summaries/s5_2026-12-27`, run read-only on Baobab (`shared-cpu`, job
15440916) from 61299f4; its `COMMIT` names the source, the input and its
signature, and the card and node of every cell.

- **Figure S5**: `figure_s5.csv`, per backend, decomposition, d and n, the
  seconds of fitting (`fit`) and of the test evaluation (`eval`), the
  regressions fitted and the seconds per regression; `decomposition =
  margins` rows are the margins'. `eval` is the one evaluation of the test
  points the paper reports, at the fitted transforms (`copula_eval`); the
  cells also time an evaluation at the true transforms
  (`copula_eval_true`), a simulation's diagnostic, which is left out.
  `device_name` names the GPU: every S5 cell runs on one card type, an
  NVIDIA RTX 3090 (24 GB), or the A100 80 GB for all 22 if the first cell
  has not started by 2027-01-02 12:00, with the card to itself, though other
  jobs may share the node. All 22 cells run at one commit, 6e1ffd2, from
  `$R/s5-prepared-6e1ffd2/`; `$R/s5` (at f79e0f4) is not part of S5 and is
  never passed to `--in`. A cell is always computed in one process from its
  start; one that reaches its time limit is rerun with a longer one, and a
  cell that reaches 12 hours is left out of the figure. S5 fits the
  vine with the training adopted at each d, `vine-folds10` at d <= 10 and
  `vine-folds20` at d = 20 in the cells; `--adopt` reads both as
  `decomposition = vine`, `training` naming which.
- **Seconds per regression** (`quantity = seconds_per_regression`) divides
  the fit time alone by the regressions fitted. For the chain that is near
  zero, since its regressions do their work when evaluated; for the vine it
  includes the fold refits that give each tree's pseudo-observations. It is
  not a per-regression cost to compare between decompositions, and the
  paper does not use it.
- **TabICL's precision depends on n.** TabICL 2.1.1 runs a regression
  under fp16 autocast only when it has at least 1024 training rows and
  fewer than 60 features (`tabicl/_sklearn/base.py`, `_resolve_amp_fa3`:
  `small_data`, with `use_amp="auto"`, which npcc leaves at its default).
  In S5 every regression at n = 500 and 1000 has fewer than 1024 rows (the
  main fit n, the PIT folds 0.8 n, the vine's fold refits 0.9 n) and runs in
  fp32; every one at n = 2000 has at least 1600 and runs in fp16. TabICL's
  trend in n in `figure_s5.csv` therefore mixes the context's size with
  this switch of precision.
- **Timing variation**: `summaries/s5_repeat/repeat.csv`, from
  `python scripts/paper/s5_repeat.py --first $R/s5-6e1ffd2 --repeat
  $R/s5-6e1ffd2-repeat --nodes $R/s5-prepared-6e1ffd2/repeat-nodes.tsv --out
  summaries/s5_repeat`, after `s5-submit.sh repeat-status` has filled the
  repeat's nodes. The
  cells at d = 5, n = 1000 (TabPFN, TabICL, Nori) were run again on the same
  card type, each on another node than its first run. The table gives each
  cell's and arm's seconds in both runs, by phase (`fit`, `eval` as in
  Figure S5, and `total`), and their relative difference.

## A1, rolling weather forecasts (main text, Section 4)

```bash
npcc-summary a1 --in <A1 run, one per backend> --out summaries/a1 \
  --format csv
```

The A1 run stores its cells' tables as CSV, hence `--format csv`.

- **One row, one density** (December 25, before L = 730 was read).
  `vine-mixture` and `vine` (member 0) are the one-direction vines, the
  normalized density the draws follow. Their energy, variogram and
  derived-variable CRPS come from those draws at both L. Their log score
  comes from the one-direction pass (`npcc-application onedir`, read with
  `--onedir ONEDIR` by `npcc-application collect` and `npcc-summary a1`),
  which runs at L = 730 alone: it is filled at L = 730 and blank at L =
  365 (`note = not computed`). The averaged vines' log scores are
  `vine-mixture-averaged` and `vine-averaged` at both L, unranked
  (`ranked = False`); they have no draw scores. With `--onedir`, a cell at
  L = 730 the pass has not reached is refused, while one at L = 365 is
  read with the vine's log score blank. Without it, every vine log score
  is blank and the averaged ones keep their own names. No table names the
  averaged density `vine`: a `summary_*` table from a run folder or from a
  collect without `--onedir` (its `selection.json` says
  `vine_log_score = averaged`) has the vine arms of its log-score rows
  renamed to `*-averaged` as it passes through, and its draw-score rows
  left as they are.
- **Table A1-a** (main text at L = 730 alone; L = 365 in the supplement):
  `table_a1a.csv`, per score and arm at L = 730, the mean over station
  means, with `diff_chain_mean`, the arm less the chain mixture paired by
  station (`chain_pairs`), and its 95% interval (`diff_chain_low`,
  `diff_chain_high`). That is the paper's column. **Sign**: every
  difference is the row's arm minus the reference, and every score is
  negatively oriented, so a positive difference means worse than the
  reference; each row says so in `sign`. It holds the log score
  (`joint_nll`, every test day) of the vine mixture, the chain mixture,
  vine and chain member 0, both constant copulas (`constant-vine`,
  `constant-gaussian`), recal and independence; and the draw scores on the
  scored days (`energy`, `variogram_centered`,
  `crps_dew_point_temperature`, `crps_water_vapor_mixing_ratio`) of the
  vine and chain mixtures, the constant copulas and independence. A blank
  entry keeps its row, with `note = not computed`. The constant copulas'
  levels are the constant stage's
  `summary_added_after_l365_constant_station_scores`.
  `table_a1a_supplement.csv`: the same layout at both L (`main` true for
  the main table's rows), with `diff_mean`, the arm less the one-direction
  vine mixture (`pairs`, `diff_low`, `diff_high`), beside the chain
  mixture's; blank where the one-direction vine mixture has no score, so
  for the log score at L = 365. Then every other entry at both L: the
  averaged vines' log scores, the uncentered `variogram`, the `_all`
  versions over the five variables, `constant-tll-vine` and the margins'
  `crps_*`. The averaged vine is never a reference.
  **Intervals**: the application's date-block bootstrap, resampled jointly
  over the stations (`date_block_interval`), on the per-issue differences
  of the issues both arms hold. They need per-issue scores beside the
  summaries, and the A1 job stages them in its `stage` folder: the cells'
  log and draw scores, collect's `rescored_draws` (`variogram_centered`)
  and the constant stage's `constant_log_scores` and
  `constant_draw_scores`. An entry without them has a blank interval. The
  application's own intervals come through in its `summary_*` tables as
  `a1_<name>.csv`. A constant copula's table is read with its vine log
  score named `*-averaged`, since the constant stage pairs with the
  cells' averaged vine whatever collect read.
- **Figure A1-b**: its source is `a1_station_recal.csv` (the
  application's `summary_station_recal`, passed through): per station and
  L, each arm less the recalibrated independence copula, `diff = minuend -
  subtrahend` with `subtrahend = recal`, so a negative value is a gain over
  recal (the independence row is the other way round, `recal -
  independence`). Collected with `--onedir`, its vine mixture is the
  one-direction vine. `figure_a1b.csv`, per station and L, is the log-score
  gain of the vine and chain mixtures over plain independence (the vine's
  blank where its one-direction log score is), the reference of Table
  A1-a.
- **Supplement**: `a1_margins.csv` (per L and variable: CRPS, log score
  and the margins' test transforms in ten bins, `pit_bin_0` to
  `pit_bin_9`), `a1_margins_application.csv` (the application's own
  `summary_margins`: CRPS, log score, the transforms' mean, SD, central 50
  % and outer 10 % shares and KS distance) and `a1_violations.csv` (share
  of draws breaking each physical check, Td > T among them). An
  application table whose name the summary's own takes comes through with
  `_application` appended.
- **Paired intervals**: `a1_paired.csv`, per L and score, `primary` less
  `reference` with its date-block interval (10,000 replicates, seed 2026).
  The vine mixture less every other arm comes first, with
  `added_after_l365` false, except its `joint_nll` rows read through the
  one-direction pass (L = 730 in the final job), which are true, as in
  Table A1-a: that density was computed after the L = 365 results. The rows added after the L = 365 results, with
  `added_after_l365` true, follow: the chain mixture less independence on
  `joint_nll` (every test day), `energy`, `variogram` and the derived
  variables' CRPS; the chain mixture less its first member (`chain`) on
  `joint_nll`, mirroring the vine's row; and `variogram_centered`, each
  variable less its training mean and divided by its training SD (the rows
  of `series.training_rows()`), for vine − chain, vine − independence and
  chain − independence. The marker says when a row was added: for chain −
  independence and chain − first order the arms and scores were fixed
  before the results and only the interval is new, while
  `variogram_centered` is the one score whose definition is new (as the
  paper's Appendix D says). It is the main table's variogram score;
  `variogram`, divided only, is the version fixed first and goes to the
  supplement. The levels of `variogram_centered` come in `table_a1a.csv`
  (rows with `added_after_l365` true, from the application's
  `summary_added_after_l365_station_scores`; L = 365's in
  `table_a1a_supplement.csv`) and in `a1_scores.csv`.
  `a1_paired_recal.csv` holds every arm less recalibrated independence on
  the log score.
- **Case counts**: `a1_case_counts.csv`, per L, one `part = station` row
  per station (training, test and scored days, each with its days of
  relative humidity exactly 100 in the published data, and the test and
  scored days before row 2L, in the chain's warm-up) and one `part =
  overall` row (totals, stations, least and most days per station, distinct
  scored dates); added after the L = 365 results, every row
  `added_after_l365 = True`. Its `training_days` is the training days,
  every one: 187,007 at L = 365, 1,271 to 1,434 per station, the count the
  paper cites. The constant copulas are fitted to fewer, the training days
  with pseudo-observations (`training_days_with_pseudo_obs` in the constant
  stage's checks, 178,492), and `check.py` prints both, with the
  difference per station.
- **Added after the L = 365 results** (supplement; named
  `a1_added_after_l365_*.csv`, each row `added_after_l365 = True`), all
  from what the cells stored (draws, members, log scores) and the
  published data, with no new fit or draw:
  - `crps_margins`: the CRPS of T, RH and p from the draws (`crps_sample`,
    each in its own unit), chain − independence, vine − independence and
    vine − chain, with each side's mean.
  - `same_margins`: each mixture's draws re-ranked onto the independence
    arm's values per variable (ranks by a stable sort, ties by draw index),
    dew point and mixing ratio derived again from the new triples; energy,
    both variogram scores and the derived CRPS, same three differences.
    `margins_crps_max_abs_diff` is the largest gap of a T, RH or p CRPS
    from independence's, zero by construction.
  - `variogram_pairs` (per L, station and pair: `distance`, the gap
    between the training means in training SDs, and each arm's term of
    the uncentered variogram score) and `variogram_shares` (per L and
    pair: the distance's mean, minimum and maximum, and each arm's share of
    the score).
  - `members`: per L, one `part = station` row per station with the
    number of distinct members of each mixture, `vine_members` (the vine
    mixture keeps distinct structures only, so it may hold fewer than k)
    and `chain_members` (orders), counted in the cells' `members` tables
    with no refit; one `part = overall` row with `stations`, each
    decomposition's least and most members, the most a station can hold
    (`*_members_possible`: min(k, d!) orders, min(k, N_d) structures, 3 at
    d = 3) and the stations holding fewer (`*_members_below_possible`),
    and `k`.
  - `logscore_rh_lt100`: the log score's paired differences and date-block
    intervals on the test days whose relative humidity, as the data
    publishes it (read as for `a1_case_counts.csv`), is below 100.
    `mirrors` names the table each row repeats: `paired` (the vine mixture
    less every other arm, the chain mixture less independence and less its
    first member) or `paired_recal` (each arm less recal, recal less
    independence, under `primary` and `reference`). `n_cases` counts the
    days kept and `n_cases_all` every test day, so their difference is
    `test_rh100` of the case counts. Collected with `--onedir`, the vine
    mixture is the one-direction vine. It holds the run's arms alone; every
    arm, the constant copulas included, less the chain mixture and less the
    one-direction vine on these days is `npcc-summary a1`'s
    `table_a1a_rh_lt100`.
  - `saturated_days`: the station-days the published humidity puts at 100,
    which `npcc-summary a1` leaves out for `table_a1a_rh_lt100`.
  - `checks`: per L, the energy score's largest change under centering,
    and each rescored score's largest gap from the stored one. The summary
    refuses to write when a T, RH or p CRPS differs between arms under the
    same margins, when centering moves the energy score beyond rounding,
    or when a rescored score, or a station's sum of pair terms, is off the
    stored score by more than `1e-5 (1 + |stored|)`.
- **Reading the rescored tables.** They need the data and the
  configuration, so `npcc-application` writes them, in `run` or in
  `collect`, which reads a selection's finished cells and writes nothing
  in the run folder; `npcc-summary a1` passes them through. To summarize
  cells that sit beside others not to be read, give `npcc-summary a1` a
  folder whose `cells/` holds links to those cells alone and whose
  `summary_*` files are `collect`'s. `npcc-application ready` checks the
  run's signature and that every selected cell is finished and holds
  recal, computing nothing, and `collect --require-complete` refuses a
  partial selection before any summary. The final summary over both L is
  one CPU job (shared-cpu, 4 CPUs, 32 GB, 6 h), from a `git archive` of
  the commit unpacked in `SRC`, with the full commit in `SRC/COMMIT`:
  ```bash
  cd $R && sbatch $SRC/scripts/paper/a1_additions/job.sbatch $SRC OUT COMMIT \
    [ONEDIR]
  ```
  It exports `NPCC_COMMIT=COMMIT` and `PYTHONPATH=$SRC/src`, refuses a
  `COMMIT` other than `SRC/COMMIT` or an `OUT` that exists, and runs the
  following; given `ONEDIR`, the one-direction pass's folder for the run,
  the collect and the summary read it with `--onedir ONEDIR`, and the
  stage links the run's `manifest.json` and collect's `selection.json`:
  ```bash
  npcc-application constant --config $R/a1-prepared/application_a1.toml \
    --backend timesfm --format csv --run $R/a1-timesfm-20261224 \
    --check-only --knots 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
  npcc-application ready --config $R/a1-prepared/application_a1.toml \
    --backend timesfm --format csv --run $R/a1-timesfm-20261224
  npcc-application collect --config $R/a1-prepared/application_a1.toml \
    --backend timesfm --format csv --run $R/a1-timesfm-20261224 \
    --out OUT/collect --require-complete
  # OUT/stage: cells/ linked to the run's, and collect's summary_*.csv
  npcc-summary a1 --in OUT/stage --out OUT/a1 --format csv
  python $SRC/scripts/paper/a1_additions/check.py OUT/a1
  ```
  `check.py` prints each added value beside the one stated for L = 365:
  among them, the stations with fewer vine members than a station can hold
  (three at d = 3, below k = 5: s005, s043 and
  s110 with two at L = 365; at L = 730 a partial read had s003, s014 and
  s043 below three, one of them at one), the chain's orders where they
  vary, and each RH < 100 difference beside its value on every test day.

**Committed:** `summaries/a1_b10000_2026-12-27/`, which the paper reads. Its
intervals have 10,000 bootstrap replicates, seed 2026, the defaults above.
`summaries/a1_2026-12-27/`, described next, is the same summary with 500
replicates and is superseded: with so few, the seed decided on which side of
zero some intervals end. Both have the same files and values but for the
intervals and, in the tables that have them, the folder in `source`.
`boot_seeds.csv` lists the comparisons whose interval lies above zero, below
zero or around it depending on the seed (2026, 1 or 2, 10,000 replicates
each); the paper calls them not clear. `scripts/paper/boot_seeds.py` writes it.
Nothing was fitted or drawn anew for the new folder: its `job.sbatch` collects
the finished run and summarizes the constant copulas' stored scores again, and
its `summary.sbatch` runs `npcc-summary a1` on both, from #170's source, which
has the rows that #161 adds.

`summaries/a1_2026-12-27/` is the final job above over both L
with `ONEDIR = $R/a1-onedir-8582a78/L730`, run read-only on Baobab
(`shared-cpu`, job 15440657) from 5e742ce: its `a1/` tables, `check.txt`
and the constant stage's tables in `constant/`, without the per-issue
`constant_log_scores.csv` and `constant_draw_scores.csv`, which stay on
Baobab. Its `COMMIT` names the source, the run and its signature, the
one-direction pass and both checks of the result.
`a1/a1_added_after_l365_station_nll.csv`, the station figure's source, is
every arm's mean joint log score per station and L (recal, independence,
the chain mixture, the one-direction vine mixture at L = 730, the averaged
vine mixture, the constant vine and Gaussian copulas), in the layout of
`a1_added_after_l365_constant_station_scores.csv`, from `python
scripts/paper/a1_additions/station_nll.py --final $R/a1-final-20261227
--out <new folder>`, which holds it to `a1_station_recal.csv` and to the
constant station scores within 1e-12 before writing.
`a1_added_after_l365_constant_paired.csv` and
`a1_added_after_l365_logscore_rh_lt100.csv` come from the summary stage
alone, rerun on the final job's stage from e48397b (#161, job 15441267),
which adds the constant copulas less the one-direction vine; the other
tables are unchanged. Experiments recomputed both from the raw log scores,
which checks their pairs and cases, not the interval function itself.

**The confirmation on 2022:** `summaries/a1_2022_2026-12-29/` holds the tables
of January to September 2022 (TimesFM, L = 730, 131 stations), committed before
anyone read them. `summaries/a1_2021_jan_sep_2026-12-29/` holds the same tables
for January to September 2021, from the stored cells. Each `COMMIT` names the
cells, scripts and checks, and each folder has the MD5 list of the tables as
they were written on Baobab.

The tables were committed unread at e15943b. Experiments then compared both
periods with its own computation, blind: 13,799 and 15,513 numbers, none beyond
the tolerance. They were first read on December 29, 2026, at 20:29:42.

| | 2022 | January to September 2021 |
|---|---|---|
| fits | 08a7667 (#173), jobs 15458499 to 15458503 | the stored cells |
| tables | 3e7bbbb (#173), job 15458504 | dc98ce2 (#173), job 15444466 |
| Kendall's tau | 7580947, job 15458504 | 7580947, job 15445114 |
| `pit_spread.csv`, `corrected_pits.csv` | 3e7bbbb, job 15458504 | 3e7bbbb |

The scores per station and day (`draw_scores.csv`, `log_scores.csv`,
`members.csv`) are too large for the repository and stay on Baobab. The MD5
lists cover them.

The two years differ in two planned ways:

- In 2022 the one-direction vine (`vine-onedir`) has log scores but no draws,
  so the tables built on draws lack its rows.
- Draws are on every test day in 2022 and on every seventh day in 2021. Compare
  draw scores between the years only on the `*every7*` files.

**What it gives.** The five claims of the plan (npcc-paper #8, "Confirmation on
January to September 2022"), fixed before any forecast of 2022, all hold. The
first three read the log score, over all test days (`a1_paired.csv`,
`a1_paired_seeds.csv`): 35,565 cases, 95% intervals with seed 2026, and the same
reading with seeds 1 and 2.

| difference in log score (gain) | 2022 | January to September 2021 |
|---|---|---|
| chain rule over the constant vine | 0.054 [0.045, 0.062] | 0.043 [0.032, 0.055] |
| chain rule over the constant Gaussian copula | 0.061 [0.052, 0.070] | 0.053 [0.042, 0.065] |
| chain rule over the chain rule without Z | 0.023 [0.018, 0.029] | 0.025 [0.017, 0.034] |
| vine over the constant vine | 0.056 [0.047, 0.064] | 0.047 [0.036, 0.059] |
| vine over the constant Gaussian copula | 0.063 [0.054, 0.072] | 0.056 [0.045, 0.069] |
| vine over the chain rule without Z | 0.026 [0.020, 0.032] | 0.028 [0.020, 0.037] |
| corrected over uncorrected margins, independence | 0.243 [0.195, 0.290] | 0.201 [0.154, 0.249] |

The last two claims read Kendall's tau of temperature and humidity, the change
from the first to the last fifth of a station's days (`tau/seed2026-every1/`):

- By the predicted tau (`change.csv`), the chain rule predicts 0.130 and 0.137
  is observed, with an interval of [0.100, 0.173].
- Within months (`checks.csv`), it predicts 0.102 and 0.108 is observed, with
  [0.073, 0.146].

The vine less the chain rule, reported without a claim, is a gain of 0.002
[0.001, 0.003] in 2022 and of 0.003 [0.002, 0.005] in 2021.

**The draw scores under three seeds:** `a1_draw_scores_seeds.csv` has their
intervals with seeds 2026, 1 and 2, and `clear` where all three lie on the same
side of zero. `boot_seeds.csv` lists every comparison that reads differently
under the seeds. In 2022 there is none, in any table. In January to September
2021 there are three: the constant Gaussian copula less the chain rule in the
energy score, the same copula less the one-direction vine in the centered
variogram score, and, with blocks of 28 days, the first structure of the older
averaged vine less the one-direction vine in the log score.

## Figure: Kendall's tau against Z (main text)

The plan's "Figure: Kendall's tau against Z": for the truth, the chain, the
one-direction vine and both constant copulas, the Kendall's tau of two
variables given Z, from joint draws. `python -m npcc.experiments.tau_figure`
writes one panel per call as a tidy `panel_<a|b|c>.csv` (panel, estimator,
pair, z, day, month, tau, n_draws, units), beside `panel_<x>.json` (the
pair, seeds, commit) and, in panels (a) and (b), `panel_<x>_pairs.csv`, the
truth's standard deviation over the points of every pair, from which the
pair shown is chosen. `scripts/paper/tau_figure/plot.py --a --b --c --out`
draws the figure from the three tables. The constant copulas are fitted
by `constant_samplers` on the cell's training transforms and its vine's
structures (S1, S3), and by `constant_samplers_at` per station (A1, on
`--a1-config` or `NPCC_A1_CONFIG`); `--no-constants` leaves them out.

- **(a)** `scripts/paper/tau_figure/s1_vm2.sh SRC OUT`, on
  text-analytics-vm2, the card of the cell's vine, once the S1 loop has
  released the GPU. It rebuilds the chain and `vine-folds10` of
  `iid__vine-b30df83c.8e98e99c__d5__n1000__tabpfn-quantiles__pf5__r0` on
  its stored transforms (`npcc.experiments.study.runner.rebuild_arms`,
  which writes nothing into the run) and draws only if both rebuilt
  mixtures' mean test log densities are within 0.001 of the stored ones
  (`checks.json` holds both means and the largest change at a point).
- **(b)** `sbatch scripts/paper/tau_figure/s3.sbatch SRC OUT COMMIT` on
  Baobab, an RTX 3080 like the cell's chain and vine: series 3, TimesFM,
  L = 730 of `$R/s3-d3-20261223-probit`. That cell stored no transforms, so
  its margins are fitted again and must match the stored test log densities
  within 0.001 on the mean, per margin and summed, before the chain and the
  vine are rebuilt under the same check.
- **(c)** `scripts/paper/tau_figure/a1.sh SRC OUT L [SUMMARY]`, CPU only,
  from the draws `$R/a1-timesfm-20261224` stored. L = 365 runs at any time;
  L = 730 is refused until the final A1 summary (`npcc-summary a1`'s
  `table_a1a` and `a1_added_after_l365_constant_station_scores`) covers
  both context lengths and both constant copulas.

Every script takes `--dry-run`, which checks the inputs and prints the
cost projected from the stored cell's timing, and fits nothing.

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
