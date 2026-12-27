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
| `paper_vine.csv` | the tables that read the paper's vine, with the vine named (`paper_vine`) and the vine read (`vine`); see *The paper's vine* |
| `table_<study>_vines.csv` | the averaged vine (raw and CV-corrected), both vine densities and the chain side by side, pooled over processes and n, by learner and d |
| `paper_vine_missing.csv` | cells holding a vine density but not the paper's vine, left out of its tables (written only when some cell is) |
| `dropped_arms.csv` | the arms of a failed rebuild left out of every table: `part`, `cell`, `arm`, `reason` |
| `added_arms.csv` | each cell's copy read from an `--added` root, with its `status` (with `--added`) |

### The paper's vine (`--paper-vine`)

Every `npcc-summary` command takes `--paper-vine onedir|orders`, default
`onedir`. It names the vine the paper reads: the one-direction vine
(`*-onedir`) or the order mixture (`*-orders`), the mean of the
one-direction densities over every order, read off the same fit. Every
table that read the one-direction vine as the paper's reads the named one
instead, under the same file name: S1-b's one-direction tables, S1-c's
reference (`reference = orders`), S1-d's role (`versus = orders`) and
its S2 control, S2's and S3's tables, S4-a to S4-c (where the paper's vine
is asked for), S4-d, A1-a and the paired A1 tables. The vine's arms must
be asked for (`--arm vine-folds10-orders`, `--arm vine-orders` in S3). The
other vines stay arms of their own, so `table_<study>_vines.csv` sets the
averaged vine, `onedir`, `orders` and the chain side by side; a version
no cell holds has a row saying so (`note`). The tables keep their columns,
so a reader of the committed files reads either version: `paper_vine.csv`
and the manifest's `paper_vine` say which vine each table read, and the
labels in the tables (`arm`, `versus_arm`, `quantity`) name it per row.
A cell holding the other density but not the paper's vine (a pass run at
some n alone) is left out of every table of the paper's vine and listed in
`paper_vine_missing.csv`; its entries show the units they lost, and the
other density is never read in its place.

Options shared by the simulation studies (s1, s2, s3, s4, s4d):

- **Failed rebuilds.** A vine rebuilt from its stored fit gives three
  arms, `-refit`, `-onedir` and `-orders`, and its `arms` row records each
  one's `rebuild_check`. Where any of them failed, all three leave every
  table (the mass rows, the per-arm tables and figures, the pointwise
  reads), listed in `dropped_arms.csv` with the reason; the chain, the
  stored vine, the references and the constant copulas stay, and the
  entries show the units they lost. `--accept-refit KEY` (repeatable,
  never a default) reads the named cell's rebuild all the same.
- **Replicates by d.** `--reps 3-12` keeps those replicates at every d;
  `--reps 20=5-9` restricts d = 20 alone, every arm alike (repeat, or
  comma-separate, `20=5-9,10=0-4`, for several d). A cell is dropped
  whole, so every row reads the same replicates; `units` says how many.
- **Added arms.** `--added [LABEL=]DIR` reads a root arms were added into
  (`npcc-study --add-arm ... --into DIR`): its rows of the added arms are
  read beside the cell the `--in` folders give, in place of the cell's
  rows of the same labels, and `added_arms.csv` lists each copy.
- **Independence references.** `table_s1d.csv`, `table_s2_constant.csv`
  and `table_s3a_constant.csv` hold, after the constant copulas' rows, the
  independence copula (and recal where the cells hold it) less the chain
  and less the paper's vine, at every d (`arm = independence`, `versus`
  `chain` or the paper's vine; S3's `quantity` `independence - chain` and
  `independence - vine-onedir`). S4-d's table holds every pair already.
- **Order of rows.** `check_units.csv` and `s4b_agreement.csv` are sorted
  by their key columns, so two runs on the same cells write the same file.

The default leaves every table written before the option as it was, apart
from the rows and files above; `tests/experiments/test_paper_vine.py`
checks it against the summaries the code wrote before the change.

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
  vine still to add) has no difference. Those rows carry `reference =
  onedir`; the rows with `reference = chain` set each backend's chain
  against the chain with TabPFN, pooled and with SEs alike, for the
  learner table's same-decomposition differences, so a reader of
  `table_s1c.csv` picks its rows by `reference` as well as by `arm`.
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
  for, it is left out). The one-direction vine is its own arm in every
  per-arm table; the refit is a rebuild's check, held by the rebuilt cells
  alone, so it is no row of any per-arm table or figure (it stays in
  `check_table.csv`) and is read only as the averaged side below. The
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
  `rebuild_check = fail` in the `arms` table loses the rebuild's three
  arms in every table (see *The paper's vine*), with a warning, and is
  counted in both tables as `refit_failed`; its chain - one-direction
  entry then falls short of ten replicates and shows no mean.
  `--accept-refit KEY` (repeatable, never a default) reads the named
  cell's rebuild all the same, and `manifest.json` records each accepted
  key under `accept_refit`. The own-sampler mass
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

## S3's copula step with a tabular learner: the pilot (supplement)

`scripts/paper/pilot_s3_tabular/pilot.py` refits S3's copula step at d = 3
with TabPFN-3 (`tabpfn-quantiles`, S1's settings, probit features) on every
training day, on S3's stored PITs. It fits no margin and no forecaster.

- **Inputs**: `$R/s3-d3-onedir-1b69cf6` (PITs, stored recalibration),
  `$R/s3-d3-onedir-overlay-20261227` and `$R/constant-s3-d3-20261227/s3`
  (truth, stored arms, orders, structures), reps 3-12, all six learner x L
  cells. The covariates are drawn again from each cell's series and checked
  against the stored ones (`pilot.py check`).
- **Versions**: chain rule, K = 5, the cell's own orders; (a) fitted PITs
  given Z; (b) as (a) plus the PITs of the previous 7 days; (c) no Z; (d)
  recalibrated PITs given Z and (e) without Z, on the stored recalibration
  and on TabPFN-3's, each times its recalibrated independence. On
  TabPFN-3's recalibration, the constant vine (the stored constant
  recalibrated vine's structures) and the Gaussian copula as well.
- **Job**: `sbatch --export=ALL,SHA=<sha> scripts/paper/pilot_s3_tabular/job.sbatch`,
  then
  ```bash
  python scripts/paper/pilot_s3_tabular/pilot.py table \
    --overlay $R/s3-d3-onedir-overlay-20261227 \
    --constant $R/constant-s3-d3-20261227/s3 --out $R/pilot-s3-tabular-20261227
  ```
  `table.csv` pairs each version with each reference within a series, by
  learner and L and pooled over L, as `table_s3a_constant_pooled.csv`;
  `decision.txt` states the rule fixed before the run: (a) beats the stored
  chain rule and the constant vine on both recalibrations by more than
  2 SE, TimesFM, pooled over L, joint KL.
- **Run**: job 15441465, from 70029a3, 60 cells, 43 GPU-minutes; the
  rule fails. Version (a) beats the stored chain rule and the constant
  vine on the stored recalibration, but not the constant vine on
  TabPFN-3's (-0.004, SE 0.010).
- **Details** (joint KL, pooled over L): the lagged PITs add almost
  nothing, but with TimesFM's margins (b) - (a) is small and beyond 2 SE,
  -0.009 (0.003). Without Z, (c) is not the constant vine everywhere:
  with Timestral it is better by 0.008 (0.003), beyond 2 SE.
- **Recomputed**: Experiments recomputed every score and all 936 rows of
  `table.csv`, and the decision line, from the cells' `factors.csv` and
  the stored `pointwise` files; they agree to 4e-16.
- **d = 5 test of version (d)**: `job_d5.sbatch`, reading
  `$R/s3-d5-20261224-probit` (PITs, stored recalibration and arms) and
  `$R/constant-s3-d5-20261227/s3`, into `$R/pilot-s3-tabular-d5-20261227`.
  It adds two versions on S1's controls unchanged, whose chains read the
  conditioning scores untransformed: `d-tabpfn-raw` and `e-tabpfn-raw`,
  d-tabpfn and e-tabpfn otherwise (the recalibration and its constant
  copulas have no copula score among their features, so they are shared).
  At d = 3 the two raw versions run alone (`--versions`) into
  `$R/pilot-s3-tabular-d3-raw-20261227`, refitting the recalibration and
  its constant copulas on each cell's first card type, which must give the
  first run's values; `table --add` joins their arms to the first run's.
- **Table and decision lines**: the table adds d - e on each
  recalibration (the chain given Z less the same without it, stored,
  TabPFN-3's and raw). `decision.txt` holds two lines fixed before the
  run, TimesFM, pooled over L, joint KL: `decides`, d-tabpfn-raw below the
  stored chain rule and the constant vine and Gaussian copula on
  TabPFN-3's V by more than 2 SE; `varying dependence`, the same three and
  e-tabpfn-raw. `structures.csv` lists each cell's constant recalibrated
  vine structures, as matrices and edge lists, at the table's folder and
  per cell. The d = 3 table is recomputed into a new folder with
  `--table-out`, beside the first one.

## S3 and A1 on corrected PITs

Pilot 1's version (d) was adopted, so S3 and A1 are refitted with every
copula estimator on the same corrected margins.

- **S3's tables.** `summaries/s3_corrected_2026-12-27/` holds `orders/`
  (`--paper-vine orders`, the adopted vine) for the main text and `onedir/`
  (`--paper-vine onedir`) for the supplement. Each has `d3/` and `d5/`, from
  the 120 cells of job 15442330. `tables.sh` is the script that wrote them,
  and `COMMIT` gives the source, jobs, cards, conventions and every file's
  md5.
- **A1's tables.** `summaries/a1_corrected_b10000_2026-12-27/` holds the
  summary tables of the 262 cells that the paper reads (`vine-orders` is the
  main text's vine), with `collect.sbatch`, the job that wrote them, and
  `COMMIT`. The stacked rows (`log_scores.csv`, `draw_scores.csv`,
  `members.csv`, `corrected_pits.csv`, `timing.csv`, `checks.csv`) stay on
  Baobab, in the folder that `COMMIT` names.
  - Its intervals have 10,000 bootstrap replicates, seed 2026.
    `summaries/a1_corrected_2026-12-27/` is the same summary with 500
    replicates and is superseded: with so few, the seed decided on which side
    of zero some intervals end. Everything but the intervals is equal in both.
  - `boot_seeds.csv` lists the comparisons whose interval lies above zero,
    below zero or around it depending on the seed (2026, 1 or 2, 10,000
    replicates each). The paper calls them not clear.
    `scripts/paper/boot_seeds.py` writes it, from one `collect` per seed
    (`--seed`).
  - `a1_paired_blocks28.csv` has the log score's pairs with an interval and a
    standard error for blocks of 7 days, the rule's length, and of 28.

- **The correction.** TabPFN-3's recalibrated independence copula
  (`tabpfn-quantiles`, S1's controls) corrects the stored PITs given Z, out
  of fold on the training days. Its out-of-fold values `V` are the inputs
  of every copula estimator.
- **Arms.** All arms are fitted on `V`:
  - `chain`: K = 5 orders from the cell's chain seed;
  - `chain-noz`;
  - `vine-onedir` and `vine-orders`, with h-functions over ten folds;
  - `constant-vine` and `constant-gaussian`;
  - `independence` on the corrected margins.

  `independence-uncorrected` is the copula on the margins' own PITs.
- **Shared fits and members.** Structures are selected and drawn on the
  training `V` (Dissmann's first), from the cell's vine seed, and shared by
  the vine and the constant vine. Every member is kept, so K = 1 to 5, a
  single order and a single structure can each be read afterwards.
- **Settings.** S1's controls are used unchanged, so the copula features
  are untransformed (`identity`) whatever the S3 or A1 configuration
  names. The pipeline does not call `RosenblattVinecop.select`.
- **Folds.** The folds are random: `fold_assignment` deals one seeded
  permutation of the rows into folds by position. The correction uses 5
  folds (`--correction-folds`) and the vine's h-functions 10
  (`--hfunc-folds`), drawn from the same permutation. So the 10 folds split
  the 5 exactly when the rows are the same, in the same order, with no
  duplicate. Every fit checks this on its own rows, records the result in
  `check.json`, and refuses a cell where the folds do not nest.
- **Reproduction rule.** On the same card type, a refit must match the run
  it is checked against within 1e-6 at every point. Another card type has
  no tolerance of its own; what it gives is measured below. There `d` is a
  refit less the run per test day, and |mean d| is the absolute mean of
  `d` over a cell's test days, because that difference is what enters a
  score. It is not the mean of the absolute differences.
- **What a refit on another card gives.** All 120 S3 cells were compared
  with the pilot's refits of the same cells (`card_effect.py`; output in
  `$R/corrected-s3-test-20261227/card-effect/`). The arms compared are the
  constant Gaussian copula at d = 3 and 5, and the chain against the
  pilot's `d-tabpfn-raw` at d = 5.
  - **Same card type:** all 40 comparisons agree to about 1e-17 or exactly,
    A100-40 against A100-80 included.
  - **Another card type:** 32 of the 140 comparisons have |mean d| above
    0.001, and the largest is 0.0027 (the d = 5 chain, A100-40 against RTX
    PRO 4500 Blackwell). Within a cell, the SE of `d` over the test days
    has a median of 0.0003 to 0.0012 across the card pairs.
  - **Averaged over a card pair's cells,** the mean of `d` stays within
    about 3.5 of its SE: from -0.0003 (SE 0.0002) to +0.0005 (SE 0.0001).
  - **Against the tables' SEs:** the smallest SE in S3's paired tables
    (`summaries/s3_corrected_2026-12-27/orders/`) is 4e-5, for `vine-averaged -
    vine-orders` (two read-outs of one fit, which share their card). Between
    different fits it is 0.0011 (`vine-averaged - chain`, d = 3, TS-ICL,
    pooled). A single cell refit on another card can thus move by up to
    about 2.5 times the smallest SE between fits. Each S3 cell ran all its
    arms on one card in one task (checked on all 120), so a paired quantity
    never mixes cards within a cell.
- **Checks against the pilot.** All three ran my code at d6e33d0 (one cell each: timesfm, L = 730, rep 12).
  - **d = 5, same card** (RTX PRO 4500 Blackwell, job 15442054):
    - The correction and the constant Gaussian copula agree to 2e-15.
    - The chain is bit-identical to the pilot's `d-tabpfn-raw`.
    - The constant vine is a different model by design: its structures are
      reselected on `V`, while the pilot's are the stored ones.
  - **d = 3, on an A100-40** (job 15442108), against:
    - the pilot's 2080 Ti cell: |mean d| is at most 0.0006 per arm;
    - the pilot's cell rerun from 4705097 on an A100-40 (job 15442172, into
      `$R/corrected-pilot-d3-a100-20261227`): the correction, the chain,
      the constant vine and the constant Gaussian agree to 1e-15.
- **Plan.** `SHA=<sha> S3_OUT=... A1_OUT=... bash scripts/paper/corrected/plan.sh`
  runs on the login node. It prints both job scripts' resources and each
  command's `--dry-run` list of cells, and checks the inputs by file name.
  It fits nothing and writes nothing.
- **S3.** One task per d, learner and L, reps 3-12:
  ```bash
  sbatch --export=ALL,SHA=<sha>,OUT=$R/s3-corrected-<date> scripts/paper/corrected/s3.sbatch
  python -m npcc.experiments.study.corrected table --out $R/s3-corrected-<date>/d3 \
    --times summaries/s3_2026-12-24/a1_backend.csv
  ```
  - `kl` is read at the fitted PITs: margins, then correction, then the
    copula at `V`.
  - `copula_kl` is the copula factor alone, at the true PITs, with no
    correction term, for the constant copulas too.
  - `table` writes `table_s3a`, `table_s3a_pooled`, `table_s3a_constant`
    and `table_s3a_constant_pooled` under the arm names above. The
    quantities read `X - chain` and `X - vine-orders`, and `--paper-vine
    onedir` switches the second reference. `ref_*` and `cv_*` stay blank.
  - `table` also writes the rule for A1's learner on this estimator,
    `a1_backend_onedir.csv` and `a1_backend_orders.csv`, one per vine, in
    `a1_backend.csv`'s columns with `vine` and `note`. The rule is
    unchanged. A unit's joint KL is the mean of the chain and that vine at
    d = 3, and each learner is paired with the best over the ten series.
    The time columns are copied from the first version's file given by
    `--times`. The margins are the same and were not recomputed, and the
    `note` column says so. Without `--times` the verdict is withheld.
  - Each cell also writes:
    - `factors.csv`, in the pilot's format;
    - `corrected_pits.csv`, the SD of the corrected and uncorrected PITs
      per variable on the training and test days.
- **A1.** The stage runs from the finished TimesFM cells' stored PITs,
  quantiles and draws, and rebuilds Z from the station data:
  ```bash
  sbatch --array=0-<n-1> --export=ALL,SHA=<sha>,SHARDS=<n>,LENGTHS="730 365",NOZ=1,OUT=$R/a1-corrected-<date> scripts/paper/corrected/a1.sbatch
  python -m npcc.experiments.application.corrected collect \
    --config $R/a1-prepared/application_a1.toml --out $R/a1-corrected-<date>
  ```
  - **Interpreter.** A1 reads TimesFM's knot levels, so its job needs the
    timesfm package, which S3's does not. `a1.sbatch` runs a copy of S3's
    venv with `timesfm==3.0.2` added and nothing else changed. Each shard
    builds TabPFN-3 and TimesFM on the CPU before its first cell, so a
    missing package stops it in seconds.
  - **Log score**, per test day: the stored margins, then the correction,
    then the copula at `V`.
  - **Draws.** They are made on the run's scored days from its common
    random numbers. Each one goes from the copula to `V`, through the
    correction's inverse given Z to `U`, then through TimesFM's quantile
    function, rebuilt from the stored quantiles, to `Y`.
  - **Round-trip check.** Every cell checks that the correction gives back
    each draw. A draw whose inverse stops at the margins' clamp is counted
    and left out of that check.
  - **Scores.** The draws are scored as the run scores them, and again on
    the corrected independence copula's margins (`margins =
    independence`).
  - `collect` writes `a1_paired.csv` and `table_a1a.csv` in today's
    columns, every arm less `chain` and less each vine output.
  - `collect --n-boot`, `--seed` and `--block` set the bootstrap of every
    interval; by default 10,000 replicates, seed 2026 and blocks of
    `round(n_dates ** (1 / 3))` dates. `--extra-block 28` also writes
    `a1_paired_blocks28.csv`.
  - `a1_structures.csv` counts, per L, the stations whose vine mixture
    holds fewer structures than `possible`, which is `min(K, 3)`: three
    variables admit only three regular vines.
  - `a1_paired_first.csv` pairs each mixture's log score with its own
    first member's (`chain - chain-first`, `vine-orders -
    vine-orders-first`, and so on), in `a1_paired.csv`'s columns.
  - In `log_scores.csv`, `copula_logpdf` includes the correction's log
    density; for the corrected independence copula it is the correction
    alone. In `members.csv` it is the copula's alone.
  - It also writes `a1_station_scores.csv`, each station's mean over its
    days (`score`, `context_length`, `station`, `arm`, `value`). It covers
    the log score and every draw score on the arm's own margins, for
    chain, chain-noz (log score only), both vine outputs, both constant
    copulas and both independence copulas. It replaces the first version's
    `a1_added_after_l365_station_scores.csv` and
    `a1_added_after_l365_station_nll.csv`.
  - With `--learner timesfm`, the same code refits A1's own copula step on
    TimesFM's PITs, with no correction.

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
- **Figure S4-b**: `figure_s4b.csv`, KL against the mixture size `k`, every
  k from 1 to 10 from the K = 10 slice, so no step of the curve changes the
  card a member was fitted on.
  `s4b_agreement.csv` is `npcc.experiments.study.compare.member_agreement`
  of the slice's members 1-5 against S1's, the largest |difference| of the
  stored log ratios per cell and arm. Its differences come from the card
  type: the slice's first five members equal S1's in the cells that ran on
  S1's card type, and differ elsewhere.
- **The averaging gain in S1's cells**: `table_s4b_s1.csv`, written by S1's
  command, per DGP x d x n x backend and arm (the chain and the paper's
  vine): KL and copula KL of the mixture of the first k stored members,
  k = 1 to 5 (`kl_k1` to `kl_k5`), as Figure S4-b reads its curve, and
  k = 1 less k = 5 paired within a replicate (`kl_k1_k5`, its `_se` and
  `_units`). A one-direction member is its own one-direction density, an
  order-mixture member its structure's mean over orders.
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

**The one-direction and orders pass.** vm2 adds `-refit`, `-onedir` and
`-orders` to every cell of S4's four parts from 5499f38
(`~/s4onedir/s4onedir-run.sh`, status in `~/s4onedir/status-<part>.txt`,
`~/s4onedir/s4-onedir.finished` at the end), into
`~/rx/npcc/results/s4-onedir-5499f38/<part>`, one root per part
(`s4-svine`, `s4-pit`, `s4-pit5`, `s4-k`), each holding the added arms'
rows alone. `scripts/paper/s4_onedir_copy.sh` (run on vm2) copies each
finished part to `$R/s4-onedir-5499f38/<part>`, checks every file by MD5
on both sides, and only then deletes that part's two copies on vm2 (the
pass's output and `~/rx/npcc/results/<part>`, a duplicate of Baobab's
`$R/<part>`); it never deletes on Baobab. S4's command reads the roots
with `--added`, S1's part with the recal fill as S1 reads it:

```bash
npcc-summary s4 --in s1=$R/s1 --in s1=$R/s1-folds10-rerun \
  --in s1=$R/s1-vm2 --in s1=$R/s1-vm2moved-nori-d10 \
  --in s1=$R/s1-vm2-folds10-rerun --in s1=$R/s1-recal-fill-20261227 \
  --supersede $R/s1=$R/s1-folds10-rerun \
  --supersede $R/s1-vm2=$R/s1-vm2moved-nori-d10 \
  --supersede $R/s1-folds10-rerun=$R/s1-recal-fill-20261227 \
  --supersede $R/s1-vm2-folds10-rerun=$R/s1-recal-fill-20261227 \
  --supersede $R/s1-vm2=$R/s1-vm2-folds10-rerun --in k=$R/s4-k \
  --in svine=$R/s4-svine --in pit=$R/s4-pit --in pit5=$R/s4-pit5 \
  --added k=$R/s4-onedir-5499f38/s4-k \
  --added svine=$R/s4-onedir-5499f38/s4-svine \
  --added pit=$R/s4-onedir-5499f38/s4-pit \
  --added pit5=$R/s4-onedir-5499f38/s4-pit5 \
  --adopt s1:vine-folds10 --adopt s1:20=vine-folds20 \
  --adopt k:vine-folds10 --adopt svine:svine-folds10 \
  --arm vine-folds10-onedir --arm vine-folds10-orders \
  --arm svine-folds10-onedir --arm svine-folds10-orders \
  --arm vine-onedir --arm vine-orders --paper-vine onedir \
  --out summaries/s4
```

With the vine densities asked for, S4-a reads each training's paper vine
(S1's `vine-folds10-<vine>`, the in-sample and 5-fold parts'
`vine-<vine>`), S4-b's curve and S4-c the same, and
`table_s4_vines.csv` sets the versions side by side per part.

S1's cells hold the order mixture only where its pass reran them, so with
`--paper-vine orders` S4-a's 10-fold training may lack it for some
learners. `--paper-vine-fallback s4a=onedir` (S4-a alone, never a
default, refused with the paper's own vine) reads each unit's order
mixture where it holds it in every training, and its one-direction vine
in all three trainings otherwise, never one beside the other; each S4-a
table then says which vine its rows read (`vine_kind`), and
`paper_vine_fallback.csv` lists the units that fell back. Every other
table keeps the rule: a missing paper vine is listed, never replaced.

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

## The chain without covariates (S1, S4-d)

`chain-noz` is the cell's chain with the covariates left out of its
factors alone: the same orders, seeds, margins and stored transforms
(`--add-arm chain:noz`, docs/running-the-study.md). It is added to finished
TabPFN cells on their `copula_data.npz`, without refitting a margin, each
cell from the root S1's summary reads it from (its `--supersede` pairs
decide), into a new folder per root: `$R/chain-noz-s1-<date>/<root>` for
S1 at d = 5 and 10, `$R/chain-noz-s4d-<date>/s4d` for S4-d, and
`$R/chain-noz-s1d20-<date>/<root>` for S1 at d = 20. Each folder's
`manifest.json` names its root.

`scripts/paper/chain_noz.py --into <folder> [--into ...] --out <new>`
pairs every cell of the folders with the chain of the same key in its
root and writes `chain_noz.csv`: chain-noz less chain, joint (`kl`) and
copula (`copula_kl`) KL, paired within a replicate, by DGP, d, n and
backend in Table S1-d's columns, then pooled over n and the DGPs by d
(`dgp = n = all`), then over d as well; a positive value says the
covariates help the chain. `cells.csv` lists the cells and their roots.
The script prints counts alone, so a table of cells not yet read is
written unseen.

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
  not cited for it. Read through the one-direction pass, `npcc-summary a1`
  appends to `a1_added_after_l365_constant_paired.csv`, after those rows,
  each constant copula's log score less the one-direction vine mixture
  (`subtrahend = vine-mixture`, own margins, every test day, the same
  date-block interval), at the L the pass reached (L = 730). The constant
  copulas less the one-direction vine mixture are also in
  `table_a1a_supplement.csv` (every test day) and `table_a1a_rh_lt100.csv`
  (without the days at 100% relative humidity).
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

## S5, cost (main text, Section 3)

```bash
npcc-summary s5 --in $R/s5-6e1ffd2 --out summaries/s5 \
  --config configs/study_s5.toml --adopt vine-folds10 --adopt 20=vine-folds20
```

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
    mixture is the one-direction vine. Collect writes the run's arms
    alone; `npcc-summary a1` appends, after those rows, each constant
    copula less the one-direction vine mixture (where the pass reached)
    and less the chain mixture (every L), on the same days, with
    `mirrors = added_after_l365_constant_paired`. Every arm less the chain
    mixture and less the one-direction vine on these days is also
    `npcc-summary a1`'s `table_a1a_rh_lt100`.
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
  On corrected PITs (the main text's), `sbatch
  scripts/paper/tau_figure/s3_corrected.sbatch SRC OUT COMMIT --vine orders`
  on an RTX 3090, the card of the corrected run's cell: its copula step is
  fitted again from the stored PITs with the run's own settings, and nothing
  is drawn unless every arm reproduces the stored pointwise log ratios within
  0.001 at every point. It draws the chain, the vine averaged over its orders
  and both constant copulas, beside the truth given the past and the truth
  given the covariates alone. Result: `summaries/s3_corrected_2026-12-27/tau/`.
- **(c)** `scripts/paper/tau_figure/a1.sh SRC OUT L [SUMMARY]`, CPU only,
  from the draws the corrected A1 run `$R/a1-corrected-20261227` stored
  (`python -m npcc.experiments.tau_figure a1-corrected`): the chain, the
  vine averaged over its orders and both constant copulas, each read within
  a station and day, beside the tau of the observations' corrected PITs of
  the test days (`v_test`) within a station and month. A constant copula's
  tau is the same on every day and is written once. L = 365 runs at any
  time; L = 730 is refused until the run's `collect` output (SUMMARY, its
  `log_scores`) covers both context lengths and both constant copulas.
  The `a1` subcommand reads the earlier run `$R/a1-timesfm-20261224`.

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
