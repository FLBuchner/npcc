#!/bin/bash
# A1 on corrected PITs: `collect` of the 262 cells, once per bootstrap. Task 0
# is the paper's (10,000 replicates, seed 2026, the defaults), tasks 1 and 2
# take the seeds 1 and 2, and task 3 has the 500 replicates of the summary
# before, whose intervals it must give back. Each writes a new folder whose
# cells are a symlink to the run's own (read only). Prints no value.
#SBATCH --job-name=a1-corrected-b10000
#SBATCH --partition=shared-cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-corrected-b10000-20261227/logs/%A_%a.out
set -euo pipefail
S=/srv/beegfs/scratch/users/v/vattert
R=$S/npcc-runs
SHA=66dc372bc14ed56a2a264e8b02c120c4effd9df6
SRC=$R/boot-src-$SHA
RUN=$R/a1-corrected-20261227
NAMES=(b10000-seed2026 b10000-seed1 b10000-seed2 b500-seed2026)
SETTINGS=("" "--seed 1" "--seed 2" "--n-boot 500")
OUT=$R/a1-corrected-b10000-20261227/${NAMES[$SLURM_ARRAY_TASK_ID]}
PY=$S/npcc-corrected-a1-venv-a763113-timesfm/bin/python
[ "$(cat "$SRC/COMMIT")" = "$SHA" ] || { echo "$SRC is not $SHA"; exit 1; }
mkdir "$OUT"
ln -s "$RUN/cells" "$OUT/cells"
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)"
start=$(date +%s)
# shellcheck disable=SC2086
$PY -m npcc.experiments.application.corrected collect \
  --config $R/a1-prepared/application_a1.toml --backend timesfm \
  --extra-block 28 ${SETTINGS[$SLURM_ARRAY_TASK_ID]} --out "$OUT"
echo "collect wall seconds $(( $(date +%s) - start ))"
echo "$SHA" > "$OUT/COMMIT"
