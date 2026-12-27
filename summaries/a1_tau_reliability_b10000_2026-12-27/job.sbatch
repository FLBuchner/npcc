#!/bin/bash
# The dependence the corrected application predicts for each day against the
# observed one, with four checks of the comparison, once per bootstrap. Task 0
# is the paper's (10,000 replicates, seed 2026, the defaults), tasks 1 and 2
# take the seeds 1 and 2, and task 3 has the 500 replicates of the tables
# before, whose intervals it must give back. CPU only; reads the stored draws
# and PITs and the observations of 2021, fits nothing.
#SBATCH --job-name=a1-tau-b10000
#SBATCH --account=ruch
#SBATCH --partition=shared-cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-tau-reliability-b10000-20261227/logs/%A_%a.out
set -euo pipefail
S=/srv/beegfs/scratch/users/v/vattert
R=$S/npcc-runs
SHA=3d99743e0cbb834c9650352b6df200a748c2d642
SRC=$R/boot-src-$SHA
NAMES=(b10000-seed2026 b10000-seed1 b10000-seed2 b500-seed2026)
SETTINGS=("" "--seed 1" "--seed 2" "--n-boot 500")
OUT=$R/a1-tau-reliability-b10000-20261227/${NAMES[$SLURM_ARRAY_TASK_ID]}
[ "$(cat "$SRC/COMMIT")" = "$SHA" ] || { echo "$SRC is not $SHA"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
# shellcheck disable=SC2086
PYTHONPATH=$SRC/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $S/npcc-prepared-gpu-venv-a763113/bin/python \
  $SRC/scripts/paper/tau_reliability.py --cells $R/a1-corrected-20261227/cells \
  --out "$OUT" --workers 8 --config $SRC/configs/application_a1.toml \
  --data-dir $S/npcc-data/meteoswiss_zanetta2023 \
  ${SETTINGS[$SLURM_ARRAY_TASK_ID]}
echo "$SHA" > "$OUT/COMMIT"
