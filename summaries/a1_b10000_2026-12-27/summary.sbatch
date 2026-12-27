#!/bin/bash
# The summary stage of A1, first version, once per bootstrap, on the inputs
# that job.sbatch staged, from #170's source: it holds #161, which adds the
# constant copulas less the one-direction vine to the two paired tables, and
# #157, which job.sbatch ran from, does not. The tasks are job.sbatch's.
#SBATCH --job-name=a1-b10000-summary
#SBATCH --partition=shared-cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-b10000-20261227/logs/summary-%A_%a.out
set -euo pipefail
S=/srv/beegfs/scratch/users/v/vattert
R=$S/npcc-runs
SHA=66dc372bc14ed56a2a264e8b02c120c4effd9df6
SRC=$R/boot-src-$SHA
HERE=$R/a1-b10000-20261227
NAMES=(b10000-seed2026 b10000-seed1 b10000-seed2 b500-seed2026)
SETTINGS=("10000 2026" "10000 1" "10000 2" "500 2026")
OUT=$HERE/${NAMES[$SLURM_ARRAY_TASK_ID]}/a1-${SHA:0:7}
[ "$(cat "$SRC/COMMIT")" = "$SHA" ] || { echo "$SRC is not $SHA"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
$PY -c 'import npcc, sys; print("npcc from", npcc.__file__, file=sys.stderr)'
# shellcheck disable=SC2086
$PY "$HERE/summary_again.py" ${SETTINGS[$SLURM_ARRAY_TASK_ID]} \
  --in "$OUT/../stage" --out "$OUT" --format csv \
  --onedir $R/a1-onedir-8582a78/L730
$PY "$SRC/scripts/paper/a1_additions/check.py" "$OUT" > "$OUT-check.txt"
