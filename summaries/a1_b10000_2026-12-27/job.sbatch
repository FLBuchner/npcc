#!/bin/bash
# A1's summary, first version, once per bootstrap: the steps of
# scripts/paper/a1_additions/job.sbatch on the finished run, but for the
# constant copulas, whose stored scores are summarized again (again.py) so
# that nothing is drawn anew. Task 0 is the paper's (10,000 replicates, seed
# 2026, the defaults), tasks 1 and 2 take the seeds 1 and 2, and task 3 has
# the 500 replicates of the summary before, whose intervals it must give back.
#SBATCH --job-name=a1-b10000
#SBATCH --partition=shared-cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-b10000-20261227/logs/%A_%a.out
set -euo pipefail
S=/srv/beegfs/scratch/users/v/vattert
R=$S/npcc-runs
SHA=8c9f7b1e3577139abe8820e679eb3bd365cc3a70
SRC=$R/boot-src-$SHA
HERE=$R/a1-b10000-20261227
NAMES=(b10000-seed2026 b10000-seed1 b10000-seed2 b500-seed2026)
SETTINGS=("10000 2026" "10000 1" "10000 2" "500 2026")
OUT=$HERE/${NAMES[$SLURM_ARRAY_TASK_ID]}
RUN=$R/a1-timesfm-20261224
FINAL=$R/a1-final-20261227
ONEDIR=$R/a1-onedir-8582a78/L730
CONFIG=$R/a1-prepared/application_a1.toml
[ "$(cat "$SRC/COMMIT")" = "$SHA" ] || { echo "$SRC is not $SHA"; exit 1; }
mkdir "$OUT"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
$PY -c 'import npcc, sys; print("npcc from", npcc.__file__, file=sys.stderr)'
# shellcheck disable=SC2206
STEP=("$HERE/again.py" ${SETTINGS[$SLURM_ARRAY_TASK_ID]})
$PY "${STEP[@]}" collect --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN" --out "$OUT/collect" --require-complete --onedir "$ONEDIR"
$PY "${STEP[@]}" constant "$CONFIG" "$RUN" "$FINAL/constant" "$OUT/constant"
mkdir "$OUT/stage"
ln -s "$RUN/cells" "$RUN/manifest.json" "$OUT/collect/selection.json" "$OUT/stage/"
for f in "$OUT"/collect/summary_*.csv "$OUT"/constant/summary_*.csv \
  "$OUT"/collect/rescored_draws.csv "$FINAL"/constant/constant_log_scores.csv \
  "$FINAL"/constant/constant_draw_scores.csv; do
  ln -s "$f" "$OUT/stage/"
done
$PY "${STEP[@]}" a1 --in "$OUT/stage" --out "$OUT/a1" --format csv \
  --onedir "$ONEDIR"
$PY "$SRC/scripts/paper/a1_additions/check.py" "$OUT/a1" > "$OUT/check.txt"
echo "$SHA" > "$OUT/COMMIT"
