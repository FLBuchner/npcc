#!/bin/bash
# A1's summary over both context lengths, with the tables added after the
# L = 365 results: one CPU job. No margin or vine is fitted, and only the
# constant copulas draw.
#
#   sbatch scripts/paper/a1_additions/job.sbatch SRC OUT COMMIT [ONEDIR]
#
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder, outside the run folder; COMMIT: the full
# commit, recorded as the summary's provenance; ONEDIR, optional: the
# one-direction pass's folder for the run, which every cell at L = 730 must
# be in, read by the collect and the summary with --onedir. The run folder
# is only read.
# The job refuses, before any score and before writing anything, unless
# every cell's read-out passes the constant stage's checks; then, before any
# score, unless every cell of both context lengths is finished and holds
# the recal arm.
#SBATCH --job-name=a1-additions
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
COMMIT=${3:?the commit SRC was archived from}
ONEDIR=${4:-}
ONEDIR_ARGS=()
if [ -n "$ONEDIR" ]; then
  ONEDIR_ARGS=(--onedir "$ONEDIR")
fi
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
RUN=$R/a1-timesfm-20261224
CONFIG=$R/a1-prepared/application_a1.toml
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
if [ -f "$SRC/COMMIT" ] && [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT against $(cat "$SRC/COMMIT")" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT
export PYTHONPATH=$SRC/src
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$VENV/bin/python
$PY -c 'import npcc, sys; print("npcc from", npcc.__file__, file=sys.stderr)'
APP=(-m npcc.experiments.application.cli)

# First, before anything is written: the constant stage's read-out checks
# (the stored quantiles rebuilt within 1e-9, the independence draws given
# back) on every cell of both L. No score is read or printed.
$PY "${APP[@]}" constant --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN" --check-only --knots 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 \
  --workers "$SLURM_CPUS_PER_TASK"

# Every cell of both L finished and holding recal, or no score at all.
$PY "${APP[@]}" ready --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN"

$PY "${APP[@]}" collect --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN" --out "$OUT/collect" --require-complete "${ONEDIR_ARGS[@]}"

# The constant copulas, from the arrays every cell stored. The criterion is
# npcc.experiments.constant.SELECTION_CRITERION, recorded in constant.json.
# The venv lacks TimesFM's package, so its knots are given: the checkpoint's
# config.json "quantiles"; a wrong list fails the check against the stored
# quantiles before any score.
$PY "${APP[@]}" constant --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN" --out "$OUT/constant" --require-complete \
  --knots 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 \
  --workers "$SLURM_CPUS_PER_TASK"

# npcc-summary a1 reads the summary_* files beside the cells it is given.
mkdir -p "$OUT/stage"
ln -s "$RUN/cells" "$OUT/stage/cells"
# The run's signature, which --onedir checks, and whether collect read the
# one-direction vine, which says how the summary_* tables name the vines.
ln -s "$RUN/manifest.json" "$OUT/stage/manifest.json"
ln -s "$OUT/collect/selection.json" "$OUT/stage/selection.json"
# The per-issue tables Table A1-a's intervals read: the centered variogram
# score and the constant copulas' scores.
for f in "$OUT"/collect/summary_*.csv "$OUT"/constant/summary_*.csv \
  "$OUT"/collect/rescored_draws.csv "$OUT"/constant/constant_log_scores.csv \
  "$OUT"/constant/constant_draw_scores.csv; do
  ln -s "$f" "$OUT/stage/"
done
$PY -m npcc.experiments.summary.cli a1 --in "$OUT/stage" --out "$OUT/a1" \
  --format csv "${ONEDIR_ARGS[@]}"

$PY "$SRC/scripts/paper/a1_additions/check.py" "$OUT/a1" | tee "$OUT/check.txt"
