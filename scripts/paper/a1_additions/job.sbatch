#!/bin/bash
# A1's summary over both context lengths, with the tables added after the
# L = 365 results: one CPU job, no fit and no draw.
#
#   sbatch scripts/paper/a1_additions/job.sbatch SRC OUT COMMIT
#
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder, outside the run folder; COMMIT: the full
# commit, recorded as the summary's provenance. The run folder is only read.
# The job refuses, before any score, unless every cell of both context
# lengths is finished and holds the recal arm.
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

# Every cell of both L finished and holding recal, or no score at all.
$PY "${APP[@]}" ready --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN"

$PY "${APP[@]}" collect --config "$CONFIG" --backend timesfm --format csv \
  --run "$RUN" --out "$OUT/collect" --require-complete

# npcc-summary a1 reads the summary_* files beside the cells it is given.
mkdir -p "$OUT/stage"
ln -s "$RUN/cells" "$OUT/stage/cells"
for f in "$OUT"/collect/summary_*.csv; do
  ln -s "$f" "$OUT/stage/"
done
$PY -m npcc.experiments.summary.cli a1 --in "$OUT/stage" --out "$OUT/a1" \
  --format csv

$PY "$SRC/scripts/paper/a1_additions/check.py" "$OUT/a1" | tee "$OUT/check.txt"
