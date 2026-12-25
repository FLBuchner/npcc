#!/bin/bash
# A1's summary over both context lengths, with the tables added after the
# L = 365 results: one CPU job, no fit and no draw.
#
#   sbatch scripts/paper/a1_additions/job.sbatch SRC OUT
#
# SRC: a `git archive` of the npcc commit, unpacked; OUT: a new folder,
# outside the run folder. The run folder is only read.
#SBATCH --job-name=a1-additions
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
RUN=$R/a1-timesfm-20261224
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
export PYTHONPATH=$SRC/src
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$VENV/bin/python
$PY -c 'import npcc, sys; print("npcc from", npcc.__file__, file=sys.stderr)'

$PY -m npcc.experiments.application.cli collect \
  --config $R/a1-prepared/application_a1.toml --backend timesfm \
  --format csv --run "$RUN" --out "$OUT/collect"

# npcc-summary a1 reads the summary_* files beside the cells it is given.
mkdir -p "$OUT/stage"
ln -s "$RUN/cells" "$OUT/stage/cells"
for f in "$OUT"/collect/summary_*.csv; do
  ln -s "$f" "$OUT/stage/"
done
$PY -m npcc.experiments.summary.cli a1 --in "$OUT/stage" --out "$OUT/a1" \
  --format csv

$PY "$SRC/scripts/paper/a1_additions/check.py" "$OUT/a1" | tee "$OUT/check.txt"
