#!/bin/bash
# The constant copulas of one same-card rebuild cell of S1: its
# pseudo-observations, then the constant pass on them, each into a folder
# of its own. One small CPU job; nothing is written under an input.
#
#   sbatch scripts/paper/constant_copulas/samecard.sbatch SRC OUT COMMIT KEY
#
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder; KEY: the cell's key in
# $R/s1-rebuild-samecard. The pseudo-observations are written for every
# finished cell of $R/s1-rebuild-samecard, so their run folder is the one
# the constant pass reads, and the constant pass adds its arms to KEY
# alone. Outputs: OUT/pseudo-obs/s1 and OUT/s1, which the S1 summary reads
# with --in OUT/s1 --supersede $R/s1-rebuild-samecard=OUT/s1.
#SBATCH --job-name=constant-samecard
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
COMMIT=${3:?the commit SRC was archived from}
KEY=${4:?the cell key}
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
IN=$R/s1-rebuild-samecard
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
if [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT" >&2
  exit 1
fi
if [ ! -f "$IN/cells/$KEY/DONE" ]; then
  echo "KEY must name a finished cell of $IN; got $KEY" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$VENV/bin/python
mkdir -p "$OUT"
echo "$COMMIT" > "$OUT/COMMIT"
cd "$SRC"

$PY -m npcc.experiments.summary.cli s1 --pseudo-obs --in "$IN" \
  --adopt vine-folds10 --adopt 20=vine-folds20 --out "$OUT/pseudo-obs/s1" \
  --config configs/study_s1_tabicl.toml --config configs/study_s1_d20.toml \
  --config configs/study_s1_tabpfn_nori.toml

$PY -m npcc.experiments.study.constant --format parquet \
  --workers "$SLURM_CPUS_PER_TASK" --pseudo-obs "$OUT/pseudo-obs/s1" \
  --in "$IN" --adopt vine-folds10 --adopt 20=vine-folds20 --cells "$KEY" \
  --out "$OUT/s1"
