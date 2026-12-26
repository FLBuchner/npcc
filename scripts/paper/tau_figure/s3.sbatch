#!/bin/bash
# Panel (b) of the figure of Kendall's tau against Z: S3, d = 3, series 3,
# TimesFM, L = 730. The cell stored no transforms, so its margins are fitted
# again and checked against the stored ones (each margin's mean test log
# density, and their sum, within 0.001), then the chain and the vine are
# rebuilt and checked against the stored arms (within 0.001); no draw is
# taken unless every check passes. On an RTX 3080, the card the cell's chain
# and vine were fitted on, and in the environment the run fitted the cell
# in (the s3-relaunch tree's .venv: timesfm 3.0.2, torch 2.9.1), so the
# refit is compared with a fit of the same packages. A dry run comes first:
# it creates every backend on the CPU, and a missing package or model path
# ends the job before any fit. Run the same dry run on the login node before
# submitting:
#
#   PYTHONPATH=$SRC/src CUDA_VISIBLE_DEVICES= $VENV/bin/python \
#     -m npcc.experiments.tau_figure s3 ... --out OUT --dry-run
#
#   sbatch $SRC/scripts/paper/tau_figure/s3.sbatch SRC OUT COMMIT [--dry-run]
#
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder, outside the run folder, which is only
# read. The constant copulas are fitted on the refitted margins' training
# transforms (npcc.experiments.constant.constant_samplers).
#SBATCH --job-name=tau-s3
#SBATCH --partition=shared-gpu
#SBATCH --gpus=1
#SBATCH --constraint=nvidia_geforce_rtx_3080
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --nice=200
#SBATCH --output=%x-%j.out
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
COMMIT=${3:?the commit SRC was archived from}
shift 3
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
RUN=$R/s3-d3-20261223-probit
CONFIG=$R/s3-d3-20261223-probit.toml
CELL=forecasting__seasonal-be4641fb.a490bb81__d3__n1460__timesfm__L730__native__r3
# The environment the run computed this cell in.
VENV=/srv/beegfs/scratch/users/v/vattert/rx/npcc/wt-s3-relaunch/src/.venv
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
if [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT
export PYTHONPATH=$SRC/src
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$VENV/bin/python
$PY -c "import npcc, os, sys; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('$SRC/src')) else 5)" || exit 5
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) npcc $COMMIT"
ARGS=(s3 --config "$CONFIG" --in "$RUN" --cell "$CELL" --fmt csv --out "$OUT")
CUDA_VISIBLE_DEVICES="" $PY -m npcc.experiments.tau_figure "${ARGS[@]}" \
  --dry-run
exec $PY -m npcc.experiments.tau_figure "${ARGS[@]}" --device cuda "$@"
