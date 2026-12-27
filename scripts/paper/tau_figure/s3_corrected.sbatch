#!/bin/bash
# Panel (b) of the figure of Kendall's tau against Z on corrected PITs: S3,
# d = 3, series 3, TimesFM, L = 730. The cell's copula step is fitted again
# from its stored PITs with the corrected run's own settings (its
# corrected.json), on an RTX 3090, the card the run fitted it on, and every
# arm is checked against the run's stored pointwise log ratios (every point,
# every member's mean and the mixture's mean within 0.001); no draw is taken
# unless every arm passes, and the job then ends with status 3. The chain and
# both constant copulas are drawn, with the truth given the past and the
# truth given the covariates alone on the same uniforms.
#
#   sbatch $SRC/scripts/paper/tau_figure/s3_corrected.sbatch SRC OUT COMMIT
#
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder outside every run folder, which are only
# read. A dry run on the CPU comes first and checks the inputs.
#SBATCH --job-name=tau-s3-corrected
#SBATCH --partition=shared-gpu
#SBATCH --gpus=1
#SBATCH --constraint=nvidia_geforce_rtx_3090
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
COMMIT=${3:?the commit SRC was archived from}
shift 3
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
CONFIG=$R/s3-d3-20261223-probit.toml
STORED=$R/s3-d3-onedir-1b69cf6
CORRECTED=$R/s3-corrected-20261227/d3
S1=$R/corrected-src-088add94caaacf88d879c50d96eb3f1b115bb9d4/configs/study_s1.toml
CELL=forecasting__seasonal-be4641fb.a490bb81__d3__n1460__timesfm__L730__native__r3
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
if [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT PYTHONPATH=$SRC/src
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$SRC"
$PY -c "import npcc, os, sys; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('$SRC/src')) else 5)" || exit 5
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) npcc $COMMIT"
ARGS=(s3-corrected --config "$CONFIG" --stored "$STORED"
  --corrected "$CORRECTED" --s1-config "$S1" --cell "$CELL" --out "$OUT")
CUDA_VISIBLE_DEVICES="" $PY -m npcc.experiments.tau_figure "${ARGS[@]}" \
  --dry-run
start=$(date +%s)
status=0
$PY -m npcc.experiments.tau_figure "${ARGS[@]}" --device cuda "$@" || status=$?
echo "wall seconds $(( $(date +%s) - start )), status $status"
exit $status
