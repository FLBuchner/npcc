#!/bin/bash
# What evaluating the vine along all its orders adds to S5's averaged vine,
# on one TabPFN-3 cell per d (5, 10, 20, n = 1000, replicate 0) of
# $R/s5-6e1ffd2, on an RTX 3090, the card S5 used. S5's run folder is only
# read; OUT is a new file.
#
#   sbatch $SRC/scripts/paper/orders_timing/job.sbatch SRC OUT COMMIT
#SBATCH --job-name=orders-timing
#SBATCH --partition=shared-gpu
#SBATCH --gpus=1
#SBATCH --constraint=nvidia_geforce_rtx_3090
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
set -euo pipefail
SRC=${1:?the unpacked source}
OUT=${2:?a new output file}
COMMIT=${3:?the commit SRC was archived from}
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
PY=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113/bin/python
if [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) npcc $COMMIT"
CELLS=()
for d in "1c8f0e21__d5" "c74f3643__d10" "3437b309__d20"; do
  CELLS+=(--cell "iid__vine-b30df83c.${d}__n1000__tabpfn-quantiles__pf5__r0")
done
$PY "$SRC/scripts/paper/orders_timing/time_orders.py" --s5 "$R/s5-6e1ffd2" \
  "${CELLS[@]}" --out "$OUT"
