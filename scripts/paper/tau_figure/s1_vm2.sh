#!/bin/bash
# Panel (a) of the figure of Kendall's tau against Z: S1's vine process,
# d = 5, n = 1000, TabPFN-3, repetition 0. The cell stored its transforms,
# so the chain and the one-direction vine (vine-folds10) are rebuilt on them
# and checked against the stored arms (within 0.001); no draw is taken
# unless both pass. On text-analytics-vm2, the card the cell's vine was
# fitted on, and only once the S1 loop has released the GPU.
#
#   bash $SRC/scripts/paper/tau_figure/s1_vm2.sh SRC OUT [--dry-run]
#
# SRC: a checkout of npcc at the commit to run, with its own .venv (cu130);
# OUT: a new folder, outside the run folder, which is only read.
# The constant copulas are fitted on the stored transforms
# (npcc.experiments.constant.constant_samplers). A run that is not a dry
# run pauses the S1 loop (~/s1-vm2-skip.pause) and waits for the GPU to be
# free before it starts, and lifts the pause when it ends.
set -euo pipefail
SRC=${1:?a checkout of npcc}
OUT=${2:?a new output folder}
shift 2
RUN=$HOME/rx/npcc/results/s1
CELL=iid__vine-b30df83c.8e98e99c__d5__n1000__tabpfn-quantiles__pf5__r0
PAUSE=$HOME/s1-vm2-skip.pause
COMMIT=$(git -C "$SRC" rev-parse HEAD)
export PATH=$HOME/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=$SRC/.venv
export UV_NO_SYNC=1 PYTHONPATH=$SRC/src NPCC_COMMIT=$COMMIT HF_HUB_OFFLINE=1
# The CPU is shared with other users: cap the threads.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
set -a
# shellcheck source=/dev/null
. "$HOME/npcc/.env"
set +a
dry=0
for arg in "$@"; do
  [ "$arg" = "--dry-run" ] && dry=1
done
cd "$SRC"
ARGS=(s1 --config configs/study_s1_tabpfn_nori.toml --in "$RUN" --cell "$CELL"
  --out "$OUT")
# Every backend created on the CPU first: a missing package ends the run
# before the GPU wait.
CUDA_VISIBLE_DEVICES="" uv run python -m npcc.experiments.tau_figure \
  "${ARGS[@]}" --dry-run
if [ "$dry" = 1 ]; then
  exit 0
else
  touch "$PAUSE"
  trap 'rm -f "$PAUSE"' EXIT
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    sleep 60
  done
fi
echo "$(hostname) npcc $COMMIT"
uv run python -m npcc.experiments.tau_figure "${ARGS[@]}" --device cuda "$@"
