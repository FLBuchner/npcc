#!/bin/bash
# Panel (c) of the figure of Kendall's tau against Z: A1, temperature and
# relative humidity by month, from the draws the corrected A1 run stored
# (chain, vine-orders and both constant copulas), beside the tau of the
# observations' corrected PITs. CPU only. L = 365 (the supplement) may run
# at any time; L = 730 (the figure) is refused until the run's collect
# output covers both context lengths and the constant copulas: pass that
# folder, which holds log_scores.csv.
#
#   bash $SRC/scripts/paper/tau_figure/a1.sh SRC OUT L [SUMMARY] [--dry-run]
#
# SRC: an unpacked `git archive` of npcc with the full commit in
# $SRC/COMMIT; OUT: a new folder. The run is only read.
set -euo pipefail
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
L=${3:?the context length}
shift 3
SUMMARY=()
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  SUMMARY=(--summary "$1")
  shift
fi
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
RUN=$R/a1-corrected-20261227
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
export NPCC_COMMIT=$(cat "$SRC/COMMIT") PYTHONPATH=$SRC/src
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
exec $VENV/bin/python -m npcc.experiments.tau_figure a1-corrected \
  --in "$RUN" --context-length "$L" --out "$OUT" "${SUMMARY[@]}" "$@"
