#!/bin/bash
# Panel (c) of the figure of Kendall's tau against Z: A1, temperature and
# relative humidity by month, from the draws the TimesFM run stored. CPU
# only. L = 365 (the supplement) may run at any time; L = 730 (the figure)
# is refused until the final A1 summary covers both context lengths and the
# constant copulas: pass that summary's folder, which holds table_a1a.csv.
#
#   bash $SRC/scripts/paper/tau_figure/a1.sh SRC OUT L [SUMMARY] [--dry-run]
#
# SRC: an unpacked `git archive` of npcc with the full commit in
# $SRC/COMMIT; OUT: a new folder. The constant copulas are fitted per
# station as the constant stage fits them (npcc.experiments.application.
# constant.constant_samplers_at), on the run's configuration.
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
RUN=$R/a1-timesfm-20261224
CONFIG=$R/a1-prepared/application_a1.toml
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
export NPCC_COMMIT=$(cat "$SRC/COMMIT") PYTHONPATH=$SRC/src
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
exec $VENV/bin/python -m npcc.experiments.tau_figure a1 --in "$RUN" \
  --context-length "$L" --a1-config "$CONFIG" --out "$OUT" "${SUMMARY[@]}" \
  "$@"
