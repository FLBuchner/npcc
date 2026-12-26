#!/bin/bash
# The constant copulas of S4-d's cells, on text-analytics-vm2, right after
# S4-d's run there (~/s4d-launch.sh, into ~/rx/npcc/results/s4d) and
# inside the agents' slice (12 GB, 6 cores for every agent together).
# The cells keep their transforms in copula_data.npz; the true test
# transforms are drawn again from configs/study_s4d.toml, whose cells draw
# with S1's seeds (seeds_from), and checked against the cells'.
#
#   scripts/paper/constant_copulas/s4d_vm2.sh OUT
#
# OUT: a new folder ~/rx/npcc/results/constant-s4d-<date>, copied to
# Baobab as $R/constant-s4d-<date> for the S4-d summary.
set -euo pipefail
OUT=${1:?a new output folder}
RES=$HOME/rx/npcc/results
cd "$HOME/npcc-const"
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
XDG_RUNTIME_DIR=/run/user/1002 systemd-run --user --scope --quiet \
  --slice=npcc-agents.slice env CUDA_VISIBLE_DEVICES= \
  PATH="$HOME/.local/bin:$PATH" UV_NO_SYNC=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPCC_COMMIT="$(git rev-parse HEAD)" \
  nice -n 19 uv run python -m npcc.experiments.study.constant \
  --format parquet --workers 4 --out "$OUT" --in "$RES/s4d" \
  --adopt vine-folds10 --config configs/study_s4d.toml --base-seed 317
