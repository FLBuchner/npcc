#!/bin/bash
# The constant copulas of vm2's S1 cells, on text-analytics-vm2 itself,
# inside the agents' slice (12 GB, 6 cores for every agent together), once
# vm2's S1 loops have ended. vm2's cells keep their transforms in
# copula_data.npz, which never reached Baobab; the true test transforms are
# drawn again from the configurations and checked against the cells'.
#
#   scripts/paper/constant_copulas/s1_vm2.sh OUT EXCLUDED
#
# OUT: a new folder under ~/rx/npcc/results; EXCLUDED: a file of the cell
# keys Baobab's job covers (its OUT/s1/constant.json "written", and the
# keys of $R/s1-vm2moved-nori-d10), one per line, left out here.
set -euo pipefail
OUT=${1:?a new output folder}
EXCLUDED=${2:?the keys covered on Baobab}
RES=$HOME/rx/npcc/results
cd "$HOME/npcc-const"
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
IN=(--in "$RES/s1")
DIRS=("$RES/s1")
if [ -d "$RES/s1-folds10-rerun/cells" ]; then
  # vm2's old-source cells, rerun whole, are read in place of the first copy.
  IN+=(--in "$RES/s1-folds10-rerun" --supersede "$RES/s1=$RES/s1-folds10-rerun")
  DIRS+=("$RES/s1-folds10-rerun")
fi
KEYS=$(comm -23 \
  <(for d in "${DIRS[@]}"; do
      find "$d/cells" -mindepth 1 -maxdepth 1 -type d -printf '%f\n'
    done | grep -E '__d(5|10)__' | sort -u) \
  <(sort -u "$EXCLUDED"))
XDG_RUNTIME_DIR=/run/user/1002 systemd-run --user --scope --quiet \
  --slice=npcc-agents.slice env CUDA_VISIBLE_DEVICES= \
  PATH="$HOME/.local/bin:$PATH" UV_NO_SYNC=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPCC_COMMIT="$(git rev-parse HEAD)" \
  nice -n 19 uv run python -m npcc.experiments.study.constant \
  --format parquet --workers 4 --out "$OUT" "${IN[@]}" \
  --config configs/study_s1_tabpfn_nori.toml --base-seed 317 \
  --cells $KEYS
