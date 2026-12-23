#!/usr/bin/env bash
# The feature-transform pilot as it ran on 2026-12-23 (see scripts/paper/README.md):
# S3 d=3, L=365, reps 0-2, chain arm, identity and probit features, all three
# forecasters. Two configs, two output directories under one OUT; one GPU job
# per cell (--shard i/K), positions from --list-cells. Run from the hub, one
# stage at a time: prep | gpu | list | collect. WT is the checkout rx syncs to
# Baobab; it defaults to the one holding this script.
set -euo pipefail
WT=${WT:-$(cd "$(dirname "$0")/../../.." && pwd)}
STAGE=${1:?prep | gpu | list | collect}
ALLOC=${ALLOC:-15393282}
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
CK=/srv/beegfs/scratch/users/v/vattert/npcc-ckpt
OUT=$R/ft-pilot-20261223
UVENV='export PATH=/srv/beegfs/scratch/users/v/vattert/npcc-app/bin:$PATH UV_CACHE_DIR=/srv/beegfs/scratch/users/v/vattert/uv-cache UV_PYTHON_INSTALL_DIR=/srv/beegfs/scratch/users/v/vattert/uv-python'
SBATCH='--partition=private-ruch-gpu,shared-gpu --gpus=1 --constraint=COMPUTE_TYPE_AMPERE --time=04:00:00 --nice=100'
cd "$WT"
LISTS=$(mktemp -d)
case $STAGE in
prep)
  rx run cluster1 --name ftp-prep --in "$ALLOC" --wait --cpus 2 --mem 8G -- bash -lc "$UVENV && set -e
test ! -e $OUT || { echo 'refusing: $OUT exists'; exit 1; }
uv sync -q --python 3.12 --managed-python --extra cu130 --extra experiments --extra timesfm --extra tsicl --extra timestral
mkdir -p $OUT
for ft in identity probit; do
  sed -e 's#~/.cache/npcc/#$CK/#' configs/pilot_ft_\$ft.toml > $OUT/\$ft.toml
  UV_NO_SYNC=1 uv run npcc-study --config $OUT/\$ft.toml --out $OUT/\$ft --list-cells | tee $OUT/\$ft.cells.tsv
done"
  ;;
list)
  rx run cluster1 --no-push --force --name ftp-list --in "$ALLOC" --wait --cpus 1 --mem 4G -- bash -lc "$UVENV && for ft in identity probit; do UV_NO_SYNC=1 uv run npcc-study --config $OUT/\$ft.toml --out $OUT/\$ft --list-cells; done"
  ;;
gpu)
  # Positions come from the prep stage's cell lists (fetched to the hub).
  for ft in identity probit; do
    ssh baobab "cat $OUT/$ft.cells.tsv" > $LISTS/$ft.cells.tsv
    K=$(wc -l < $LISTS/$ft.cells.tsv)
    while IFS=$'\t' read -r pos rep key status; do
      [ "$status" = done ] && continue
      b=$(echo "$key" | awk -F__ '{print $5}')
      rx run cluster1 --no-push --force --name "ftp-$ft-$b-r$rep" --sbatch "$SBATCH" \
        --cpus 4 --mem 32G -- bash -lc "$UVENV && UV_NO_SYNC=1 uv run npcc-study --config $OUT/$ft.toml --out $OUT/$ft --format csv --shard $pos/$K --resume"
    done < $LISTS/$ft.cells.tsv
  done
  ;;
collect)
  rx run cluster1 --no-push --force --name ftp-collect --in "$ALLOC" --wait --cpus 2 --mem 16G -- \
    bash -lc "$UVENV && for ft in identity probit; do UV_NO_SYNC=1 uv run npcc-study --config $OUT/\$ft.toml --out $OUT/\$ft --format csv --resume; done"
  ;;
esac
