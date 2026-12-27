#!/bin/bash
# S3 on corrected PITs: the tables again from 5f62a6c, for pit_spread.csv
# (the PITs' SD before and after the correction over the series), into a new
# summary folder; each d's cells are a symlink to the run's own (read only).
#SBATCH --job-name=s3-corrected-spread
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/s3-corrected-20261227/logs/spread-%j.out
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SHA=5f62a6cd6652b9cbfd7cee83ce7c7bbab06cf87c
SRC=$R/corrected-src-$SHA
RUN=$R/s3-corrected-20261227
OUT=$RUN/summary-${SHA:0:7}
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)"
for d in d3 d5; do
  dest=$OUT/orders/$d
  mkdir -p "$dest"
  ln -s "$RUN/$d/cells" "$dest/cells"
  $PY -m npcc.experiments.study.corrected table --out "$dest" \
    --paper-vine orders --times "$SRC/summaries/s3_2026-12-24/a1_backend.csv" \
    --truth "$R/truth-covariates-20261227-checked/$d/truth_covariates.csv"
done
cp "$RUN/spread-5f62a6c.sbatch" "$OUT/spread.sbatch"
echo "$SHA" > "$OUT/COMMIT"
echo "S3 tables again from $SRC with --paper-vine orders, for pit_spread.csv; job script spread.sbatch." >> "$OUT/COMMIT"
