#!/bin/bash
# S3 opening tables on corrected PITs: both vine versions, d = 3 and 5, from
# the pinned merge of #168 into #170. Writes only under a new summary folder;
# each d's cells are a symlink to the run's own (read only). Prints no value.
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SHA=790c04a98ddd31d862c1618415efb8410e60fbd2
SRC=$R/corrected-src-$SHA
RUN=$R/s3-corrected-20261227
OUT=$RUN/summary-${SHA:0:7}
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)"
for vine in orders onedir; do
  for d in d3 d5; do
    dest=$OUT/$vine/$d
    mkdir -p "$dest"
    ln -s "$RUN/$d/cells" "$dest/cells"
    nice $PY -m npcc.experiments.study.corrected table --out "$dest" \
      --paper-vine "$vine" --times "$SRC/summaries/s3_2026-12-24/a1_backend.csv" \
      --truth "$R/truth-covariates-20261227-checked/$d/truth_covariates.csv" \
      2>&1 | grep -v "^ *$" | tail -2
  done
done
cp "$0" "$OUT/tables.sh"
{
  echo "$SHA"
  echo "S3 on corrected PITs, the opening tables: python -m npcc.experiments.study.corrected table"
  echo "from the git archive $SRC (#168's corrected-pits a76e4fd merged into #170's truth-covariates),"
  echo "--paper-vine orders and onedir (folders orders/ and onedir/), d3/ and d5/ each, with"
  echo "--times summaries/s3_2026-12-24/a1_backend.csv (the learner rule's times, the first version's) and"
  echo "--truth \$R/truth-covariates-20261227-checked/<d>/truth_covariates.csv."
  echo "Each <vine>/<d>/cells is a symlink to $RUN/<d>/cells (120 cells, job 15442330, source 088add9)."
  echo "The script is tables.sh."
} > "$OUT/COMMIT"
find "$OUT" -maxdepth 3 -name "*.csv" | sort
