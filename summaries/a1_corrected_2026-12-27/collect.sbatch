#!/bin/bash
# A1 on corrected PITs, the opening summary: `collect` of the 262 cells into a
# new folder whose cells are a symlink to the run's own (read only), from the
# pinned merge of #168 into #170. Prints no value.
#SBATCH --job-name=a1-corrected-collect
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-corrected-20261227/logs/collect-%j.out
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SHA=5f62a6cd6652b9cbfd7cee83ce7c7bbab06cf87c
SRC=$R/corrected-src-$SHA
RUN=$R/a1-corrected-20261227
OUT=$RUN/summary-${SHA:0:7}
PY=$S/npcc-corrected-a1-venv-a763113-timesfm/bin/python
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
ln -s "$RUN/cells" "$OUT/cells"
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA CUDA_VISIBLE_DEVICES=
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)"
start=$(date +%s)
$PY -m npcc.experiments.application.corrected collect \
  --config $R/a1-prepared/application_a1.toml --backend timesfm --out "$OUT"
echo "collect wall seconds $(( $(date +%s) - start ))"
{
  echo "$SHA"
  echo "A1 on corrected PITs, the opening summary: python -m npcc.experiments.application.corrected collect"
  echo "from the git archive $SRC (#170's truth-covariates, which carries #168's corrected-pits; the structure count fixed; a1_members, pit_spread and the constant references added),"
  echo "--config \$R/a1-prepared/application_a1.toml --backend timesfm. cells is a symlink to $RUN/cells"
  echo "(262 cells: job 15442846, the test cell, and array 15442900, source dd6f0b0; see $RUN/COMMIT)."
  echo "The job script is collect.sbatch."
} > "$OUT/COMMIT"
cp "$RUN/collect-5f62a6c.sbatch" "$OUT/collect.sbatch"
ls "$OUT"
