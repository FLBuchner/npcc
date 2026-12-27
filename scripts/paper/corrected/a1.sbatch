#!/bin/bash
# A1 on corrected PITs: shard SLURM_ARRAY_TASK_ID of SHARDS of the finished
# TimesFM cells in RUN, at the context lengths in LENGTHS (e.g. "730 365").
# SHA is the pushed head whose `git archive` is $R/corrected-src-$SHA; OUT a
# new folder. NOZ=1 adds the chain without Z (log score only). DRY_RUN=1
# prints the plan and fits nothing (plan.sh runs it on the login node).
#SBATCH --job-name=a1-corrected
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SRC=$R/corrected-src-$SHA
# a763113 copied, plus timesfm 3.0.2 (--no-deps): A1 reads TimesFM's knot
# levels, so the backend must be importable; everything else is a763113's.
PY=$S/npcc-corrected-a1-venv-a763113-timesfm/bin/python
RUN=${RUN:-$R/a1-timesfm-20261224}
CONFIG=${CONFIG:-$R/a1-prepared/application_a1.toml}
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)" || exit 5
[ "${DRY_RUN:-0}" = 1 ] || echo "shard $SLURM_ARRAY_TASK_ID/$SHARDS L = $LENGTHS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) source $SHA"
# Every backend the shard needs is built once, on the CPU, before the first
# cell: TabPFN-3 (correction and copulas) and TimesFM (its knot levels, as
# the run reads them), so a missing package stops the shard in seconds.
[ "${DRY_RUN:-0}" = 1 ] || CUDA_VISIBLE_DEVICES= $PY -c "
import sys
from npcc.core import create_backend
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import knot_levels
from npcc.experiments.study.config import native_table_config
create_backend('tabpfn-quantiles', transform='probit', quantile_table_config=native_table_config(None), eps=1e-6, batch_size=None, device='cpu')
cfg = load_config(sys.argv[1]).with_backend('timesfm')
for length in sys.argv[2:]:
    print(f'timesfm L = {length}: {len(knot_levels(cfg, int(length)))} knot levels')
print('backends built: tabpfn-quantiles, timesfm')
" "$CONFIG" $LENGTHS || exit 6
extra=()
[ "${NOZ:-0}" = 1 ] && extra+=(--noz)
start=$(date +%s)
dry=()
[ "${DRY_RUN:-0}" = 1 ] && dry=(--dry-run)
# shellcheck disable=SC2086
$PY -m npcc.experiments.application.corrected run --config "$CONFIG" \
  --run "$RUN" --backend timesfm --learner tabpfn-quantiles \
  --s1-config "$SRC/configs/study_s1.toml" --context-lengths $LENGTHS \
  --shard "$SLURM_ARRAY_TASK_ID/$SHARDS" --device cuda "${extra[@]}" "${dry[@]}" \
  --out "$OUT"
[ "${DRY_RUN:-0}" = 1 ] || echo "shard wall seconds $(( $(date +%s) - start ))"
