#!/bin/bash
# S3 on corrected PITs: one array task per d, learner and L, reps 3-12 each.
# SHA is the pushed head whose `git archive` is $R/corrected-src-$SHA; OUT a
# new folder. Every input is read only. DRY_RUN=1 prints the plan and fits
# nothing (plan.sh runs it on the login node).
#SBATCH --job-name=s3-corrected
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SRC=$R/corrected-src-$SHA
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
DS=(3 3 3 3 3 3 5 5 5 5 5 5)
BACKENDS=(timesfm timesfm tsicl tsicl timestral timestral)
LENGTHS=(365 730)
task=$SLURM_ARRAY_TASK_ID
d=${DS[$task]}
backend=${BACKENDS[$((task % 6))]}
length=${LENGTHS[$((task % 2))]}
if [ "$d" = 3 ]; then
  STORED=$R/s3-d3-onedir-1b69cf6; POINTS=$R/s3-d3-onedir-overlay-20261227
  CONFIG=$R/s3-d3-20261223-probit.toml
else
  STORED=$R/s3-d5-20261224-probit; POINTS=$R/s3-d5-20261224-probit
  CONFIG=$R/s3-d5-20261224-probit.toml
fi
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)" || exit 5
[ "${DRY_RUN:-0}" = 1 ] || echo "task $task (d = $d, $backend, L = $length) on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) source $SHA"
# TabPFN-3 is created on the CPU first, with this interpreter.
[ "${DRY_RUN:-0}" = 1 ] || CUDA_VISIBLE_DEVICES= $PY -c "
from npcc.core import create_backend
from npcc.experiments.study.config import native_table_config
create_backend('tabpfn-quantiles', transform='probit', quantile_table_config=native_table_config(None), eps=1e-6, batch_size=None, device='cpu')
" || exit 6
start=$(date +%s)
dry=()
[ "${DRY_RUN:-0}" = 1 ] && dry=(--dry-run)
$PY -m npcc.experiments.study.corrected run --stored "$STORED" \
  --points "$POINTS" --config "$CONFIG" \
  --s1-config "$SRC/configs/study_s1.toml" --base-seed 317 --d "$d" \
  --reps 3-12 --backend "$backend" --context-length "$length" \
  --device cuda "${dry[@]}" --out "$OUT/d$d"
echo "task wall seconds $(( $(date +%s) - start ))"
