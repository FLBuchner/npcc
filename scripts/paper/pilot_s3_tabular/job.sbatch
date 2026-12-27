#!/bin/bash
# The S3 tabular pilot (pilot.py), one array task per learner and L, ten
# series each; TimesFM's two tasks first (%2). SHA is the pushed head whose
# `git archive` is $R/pilot-s3-tabular-src-$SHA. Every input is read only.
#SBATCH --job-name=s3-tabular-pilot
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/pilot-s3-tabular-20261227/logs/%A_%a.out
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SRC=$R/pilot-s3-tabular-src-$SHA
OUT=$R/pilot-s3-tabular-20261227
PY=$S/npcc-prepared-gpu-venv-a763113/bin/python
BACKENDS=(timesfm timesfm tsicl tsicl timestral timestral)
LENGTHS=(365 730 365 730 365 730)
backend=${BACKENDS[$SLURM_ARRAY_TASK_ID]}
length=${LENGTHS[$SLURM_ARRAY_TASK_ID]}
cd "$SRC"
export PYTHONPATH=$SRC/src HF_HUB_OFFLINE=1 NPCC_COMMIT=$SHA
$PY -c "import npcc,sys,os; sys.exit(0 if os.path.realpath(npcc.__file__).startswith(os.path.realpath('src')) else 5)" || exit 5
echo "task $SLURM_ARRAY_TASK_ID ($backend, L = $length) on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) source $SHA"
# TabPFN-3 is created on the CPU first, with this interpreter.
CUDA_VISIBLE_DEVICES= $PY -c "
import torch
from npcc.core import create_backend
from npcc.experiments.study.config import native_table_config
create_backend('tabpfn-quantiles', transform='probit', quantile_table_config=native_table_config(None), eps=1e-6, batch_size=None, device='cpu')
print('tabpfn-quantiles created on the CPU')
" || exit 6
start=$(date +%s)
$PY scripts/paper/pilot_s3_tabular/pilot.py run --backend "$backend" \
  --context-length "$length" --stored $R/s3-d3-onedir-1b69cf6 \
  --overlay $R/s3-d3-onedir-overlay-20261227 \
  --constant $R/constant-s3-d3-20261227/s3 \
  --config $R/s3-d3-20261223-probit.toml \
  --s1-config "$SRC/configs/study_s1.toml" --base-seed 317 --d 3 \
  --reps 3-12 --out "$OUT" --commit "$SHA"
echo "task wall seconds $(( $(date +%s) - start ))"
