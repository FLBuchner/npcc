#!/bin/bash
# The S3 tabular pilot at d = 5 (pilot.py), one array task per learner and
# L, ten series each, at most four at once, on either partition. SHA is the
# pushed head whose `git archive` is $R/pilot-s3-tabular-src-$SHA (70029a3
# for the run). Every input is read only.
#SBATCH --job-name=s3-tabular-pilot
#SBATCH --partition=private-ruch-gpu,shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%4
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/pilot-s3-tabular-d5-20261227/logs/%A_%a.out
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
S=/srv/beegfs/scratch/users/v/vattert
SRC=$R/pilot-s3-tabular-src-$SHA
OUT=$R/pilot-s3-tabular-d5-20261227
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
  --context-length "$length" --stored $R/s3-d5-20261224-probit \
  --overlay $R/s3-d5-20261224-probit \
  --constant $R/constant-s3-d5-20261227/s3 \
  --config $R/s3-d5-20261224-probit.toml \
  --s1-config "$SRC/configs/study_s1.toml" --base-seed 317 --d 5 \
  --reps 3-12 --out "$OUT" --commit "$SHA"
echo "task wall seconds $(( $(date +%s) - start ))"
