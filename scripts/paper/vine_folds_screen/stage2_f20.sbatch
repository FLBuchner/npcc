#!/bin/bash
#SBATCH --account=ruch
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nice=0
# Stage 2, 20 folds: vine-folds20 added to the d = 10 cells of one shard.
# Args: backend-short shard
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
b=$1 i=$2
S=/srv/beegfs/scratch/users/v/vattert
SRC=$S/npcc-vd-src-d394204
PY=$S/npcc-s1-gpu-venv-142b632/bin/python
export PYTHONPATH=$SRC/src NPCC_COMMIT=2fd17d9
OUT=$S/npcc-runs/vd-stage2/$b-s$i
CFG=configs/study_vd_stage2_$b.toml
cd $SRC
echo "start $(date -Is) $(hostname) $b shard $i"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY $S/vine-d20-check/add_d10.py --config $CFG --out $OUT --add-arm vine:folds20 --device cuda
echo "end $(date -Is)"
