#!/bin/bash
#SBATCH --account=ruch
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nice=0
# Stage 2 at d = 20: the vine-DGP cell of rep 10 without the vine, then vine,
# vine-folds10 and vine-folds20 added on the stored margins.
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
S=/srv/beegfs/scratch/users/v/vattert
SRC=$S/npcc-vd-src-d394204
PY=$S/npcc-s1-gpu-venv-142b632/bin/python
export PYTHONPATH=$SRC/src NPCC_COMMIT=2fd17d9
OUT=$S/npcc-runs/vd-stage2/d20
CFG=configs/study_vd_stage2_d20.toml
cd $SRC
echo "start $(date -Is) $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -m npcc.experiments.study.cli --config $CFG --out $OUT --reps 10 --resume --skip-arms vine --device cuda
echo "cells $(date -Is)"
$PY -m npcc.experiments.study.cli --config $CFG --out $OUT --add-arm vine:folds10 --add-arm vine:folds20 --device cuda
echo "end $(date -Is)"
