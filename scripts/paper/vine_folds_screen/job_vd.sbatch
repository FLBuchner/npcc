#!/bin/bash
#SBATCH --account=ruch
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --nice=0
# diag.py on the stage-2 code (d394204), one argument string per call.
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
S=/srv/beegfs/scratch/users/v/vattert
export PYTHONPATH=$S/npcc-vd-src-d394204/src
cd $S/vine-d20-check
echo "start $(date -Is) $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for args in "$@"; do
  echo "=== $args $(date -Is)"
  $S/npcc-s1-gpu-venv-142b632/bin/python diag.py $args
done
echo "end $(date -Is)"
