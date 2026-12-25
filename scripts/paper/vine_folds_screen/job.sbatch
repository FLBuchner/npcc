#!/bin/bash
#SBATCH --account=ruch
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia_a100-pcie-40gb|nvidia_geforce_rtx_3090|nvidia_geforce_rtx_4090|nvidia_rtx_a5000|nvidia_rtx_a5500|nvidia_rtx_a6000|nvidia_rtx_5000|nvidia_h100_nvl
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --nice=100
set -euo pipefail
# Every model is read from the local cache: a job never asks the hub.
export HF_HUB_OFFLINE=1
S=/srv/beegfs/scratch/users/v/vattert
cd $S/vine-d20-check
echo "start $(date -Is) $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for args in "$@"; do
  echo "=== $args $(date -Is)"
  $S/npcc-s1-gpu-venv-142b632/bin/python diag.py $args
done
echo "end $(date -Is)"
