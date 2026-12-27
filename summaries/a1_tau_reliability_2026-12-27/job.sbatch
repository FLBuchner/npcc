#!/bin/bash
# The dependence the corrected application predicts for each day against the
# observed one. CPU only; reads the stored draws and PITs, fits nothing.
#SBATCH --job-name=a1-tau-reliability
#SBATCH --account=ruch
#SBATCH --partition=debug-cpu,shared-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:10:00
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
SRC=$R/paper-figures-src-24bd99b1e84b078d907f81f441d0debf2b80f35d
PYTHONPATH=$SRC/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113/bin/python \
  $SRC/scripts/paper/tau_reliability.py --cells $R/a1-corrected-20261227/cells \
  --out $R/a1-tau-reliability-20261227 --workers 8
