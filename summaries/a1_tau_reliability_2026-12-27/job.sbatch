#!/bin/bash
# The dependence the corrected application predicts for each day against the
# observed one, with four checks of the comparison. CPU only; reads the stored
# draws and PITs and the observations of 2021, fits nothing.
#SBATCH --job-name=a1-tau-checks
#SBATCH --account=ruch
#SBATCH --partition=debug-cpu,shared-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:14:00
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
SRC=/srv/beegfs/scratch/users/v/vattert/npcc-runs/paper-figures-src-379f9d0728230e73019c8e2102f1187d80c7361f
PYTHONPATH=$SRC/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113/bin/python \
  $SRC/scripts/paper/tau_reliability.py --cells $R/a1-corrected-20261227/cells \
  --out /srv/beegfs/scratch/users/v/vattert/npcc-runs/a1-tau-reliability-checks-20261227/tables --workers 8 \
  --config $SRC/configs/application_a1.toml \
  --data-dir /srv/beegfs/scratch/users/v/vattert/npcc-data/meteoswiss_zanetta2023
