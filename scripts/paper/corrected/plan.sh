#!/bin/bash
# The plan of the S3 and A1 runs on corrected PITs, on the login node: each
# job script's resources, then its command in DRY_RUN mode, which lists the
# cells it would fit and checks their inputs by file name. Fits nothing,
# writes nothing. Usage: SHA=<sha> S3_OUT=<new> A1_OUT=<new> bash plan.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
for f in s3.sbatch a1.sbatch; do
  echo "== $f"
  grep '^#SBATCH' "$here/$f"
done
echo "== S3, 12 tasks (d x learner x L), out $S3_OUT"
for task in $(seq 0 11); do
  SLURM_ARRAY_TASK_ID=$task DRY_RUN=1 OUT=$S3_OUT bash "$here/s3.sbatch"
done
echo "== A1, both L, out $A1_OUT"
SLURM_ARRAY_TASK_ID=0 SHARDS=1 LENGTHS="730 365" NOZ=1 DRY_RUN=1 \
  OUT=$A1_OUT bash "$here/a1.sbatch"
