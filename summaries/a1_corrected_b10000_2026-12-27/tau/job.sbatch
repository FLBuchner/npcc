#!/bin/bash
# WS-TRUTHCOV: tau figure panel (c) from the corrected A1 run, L = 730 and
# L = 365, after its collect (job 15443747, summary-5f62a6c; the dependency was moved there from 15443690 with scontrol). CPU only.
#SBATCH --job-name=tau-a1-corrected
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/srv/beegfs/scratch/users/v/vattert/npcc-runs/tau-a1-corrected-20261227/job-%j.out
set -euo pipefail
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
SHA=ef6281253b2026738346ca70fde5acda08ed76d3
SRC=$R/truthcov-src-$SHA
OUT=$R/tau-a1-corrected-20261227
SUMMARY=$R/a1-corrected-20261227/summary-5f62a6c
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(hostname) npcc $SHA"
for L in 730 365; do
  bash "$SRC/scripts/paper/tau_figure/a1.sh" "$SRC" "$OUT/L$L" "$L" "$SUMMARY" --dry-run
  /usr/bin/time -v bash "$SRC/scripts/paper/tau_figure/a1.sh" "$SRC" "$OUT/L$L" "$L" "$SUMMARY" 2>&1 | grep -v "^\s*\(Page\|Socket\|Signals\|Swaps\|File system\|Average\|Exit\|Minor\|Major\|Voluntary\|Involuntary\)"
done
