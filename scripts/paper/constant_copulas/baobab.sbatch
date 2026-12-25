#!/bin/bash
# The constant copulas of S1 and S2, added to the cells the summaries read:
# one CPU job, nothing fitted but the constant copulas.
#
#   sbatch scripts/paper/constant_copulas/baobab.sbatch SRC OUT COMMIT [D]
#
# D: S1's dimensions, quoted, "5 10" by default; S2 (d = 5) comes along
# when D holds 5. The d = 20 cells follow as their own job, D = "20".
# SRC: a `git archive` of npcc at COMMIT, unpacked, with the full commit in
# $SRC/COMMIT; OUT: a new folder. Each study's transforms come from the
# pseudo-observations npcc-summary --pseudo-obs wrote, and its cells are
# chosen by the summary's own --in, --supersede and --adopt. The run
# folders are only read. A cell the pseudo-observations lack (vm2's, whose
# transforms stayed on vm2) is left out and listed in OUT/<study>/constant.json;
# a vm2 folder not yet copied to Baobab is not read at all.
#SBATCH --job-name=constant-s1-s2
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1
SRC=${1:?the unpacked source}
OUT=${2:?a new output folder}
COMMIT=${3:?the commit SRC was archived from}
D=${4:-5 10}
R=/srv/beegfs/scratch/users/v/vattert/npcc-runs
P=$R/pseudo-obs-20261225
VENV=/srv/beegfs/scratch/users/v/vattert/npcc-prepared-gpu-venv-a763113
if [ -e "$OUT" ]; then
  echo "OUT must be a new folder; got $OUT, which exists" >&2
  exit 1
fi
if [ "$(cat "$SRC/COMMIT")" != "$COMMIT" ]; then
  echo "COMMIT must match $SRC/COMMIT; got $COMMIT" >&2
  exit 1
fi
export NPCC_COMMIT=$COMMIT PYTHONPATH=$SRC/src CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$VENV/bin/python
W=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT"
echo "$COMMIT" > "$OUT/COMMIT"
CONST=(-m npcc.experiments.study.constant --format parquet --workers "$W")

# A vm2 folder is read once its copy is on Baobab, a supersede pair once
# both of its folders are, as in the pseudo-observations job: until then
# the job reads Baobab's folders alone rather than refusing a missing one.
S1=(--in "$R/s1" --in "$R/s1-folds10-rerun")
S1+=(--supersede "$R/s1=$R/s1-folds10-rerun")
for dir in s1-vm2 s1-vm2moved-nori-d10 s1-vm2-folds10-rerun; do
  if [ -d "$R/$dir/cells" ]; then
    S1+=(--in "$R/$dir")
  fi
done
for new in s1-vm2moved-nori-d10 s1-vm2-folds10-rerun; do
  if [ -d "$R/s1-vm2/cells" ] && [ -d "$R/$new/cells" ]; then
    S1+=(--supersede "$R/s1-vm2=$R/$new")
  fi
done
echo "S1 inputs: ${S1[*]}" >&2
$PY "${CONST[@]}" --pseudo-obs "$P/s1" --d $D --out "$OUT/s1" \
  "${S1[@]}" --adopt vine-folds10 --adopt 20=vine-folds20

case " $D " in
  *" 5 "*)
    $PY "${CONST[@]}" --pseudo-obs "$P/s2" --out "$OUT/s2" \
      --in $R/s2-8192 --in $R/s2-8192-folds10-rerun \
      --supersede $R/s2-8192=$R/s2-8192-folds10-rerun --adopt vine-folds10
    ;;
esac
