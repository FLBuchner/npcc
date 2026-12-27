#!/bin/bash
# Copy S4's finished one-direction and orders parts from text-analytics-vm2
# to Baobab, check every file by MD5, and only then free vm2's two copies.
#
# Run on vm2:  scripts/paper/s4_onedir_copy.sh [--dry-run] [--keep] [PART...]
# PART is s4-svine, s4-pit, s4-pit5 or s4-k; none names all four.
#
# For each part, in order:
#   1. It must be finished whole: its status file (~/s4onedir/status-PART.txt)
#      reads "state: finished: 0 cells without DONE", neither abandoned nor
#      stopped at the k deadline, and every cell folder of its output holds
#      DONE. Otherwise the part is skipped and nothing of it is touched.
#   2. rsync, never --delete, of the pass's output
#      ~/rx/npcc/results/s4-onedir-5499f38/PART to
#      baobab:$R/s4-onedir-5499f38/PART.
#   3. MD5 of every file on both sides: the two lists must be equal.
#   4. MD5 of every file of vm2's source copy ~/rx/npcc/results/PART against
#      Baobab's $R/PART, the data it is a copy of: every vm2 file must be on
#      Baobab with the same sum.
#   5. Only if 3 and 4 hold, and without --keep: both lists are kept under
#      ~/s4onedir/copied/, then vm2's output copy and source copy are
#      deleted. Nothing on Baobab is ever deleted or overwritten by a
#      differing file (rsync adds; a differing file fails step 3).
# --dry-run prints what each step would do and changes nothing.
#
# Paths can be moved for a test: S4COPY_RESULTS (vm2's results folder),
# S4COPY_STATE (the status folder), S4COPY_HOST (ssh host, "local" for this
# machine) and S4COPY_R (Baobab's runs folder).
set -uo pipefail

RESULTS=${S4COPY_RESULTS:-$HOME/rx/npcc/results}
STATE=${S4COPY_STATE:-$HOME/s4onedir}
HOST=${S4COPY_HOST:-baobab}
R=${S4COPY_R:-/srv/beegfs/scratch/users/v/vattert/npcc-runs}
REV=s4-onedir-5499f38
OUT=$RESULTS/$REV
DRY=0
KEEP=0
PARTS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --keep) KEEP=1 ;;
    s4-svine|s4-pit|s4-pit5|s4-k) PARTS+=("$arg") ;;
    *) echo "unknown argument: $arg (parts: s4-svine s4-pit s4-pit5 s4-k)" >&2
       exit 2 ;;
  esac
done
[ ${#PARTS[@]} -eq 0 ] && PARTS=(s4-svine s4-pit s4-pit5 s4-k)

say() { echo "$(date -Is) $*"; }

# Run a command on Baobab (or here, for a test).
remote() {
  if [ "$HOST" = local ]; then bash -c "$1"; else ssh -o BatchMode=yes "$HOST" "$1"; fi
}

# MD5 of every file under a folder, as "sum  ./path", sorted by path.
sums() {
  printf 'cd %q && find . -type f -print0 | sort -z | xargs -0 -r md5sum' "$1"
}

finished() {
  local part=$1 status=$STATE/status-$1.txt cells=$OUT/$1/cells
  if ! grep -qx "state: finished: 0 cells without DONE" "$status" 2>/dev/null; then
    say "$part: not finished whole ($(grep -m1 '^state:' "$status" 2>/dev/null || echo 'no status file')); skipped"
    return 1
  fi
  if [ ! -d "$cells" ]; then
    say "$part: no output folder $cells; skipped"
    return 1
  fi
  local missing
  missing=$(find "$cells" -mindepth 1 -maxdepth 1 -type d '!' -exec test -e '{}/DONE' ';' -print | wc -l)
  if [ "$missing" -ne 0 ]; then
    say "$part: $missing cell folders without DONE; skipped"
    return 1
  fi
  return 0
}

status=0
for part in "${PARTS[@]}"; do
  finished "$part" || continue
  dest=$R/$REV/$part
  target=$dest
  [ "$HOST" = local ] || target=$HOST:$dest
  if [ $DRY -eq 1 ]; then
    say "$part: would copy $OUT/$part/ to $target/, check both sides by MD5, check $RESULTS/$part against $R/$part, then $([ $KEEP -eq 1 ] && echo 'keep both vm2 copies' || echo "delete $OUT/$part and $RESULTS/$part")"
    continue
  fi
  say "$part: copying $OUT/$part/ to $target/"
  remote "mkdir -p $(printf %q "$dest")" || { say "$part: cannot create $dest"; status=1; continue; }
  if ! rsync -a "$OUT/$part/" "$target/"; then
    say "$part: rsync failed; nothing deleted"; status=1; continue
  fi
  work=$(mktemp -d)
  bash -c "$(sums "$OUT/$part")" > "$work/out.local"
  remote "$(sums "$dest")" > "$work/out.remote"
  if ! cmp -s "$work/out.local" "$work/out.remote"; then
    say "$part: the copy differs from vm2's output ($(diff "$work/out.local" "$work/out.remote" | grep -c '^[<>]') lines); nothing deleted, lists in $work"
    status=1; continue
  fi
  say "$part: copy checked, $(wc -l < "$work/out.local") files equal by MD5"
  if [ ! -d "$RESULTS/$part" ]; then
    say "$part: no source copy $RESULTS/$part on vm2"
  else
    bash -c "$(sums "$RESULTS/$part")" > "$work/src.local"
    remote "$(sums "$R/$part")" > "$work/src.remote"
    unmatched=$(comm -23 <(sort "$work/src.local") <(sort "$work/src.remote") | wc -l)
    if [ "$unmatched" -ne 0 ]; then
      say "$part: $unmatched files of $RESULTS/$part are not on Baobab's $R/$part with the same MD5; nothing deleted, lists in $work"
      status=1; continue
    fi
    say "$part: source copy checked, its $(wc -l < "$work/src.local") files on Baobab with the same MD5"
  fi
  if [ $KEEP -eq 1 ]; then
    say "$part: --keep: both vm2 copies kept; lists in $work"
    continue
  fi
  mkdir -p "$STATE/copied"
  for f in out.local out.remote src.local src.remote; do
    [ -e "$work/$f" ] && cp "$work/$f" "$STATE/copied/$part.$f.md5"
  done
  rm -rf -- "$OUT/$part"
  say "$part: deleted vm2's output copy $OUT/$part"
  if [ -d "$RESULTS/$part" ]; then
    rm -rf -- "$RESULTS/$part"
    say "$part: deleted vm2's source copy $RESULTS/$part"
  fi
  rm -rf -- "$work"
done
exit $status
