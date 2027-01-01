#!/bin/bash
# Parallel, auto-resuming download of all CA-DIFF (IJDAR 2026) checkpoints, writer classifiers, HTR models and style caches to the laptop, with a live progress line.
#   - PAR rsync streams at once (largest files first), one SSH password prompt
#   - progress line every 10 s: GB done / total, %, speed, remaining time
#   - every file keeps its partial data; a re-run continues from the broken point (finished files skipped)
#   - if the connection drops, waits 30 s and retries by itself (up to 50 times)
#   - md5 of everything verified at the end
#   - everything printed is also written with timestamps to DEST/download_log.txt (appended on every run)
# usage:  bash download_parallel.sh [DEST] [PARALLEL]      e.g.  bash download_parallel.sh ~/ca_diff_backup 6
#         INCLUDE_SYNTH=1 bash download_parallel.sh ~/ca_diff_backup 6   -> also fetches synthetic_outputs_72GB (generated training images)
HOST=aniketag@fulla-login.hiof.no
SRC=/cluster/datastore/aniketag/paper_backup_2026/ca_diff_models
DEST=${1:-$HOME/ca_diff_backup}/ca_diff_models; PAR=${2:-6}
[ -n "$INCLUDE_SYNTH" ] || SKIP="-not -path './synthetic_outputs_72GB/*'"   # INCLUDE_SYNTH=1 bash download_parallel.sh ...  also fetches the 72 GB synthetic training images
mkdir -p "$DEST"; SOCK=/tmp/cadiff_ssh_$$
LOG="$DEST/download_log.txt"; exec > >(while IFS= read -r l; do printf '%s %s\n' "$(date '+%F %T')" "$l"; done | tee -a "$LOG") 2>&1
echo "===== download started: dest=$DEST parallel=$PAR host=$HOST  (log: $LOG) ====="
connect() {  # one shared SSH connection; every rsync reuses it
  ssh -o ControlPath=$SOCK -O check $HOST 2>/dev/null && return 0
  ssh -o ControlMaster=yes -o ControlPersist=10m -o ControlPath=$SOCK -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -fN $HOST
}
SSH="ssh -o ControlPath=$SOCK -o ServerAliveInterval=15"
local_bytes() {  # bytes already on disk for the files in the list (partial files count too)
  awk '{print $2}' "$DEST/.sizes" | while read f; do [ -f "$DEST/$f" ] && stat -c %s "$DEST/$f" 2>/dev/null || stat -f %z "$DEST/$f" 2>/dev/null; done | awk '{s+=$1} END{print s+0}'
}
progress() {  # background monitor: prints one line every 10 s
  TOTAL=$(awk '{s+=$1} END{print s}' "$DEST/.sizes"); B0=$(local_bytes); T0=$(date +%s)
  while sleep 10; do
    B=$(local_bytes); T=$(date +%s); DT=$((T - T0)); [ $DT -gt 0 ] || continue
    awk -v b=$B -v tot=$TOTAL -v b0=$B0 -v dt=$DT 'BEGIN{sp=(b-b0)/dt; rem=(sp>0)?(tot-b)/sp:-1;
      printf("[progress] %.2f / %.2f GB  %.1f%%  %.1f MB/s  remaining %s\n", b/1e9, tot/1e9, 100*b/tot, sp/1e6, (rem<0)?"?":sprintf("%dh %02dm", rem/3600, (rem%3600)/60))}'
  done
}
for attempt in $(seq 1 50); do
  connect || { echo "ssh failed, retry in 30 s"; sleep 30; continue; }
  [ -s "$DEST/.sizes" ] || $SSH $HOST "cd $SRC && find -L . -type f $SKIP -printf '%s %p\n' | sort -rn" > "$DEST/.sizes"
  awk '{print $2}' "$DEST/.sizes" > "$DEST/.filelist"
  echo "attempt $attempt: $(wc -l < "$DEST/.filelist") files, $(awk '{s+=$1} END{printf "%.2f", s/1e9}' "$DEST/.sizes") GB total, $PAR parallel streams -> $DEST"
  progress & PROG=$!
  : > "$DEST/.failed"
  # --partial --inplace: partial data kept, rsync resumes only the missing part; completed files skipped (same size + mtime).
  xargs -P "$PAR" -I{} -a "$DEST/.filelist" sh -c 'mkdir -p "$(dirname "'"$DEST"'/{}")"; if rsync -aL --partial --inplace -e "'"$SSH"'" '"$HOST:$SRC"'/{} "'"$DEST"'/{}"; then echo "done {}"; else echo "{}" >> "'"$DEST"'/.failed"; echo "RETRY LATER {}"; fi'
  kill $PROG 2>/dev/null; wait $PROG 2>/dev/null
  if [ ! -s "$DEST/.failed" ]; then echo "all files transferred ($(awk -v b=$(local_bytes) 'BEGIN{printf "%.2f", b/1e9}') GB)"; break; fi
  echo "$(wc -l < "$DEST/.failed") files not finished (connection dropped?) - auto-retry in 30 s"; sleep 30
done
ssh -o ControlPath=$SOCK -O exit $HOST 2>/dev/null
echo "verifying md5 ..."
cd "$DEST" || exit 1
if command -v md5sum >/dev/null 2>&1; then MD5=md5sum; else MD5=gmd5sum; fi
BAD=$($MD5 -c MD5SUMS.txt | grep -v ': OK' | wc -l)
if [ "$BAD" -eq 0 ]; then echo "ALL FILES OK"; else $MD5 -c MD5SUMS.txt | grep -v ': OK'; echo "SOME FILES BAD - run the script again"; fi
echo "===== finished ====="
