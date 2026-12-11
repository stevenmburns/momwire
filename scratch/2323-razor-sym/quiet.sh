#!/bin/bash
# Quiet-box timing (momwire#2323): each config under the exclusive timing
# lock, started only at a 1-min load below 0.5 read INSIDE the lock.
# Usage: quiet.sh OUT.jsonl "deck:basis:cfg ..." [REPS]
cd "$(dirname "$0")"
out=$1; specs=$2; reps=${3:-5}
for spec in $specs; do
  IFS=: read -r d b c <<< "$spec"
  while true; do
    flock -x ~/timing.lock bash -c '
      load=$(cut -d" " -f1 /proc/loadavg)
      awk "BEGIN{exit !($load < 0.5)}" || exit 3
      echo "$(date -Is) start $(cat /proc/loadavg) '"$spec"'" >> '"$out"'.log
      MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 ../../.venv/bin/python timeit.py '"$d"'.nec '"$b"' '"$c"' '"$reps"' >> '"$out"' 2>> '"$out"'.err
      rc=$?
      echo "$(date -Is) end rc=$rc $(cat /proc/loadavg)" >> '"$out"'.log
      exit 0'
    [ $? -eq 3 ] || break
    sleep 30
  done
done
echo DONE >> "$out".log
