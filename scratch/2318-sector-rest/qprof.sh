#!/bin/bash
# Quiet-box profile (momwire#2318): each spec under the exclusive timing lock,
# started only at a 1-min load below 0.5 read INSIDE the lock.
# Usage: qprof.sh OUT.jsonl "deck:cfg:cheb:preload ..." [REPS]
cd ~/mw-2318b/scratch/2323-razor-sym
out=$1; specs=$2; reps=${3:-3}
for spec in $specs; do
  IFS=: read -r d c ch pl <<< "$spec"
  while true; do
    flock -x ~/timing.lock bash -c '
      load=$(cut -d" " -f1 /proc/loadavg)
      awk "BEGIN{exit !($load < 0.5)}" || exit 3
      echo "$(date -Is) start $(cat /proc/loadavg) '"$spec"'" >> '"$out"'.log
      MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 ~/mw-2318b/.venv/bin/python ~/mw-2318b/scratch/prof2318.py '"$d"'.nec '"$c"' '"$ch"' '"$reps"' '"${pl:-1}"' >> '"$out"' 2>> '"$out"'.err
      rc=$?
      echo "$(date -Is) end rc=$rc $(cat /proc/loadavg)" >> '"$out"'.log
      exit 0'
    [ $? -eq 3 ] || break
    sleep 20
  done
done
echo DONE >> "$out".log
