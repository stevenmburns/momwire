#!/bin/bash
# Quiet-box timing under pair_reuse (momwire#2322). Per deck: take the
# exclusive timing lock, require a 1-min load < 0.5 inside it (else release,
# wait, retry), then time each config at 8 threads, median of 5.
# Usage: quiet.sh OUT DECK...   Output: OUT.jsonl, OUT.log
cd "$(dirname "$0")"
out=$1; shift
: > $out.jsonl
: > $out.log
cfgs=${CFGS:-"default reuse reuse+rot_force reuse+partial_force reuse+rot reuse+partial"}
for d in "$@"; do
  while true; do
    flock -x ~/timing.lock bash -c '
      read l1 _ < /proc/loadavg
      awk "BEGIN{exit !($l1 < 0.5)}" || exit 99
      echo "$0 start $(cat /proc/loadavg)" >> '"$out"'.log
      for c in '"$cfgs"'; do
        MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 ../../.venv/bin/python timeit.py $0 $c 5 >> '"$out"'.jsonl 2>> '"$out"'.err || echo "FAIL $0 $c" >> '"$out"'.log
      done
      echo "$0 end $(cat /proc/loadavg)" >> '"$out"'.log
    ' "$d"
    rc=$?
    [ $rc -ne 99 ] && break
    sleep 30
  done
done
echo done >> $out.log
