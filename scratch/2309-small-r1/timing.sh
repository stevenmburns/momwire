#!/bin/bash
# momwire#2309 cost: paired, interleaved cold renders, before (main's build,
# ~/t2309/before-src) vs after (the working tree), same box, fresh process
# each, MOMWIRE_THREADS=4. usage: timing.sh REPS deck basis [deck basis ...]
set -u
REPS=$1; shift
PY=$HOME/sh-22/.venv/bin/python
T=$HOME/sh-22/scratch/2309-small-r1/time_one.py
export MOMWIRE_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
while [ $# -ge 2 ]; do
  D=$1; B=$2; shift 2
  for r in $(seq 1 "$REPS"); do
    ORDER="before after"; [ $((r % 2)) -eq 0 ] && ORDER="after before"
    for side in $ORDER; do
      if [ $side = before ]; then PP=$HOME/t2309/before-src; else PP=; fi
      L=$(cut -d' ' -f1 /proc/loadavg)
      OUT=$(PYTHONPATH=$PP systemd-run --user --scope -q -p MemoryMax=3G "$PY" "$T" "$D" "$B" 2>/dev/null | tail -1)
      echo "$(basename "$D") $B rep=$r $side load=$L $OUT"
    done
  done
done
