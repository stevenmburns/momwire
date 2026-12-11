#!/bin/bash
# Waits for a quiet box (1-min load < 0.5), then times default vs the
# routes at 8 threads (momwire#2320). Output: v2/timing.jsonl
cd "$(dirname "$0")"
until awk "{exit !(\$1 < 0.5)}" /proc/loadavg; do sleep 20; done
echo "start $(cat /proc/loadavg)" > v2/timing.log
: > v2/timing.jsonl
for d in r16 r32 r64 r32h r64h r3 r6h; do
  for c in default rot partial; do
    MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 ../../.venv/bin/python timeit.py $d.nec $c 5 >> v2/timing.jsonl
  done
done
echo "end $(cat /proc/loadavg)" >> v2/timing.log
