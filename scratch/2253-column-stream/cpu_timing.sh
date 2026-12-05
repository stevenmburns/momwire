#!/bin/bash
# momwire#2253: cpu_bench.py, base and head alternated, REPS pairs, one
# thread.   cpu_timing.sh OUT.jsonl [REPS]
set -uo pipefail
cd ~/danprof
OUT=$(realpath -m "$1"); REPS=${2:-5}
PY=~/danprof/.venv/bin/python
S=scratch/2253-column-stream
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for r in $(seq "$REPS"); do
  for b in base head; do
    $S/swap.sh $b
    for a in "twin 20000" "fill"; do
      $PY $S/cpu_bench.py $a | sed "s/^{/{\"build\": \"$b\", \"rep\": $r, \"load\": \"$(cut -d' ' -f1 /proc/loadavg)\", /" >> "$OUT"
    done
  done
done
$S/swap.sh head
echo CPU_TIMING_DONE
