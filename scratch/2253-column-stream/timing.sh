#!/bin/bash
# momwire#2253 paired fill timing: base and head alternated (swap.sh), REPS
# pairs, the buried fill's wall time (repro.py / #2237 run.py fill_s), avx2,
# OMP_NUM_THREADS=8, the box otherwise idle.   timing.sh OUT.jsonl [REPS]
set -uo pipefail
cd ~/danprof
OUT=$(realpath -m "$1"); REPS=${2:-4}
PY=~/danprof/.venv/bin/python
S=scratch/2253-column-stream
export OMP_NUM_THREADS=8
uptime >> "${OUT%.jsonl}_ctx.txt"
for r in $(seq "$REPS"); do
  for b in base head; do
    $S/swap.sh $b
    $PY $S/repro.py run --tag "$b/radial36/$r" >> "$OUT"
    (cd scratch/2237-triple-memo && $PY run.py radial 16 --tag "$b/radial16/$r") >> "$OUT"
  done
done
$S/swap.sh head
uptime >> "${OUT%.jsonl}_ctx.txt"
echo TIMING_DONE
