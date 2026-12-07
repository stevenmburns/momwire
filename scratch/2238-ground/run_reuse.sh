#!/bin/sh
# momwire#2238 step 3: pair_reuse beside the route over Sommerfeld (above
# ground), one solve per fresh process, three rounds, 8 threads.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for round in 1 2 3; do
  for mode in dense mirror split; do
    .venv/bin/python -W ignore scratch/2238-ground/probe_perf.py over head 32 "$mode" reuse 2>/dev/null
  done
done
