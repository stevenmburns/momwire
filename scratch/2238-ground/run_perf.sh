#!/bin/sh
# momwire#2238 step 3: route vs dense, one solve per fresh process,
# interleaved and paired, three rounds, 8 threads.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for round in 1 2 3; do
  for ground in over buried; do
    for n in 16 32; do
      for vm in head:dense head:mirror head:split feed:dense feed:split far:dense far:split; do
        .venv/bin/python -W ignore scratch/2238-ground/probe_perf.py "$ground" "${vm%%:*}" "$n" "${vm##*:}" 2>/dev/null
      done
    done
  done
done
