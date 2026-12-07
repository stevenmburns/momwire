#!/bin/sh
# momwire#2238: dense / harmonic / the switch, one solve per fresh process,
# interleaved, three rounds, 8 threads.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for round in 1 2 3; do
  for ground in over buried; do
    for dm in screen:dense screen:rot screen:partial head:dense head:partial mixed:dense mixed:partial feed:dense feed:partial; do
      .venv/bin/python -W ignore scratch/2238-switch/probe_switch_perf.py "$ground" "${dm%%:*}" 32 "${dm##*:}" 2>/dev/null
    done
  done
done
