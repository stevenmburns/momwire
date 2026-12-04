#!/bin/sh
# momwire#2238 gate 6: deck (b) at ~1,500 segments, route vs dense, one
# solve per fresh process, interleaved, three rounds, on a quiet box.
cd "$(dirname "$0")/../.."
for round in 1 2 3; do
  for fam in bspline sinusoidal; do
    for mode in dense route; do
      .venv/bin/python scratch/2238-mirrors/probe_perf.py "$fam" "$mode"
    done
  done
done
