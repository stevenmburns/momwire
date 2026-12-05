#!/bin/sh
# momwire#2238 step 2: split vs dense, one solve per fresh process,
# interleaved and paired, three rounds, on a quiet box.
cd "$(dirname "$0")/../.."
for round in 1 2 3; do
  for kind in a b c4; do
    for n in 16 32; do
      for mode in dense split; do
        .venv/bin/python scratch/2238-substructure/probe_perf.py "$kind" "$n" "$mode"
      done
    done
  done
done
