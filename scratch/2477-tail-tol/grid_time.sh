#!/bin/bash
# ABBA, 8 pairs, OMP 1 and then all threads. usage: grid_time.sh PY BASE_SRC NEW_SRC REF > out.jsonl
for t in 1 4; do for i in 1 2 3 4; do for a in "$2" "$3" "$3" "$2"; do
  OMP_NUM_THREADS=$t MOMWIRE_THREADS=$t PYTHONPATH=$a "$1" "$(dirname "$0")/grid_time.py" "$4" | sed "s/^{/{\"threads\": $t, /"
done; done; done
