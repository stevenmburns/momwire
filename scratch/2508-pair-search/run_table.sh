#!/bin/bash
# The issue's table (momwire#2508): razor2p and bs2 renders of the mixed deck
# (patho.py) flag off and on, and bs2's pair search alone (C++ and numpy),
# each its own process under the 3 GB cap; peak RSS is the process's.
# usage: run_table.sh <out.log> [PYTHONPATH of the tree to time]
out=$1; pp=$2
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-$here/../../.venv/bin/python}
: > "$out"
cd /tmp || exit 1
for N in 1200 2400 4800 9600; do
  for what in render-razor2p-off render-razor2p search-cxx search-np render-bs2-off render-bs2; do
    PYTHONPATH=$pp systemd-run --user --scope -q -p MemoryMax=3G env OMP_NUM_THREADS=2 \
      "$py" "$here/patho.py" $N $what >> "$out" 2>&1
    rc=$?
    [[ $rc -ne 0 ]] && echo "N=$N $what rc=$rc" >> "$out"
  done
done
echo done >> "$out"
