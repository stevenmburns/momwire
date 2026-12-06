#!/bin/bash
# zrun.sh TAG SRCROOT -> ~/taper2256-work/gate/z-TAG.txt
. ~/prof-2187/.venv/bin/activate
O=~/taper2256-work/gate/z-$1.txt; : > $O
for v in sse2 avx2; do for t in 1 4 8; do for c in 4 64; do
  echo "== $v t$t chunk$c" >> $O
  PYTHONPATH=$2/src MOMWIRE_FORCE_VARIANT=$v OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=1 taskset -c 0-5 \
    python ~/taper2256-work/zgate.py $c ~/taper2256-work/decks/*.nec >> $O 2>&1
done; done; done
echo done >> $O
