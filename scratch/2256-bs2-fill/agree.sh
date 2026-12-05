#!/bin/bash
# momwire#2256: exe vs Python route (scratch/2237-triple-memo/exe_gate.py run,
# py, cmp --skip-line2), base and head, sse2 and avx2, OMP_NUM_THREADS=3.
#   agree.sh RESULTS
R=$1; mkdir -p $R
G=$HOME/audit3x-src/scratch/2237-triple-memo/exe_gate.py
PY=$HOME/audit3x-src/.venv/bin/python
DECKS=$(cat /tmp/audit3x/g2256/audit.txt /tmp/audit3x/g2256/fixtures.txt)
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
for v in sse2 avx2; do for t in base head; do
  D=$R/$t-$v
  pp=""; [ $t = base ] && pp=$HOME/audit3x-src/_base/src
  $PY $G run $D exe $HOME/audit3x-build-$t-$v/momwire-nec5-bs2-standalone off $DECKS > $D.run.log 2>&1
  MOMWIRE_FORCE_VARIANT=$v PYTHONPATH=$pp $PY $G py $D off $DECKS > $D.py.log 2>&1
  $PY $G cmp $D exe/off python/off --skip-line2 > $D.cmp.txt 2>&1; echo "$t-$v cmp rc=$? $(tail -n1 $D.cmp.txt)"
done; done
