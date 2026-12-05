#!/bin/bash
# momwire#2256: py_gate.py on base (_base/src) and head, sse2 and avx2, one
# thread, the audit decks + invented ground decks + the golden fixture decks.
#   py_gates.sh RESULTS
R=$1; mkdir -p $R
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/audit3x-src/.venv/bin/python
DECKS=$(cat /tmp/audit3x/g2256/audit.txt /tmp/audit3x/g2256/fixtures.txt)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_SOMM_CACHE=0
for k in $(env | grep -o "^MOMWIRE_X_[A-Z_]*"); do unset $k; done
for v in sse2 avx2; do
  MOMWIRE_FORCE_VARIANT=$v PYTHONPATH=$HOME/audit3x-src/_base/src $PY $HERE/py_gate.py $R/base-$v.jsonl $DECKS; echo "base-$v rc=$?"
  MOMWIRE_FORCE_VARIANT=$v $PY $HERE/py_gate.py $R/head-$v.jsonl $DECKS; echo "head-$v rc=$?"
  $PY $HERE/cmp_gate.py $R/base-$v.jsonl $R/head-$v.jsonl > $R/cmp-$v.txt; echo "cmp-$v rc=$?"
done
