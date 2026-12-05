#!/bin/bash
# momwire#2256: exe_run.py on the base and head bs2 executables, sse2 and
# avx2, OMP_NUM_THREADS=3, then cmp_gate.py per variant.
#   exe_gates.sh RESULTS [EXTRA_ENV...]
R=$1; shift; mkdir -p $R
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/audit3x-src/.venv/bin/python
DECKS=$(cat /tmp/audit3x/g2256/audit.txt /tmp/audit3x/g2256/fixtures.txt)
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
for v in sse2 avx2; do
  for t in base head; do
    env "$@" $PY $HERE/exe_run.py $R/$t-$v.jsonl $HOME/audit3x-build-$t-$v/momwire-nec5-bs2-standalone $DECKS; echo "$t-$v rc=$?"
  done
  $PY $HERE/cmp_gate.py $R/base-$v.jsonl $R/head-$v.jsonl > $R/cmp-$v.txt; echo "cmp-$v rc=$?"
done
