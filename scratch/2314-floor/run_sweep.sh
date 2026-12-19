#!/bin/bash
# momwire#2314: every (a, Delta, f) cell of PLAN.md, 12 jobs at one thread each.
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p out
for f in 7 21; do for a in 0.00025 0.001 0.004 0.01; do for D in 0.0125 0.025 0.05 0.1; do
  n="c_${a}_${D}_${f}"
  [ -s "out/$n.json" ] || echo "$a $D $f $n"
done; done; done | xargs -P 12 -L 1 sh -c 'python sweep.py --a $0 --delta $1 --f $2 --out out/$3.json > out/$3.log 2>&1'
echo SWEEP-DONE
