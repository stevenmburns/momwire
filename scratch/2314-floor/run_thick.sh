#!/bin/bash
# momwire#2314 T: thick-wire rungs (PLAN.md Amendment 1), 12 jobs at one thread.
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p out
for f in 7 21; do for a in 0.004 0.01 0.02; do for D in 0.0125 0.05; do
  n="t_${a}_${D}_${f}"
  [ -s "out/$n.json" ] || echo "$a $D $f $n"
done; done; done | xargs -P 12 -L 1 sh -c 'python thick.py --a $0 --delta $1 --f $2 --out out/$3.json > out/$3.log 2>&1'
echo THICK-DONE
