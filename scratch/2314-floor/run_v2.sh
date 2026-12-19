#!/bin/bash
# momwire#2314 v2 (2026-12-19): the 32-cell sweep and the 12 thick-wire cells
# re-run on the re-cut branch (today's main + the radius term), into out-v2/.
# 12 jobs at one thread each, under Rocketlake's timing lock (shared).
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p out-v2
{
  for f in 7 21; do for a in 0.004 0.01 0.02; do for D in 0.0125 0.05; do
    n="t_${a}_${D}_${f}"
    [ -s "out-v2/$n.json" ] || echo "thick $a $D $f $n"
  done; done; done
  for f in 7 21; do for a in 0.00025 0.001 0.004 0.01; do for D in 0.0125 0.025 0.05 0.1; do
    n="c_${a}_${D}_${f}"
    [ -s "out-v2/$n.json" ] || echo "sweep $a $D $f $n"
  done; done; done
} | xargs -P 12 -L 1 sh -c 'flock -s ~/timing.lock python rerun_v2.py $0 --a $1 --delta $2 --f $3 --out out-v2/$4.json > out-v2/$4.log 2>&1'
echo V2-DONE
