#!/bin/bash
# timing2.sh (after timing.sh): cold atlas build at T=1/8, bs2 shipped vs atlas. load1 < 1 before each.
cd ~/mw-hca2/scratch/hca2
L=runs/timing2.log
waitq() { until [ $(awk "{print (\$1<1)}" /proc/loadavg) = 1 ]; do sleep 20; done; }
ld() { cut -d" " -f1 /proc/loadavg; }
until grep -q TIMINGDONE runs/timing.log; do sleep 60; done
echo "START $(date)" >> $L
for T in 1 8; do for r in 1 2 3; do for f in above below; do
  waitq; l0=$(ld)
  echo "cold $f T=$T load0=$l0 $(OMP_NUM_THREADS=$T ~/mw-unify-probe0/.venv/bin/python tools/cold_build.py tables/table-rf-$f-1e-09.bin $f 2>&1 | tail -1)" >> $L
done; done; done
# bs2 dropped: its atlas reads reach R1 ~ 5 um (misses to the exact evaluator, > 15 min on rf32)
echo "TIMING2DONE $(date)" >> $L
