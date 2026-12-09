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
XB=$PWD/exe-ship-bs2/momwire-nec5-bs2-standalone; XH=$PWD/exe-bs2/momwire-nec5-bs2-standalone; TB=$PWD/tables
for T in 1 8; do for r in 1 2 3; do
  for cfg in ship hca2; do
    waitq; l0=$(ld); C=$(mktemp -d /tmp/hca2b-XXXX)
    if [ $cfg = ship ]; then X=$XB; E=; else X=$XH; E="MW_HCA2_ABOVE=$TB/table-rf-above-full.bin MW_HCA2_BELOW=$TB/table-rf-below-1e-09.bin MW_HCA_TAU=1e-4"; fi
    echo "bs2$cfg rf32 T=$T $(./one.sh decks/rf32.nec $T runs/tm-bs2$cfg-rf32-$T env MOMWIRE_SOMM_CACHE=0 MOMWIRE_SOMM_CACHE_DIR=$C MW_HCA_ZDUMP=1 $E $X) load0=$l0" >> $L
    rm -rf $C
  done
done; done
echo "TIMING2DONE $(date)" >> $L
