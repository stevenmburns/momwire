#!/bin/bash
# cost2.sh : the decks B1 used to decline (whole grid now), T=1 and T=8, before/after, 3 reps
cd $HOME/mw-2298b1-work
while ! grep -q ALLDONE gates/cost.log; do sleep 30; done
X=$HOME/mw-2298b1-work/exe-bs2/momwire-nec5-bs2-standalone
L=gates/cost2.log; : > $L
for p in 1 2 3; do for d in xdecks/ground_rod_efhw_wa7ark xdecks/radial8_pair_reuse xdecks/t1860_efhw_lo; do for t in 1 8; do
  n=$(basename $d)
  ./waitquiet.sh; ./one.sh $d.nec $t runs/c-$n-before-t$t-p$p env MOMWIRE_SOMM_CACHE=0 MOMWIRE_X_CROSSING_ABOVE_RULE=0 $X >> $L
  ./waitquiet.sh; ./one.sh $d.nec $t runs/c-$n-after-t$t-p$p env MOMWIRE_SOMM_CACHE=0 $X >> $L
done; done; done
echo ALLDONE >> $L
