#!/bin/bash
# cost.sh : nec5-bs2 exe on rf32/rf64, T=1/8, B1 off (before) vs default (after), 3 reps, each run after load1 < 1
cd $HOME/mw-2298b1-work
X=$HOME/mw-2298b1-work/exe-bs2/momwire-nec5-bs2-standalone
D=$HOME/mw-2298b1/scratch/2298-b1-default/decks
L=gates/cost.log; : > $L
for p in 1 2 3; do for d in rf32 rf64; do for t in 1 8; do
  ./waitquiet.sh; ./one.sh $D/$d.nec $t runs/c-$d-before-t$t-p$p env MOMWIRE_SOMM_CACHE=0 MOMWIRE_X_CROSSING_ABOVE_RULE=0 $X >> $L
  ./waitquiet.sh; ./one.sh $D/$d.nec $t runs/c-$d-after-t$t-p$p env MOMWIRE_SOMM_CACHE=0 $X >> $L
done; done; done
echo ALLDONE >> $L
