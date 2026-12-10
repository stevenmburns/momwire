#!/bin/bash
# rgate.sh: after the rebase onto 502d85f8, atlas vs REF-X on rf32 (bgate.sh settings), bs2 and razor2p.
cd ~/mw-hca3/scratch/hca3
T3=$PWD/tables3; D=rf32; S=rf
for E in bs2 rz; do
  X=$PWD/bin-new/$E-v2; CC=MW_X_NONE=1; [ $E = rz ] && CC=MOMWIRE_X_CROSSING_CHEB=1
  B="MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 MW_HCA2_STATS=1 $CC MW_HCA2_ABOVE=$T3/$S-above-c.bin MW_HCA2_BELOW=$T3/$S-below-c.bin"
  timeout 3000 ./run3.sh $X $D 8 rb-$E-atlas $B
  timeout 6000 ./run3.sh $X $D 8 rb-$E-refx $B MW_HCA3_ALLMISS=1
done
echo RGATEDONE
