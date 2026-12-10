#!/bin/bash
# B gate: atlas (c tables: above 3e-8, below 1e-6) and REF-X (every read exact) for bs2 and razor2p.
cd ~/mw-hca3/scratch/hca3
T3=$PWD/tables3
for D in dip01-gn2 sr32-gn2 rf16 rf32 sea16; do
  S=rf; [ $D = sea16 ] && S=sea
  for E in bs2 rz; do
    X=$PWD/bin/$E-v2; CC=MW_X_NONE=1; [ $E = rz ] && CC=MOMWIRE_X_CROSSING_CHEB=1
    B="MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 MW_HCA2_STATS=1 $CC MW_HCA2_ABOVE=$T3/$S-above-c.bin MW_HCA2_BELOW=$T3/$S-below-c.bin"
    timeout 3000 ./run3.sh $X $D 8 bg-$E-atlas $B
    timeout 6000 ./run3.sh $X $D 8 bg-$E-refx $B MW_HCA3_ALLMISS=1
  done
done
echo BGATEDONE
