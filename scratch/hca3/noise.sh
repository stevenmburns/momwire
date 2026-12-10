#!/bin/bash
# C: Zin sensitivity to a constant table error delta = 1e-6 (metric |dS|/|cm|), per family.
cd ~/mw-hca3/scratch/hca3
T3=$PWD/tables3
for D in rf32 rf16 sr32-gn2 dip01-gn2; do
  for E in rz bs2; do
    X=$PWD/bin/$E-v1; CC=MW_X_NONE=1; [ $E = rz ] && CC=MOMWIRE_X_CROSSING_CHEB=1
    B="MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 $CC"
    ./run3.sh $X $D 8 nz-$E-0 $B MW_HCA2_ABOVE=$T3/rf-above-9d.bin MW_HCA2_BELOW=$T3/rf-below-9.bin
    for S in 1 2; do
      ./run3.sh $X $D 8 nz-$E-a6s$S $B MW_HCA2_ABOVE=$T3/nz-above-s$S.bin MW_HCA2_BELOW=$T3/rf-below-9.bin
      ./run3.sh $X $D 8 nz-$E-b6s$S $B MW_HCA2_ABOVE=$T3/rf-above-9d.bin MW_HCA2_BELOW=$T3/nz-below-s$S.bin
    done
  done
done
echo NOISEDONE
