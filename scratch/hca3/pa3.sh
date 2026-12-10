#!/bin/bash
# PA3: shipped paths (atlas off), evaluator fix off vs on: Zin moves.
cd ~/mw-hca3/scratch/hca3
for D in rf16 rf32 sr32-gn2 dip01-gn2 sea16; do
  for F in 0 3; do
    ./run3.sh $PWD/exe-rz/momwire-nec5-razor2p-standalone $D 8 pa3-rz-f$F MW_HCA3_EVFIX=$F
    ./run3.sh $PWD/exe-rz/momwire-nec5-razor2p-standalone $D 8 pa3-rzcc-f$F MW_HCA3_EVFIX=$F MOMWIRE_X_CROSSING_CHEB=1
    ./run3.sh $PWD/exe-bs2/momwire-nec5-bs2-standalone $D 8 pa3-bs2-f$F MW_HCA3_EVFIX=$F
  done
done
echo PA3DONE
