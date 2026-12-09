#!/bin/bash
# accuracy matrix (not timed): shipped, shipped+cc, HCA2 (registered), HCA2 on main below rule; path and reader checks on rf32
cd ~/mw-hca2/scratch/hca2
R=$PWD/exe-rz/momwire-nec5-razor2p-standalone; TB=$PWD/tables
H="MOMWIRE_X_CROSSING_CHEB=1 MW_HCA2_ABOVE=$TB/table-rf-above-1e-09.bin MW_HCA2_BELOW=$TB/table-rf-below-1e-09.bin MW_HCA2_STATS=1"
for D in rf16 rf32 rf64 sr32-gn2 dip01-gn2; do
  ./run.sh $R $D 8 acc-A
  ./run.sh $R $D 8 acc-B MOMWIRE_X_CROSSING_CHEB=1
  ./run.sh $R $D 8 acc-H $H MW_HCA_TAU=1e-4
  ./run.sh $R $D 8 acc-Hm $H
done
for p in sse2 scalar; do ./run.sh $R rf32 8 acc-H-$p $H MW_HCA_TAU=1e-4 MW_HCA2_PATH=$p; done
./run.sh $R rf32 8 acc-H-t9 $H MW_HCA_TAU=1e-9
# the probe-0 scalar reader, same tables, same rule (grid filled underneath, as in probe 0)
./run.sh $R rf32 8 acc-old MOMWIRE_X_CROSSING_CHEB=1 MW_HCA_ABOVE=$TB/table-rf-above-1e-09.bin MW_HCA_BELOW=$TB/table-rf-below-1e-09.bin MW_HCA_TAU=1e-4
echo ACC1DONE
