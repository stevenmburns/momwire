#!/bin/bash
# momwire#2256 reuse_values: base vs head byte sweep, exe, separate dirs.
set -u
P=~/rv2256/.venv/bin/python
G=~/rv2256/scratch/2256-bs2-fill/balance/bgate.py  # base vs head, separate dirs
DK=$(sed "s,^,$HOME/rv2256/," ~/rv2256/scratch/2256-bs2-fill/reuse-values/decks.txt)
R=~/rv2256-work/gate
for reuse in on off; do for t in 1 2 4 8; do for v in sse2 avx2; do
  for tree in base head; do
    O=$R/$tree-$v-t$t-$reuse
    taskset -c 0-7 $P $G exe $O ~/rv2256-build-$tree-bspline_nec5-$v/momwire-nec5-bs2-standalone $t $reuse $DK
    echo "exe $tree $v t$t $reuse rc=$?"
  done
  $P $G cmp $R/base-$v-t$t-$reuse $R/head-$v-t$t-$reuse > $R/cmp-$v-t$t-$reuse.txt 2>&1
  echo "CMP $v t$t $reuse rc=$? $(tail -1 $R/cmp-$v-t$t-$reuse.txt | cut -c1-200)"
done; done; done
echo ALLDONE
