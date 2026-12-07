#!/bin/bash
# momwire#2256 same-edge windows: base e77c4f51 vs head byte sweep, exe, separate dirs.
#   gates.sh HEADTAG  (HEADTAG=head, or sab for the sabotage build)
set -u
HT=${1:-head}
P=~/rv2256/.venv/bin/python
G=~/rv2256/scratch/2256-bs2-fill/balance/bgate.py
DK=$(sed "s,^,$HOME/rv2256/," ~/rv2256/scratch/2256-bs2-fill/reuse-values/decks.txt)
R=~/rv2256-work/se/gate
VS=${VS:-sse2 avx2} TS=${TS:-1 2 4 8} RS=${RS:-on off}
for reuse in $RS; do for t in $TS; do for v in $VS; do
  for tree in base $HT; do
    O=$R/$tree-$v-t$t-$reuse
    [ $tree = base ] && [ -f $O/runs.jsonl ] && [ $(wc -l < $O/runs.jsonl) = 24 ] && { echo "exe base $v t$t $reuse cached"; continue; }
    taskset -c 0-7 $P $G exe $O ~/se2256-build-$tree-bspline_nec5-$v/momwire-nec5-bs2-standalone $t $reuse $DK
    echo "exe $tree $v t$t $reuse rc=$?"
  done
  $P $G cmp $R/base-$v-t$t-$reuse $R/$HT-$v-t$t-$reuse > $R/cmp-$HT-$v-t$t-$reuse.txt 2>&1
  echo "CMP $HT $v t$t $reuse rc=$? $(tail -1 $R/cmp-$HT-$v-t$t-$reuse.txt | cut -c1-120)"
done; done; done
echo ALLDONE
