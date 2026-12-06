#!/bin/bash
# momwire#2256 lever (a): the byte gates, base vs head, separate directories.
#   gates.sh exe|py   -> ~/bal2256-gate/{exe,py}/TREE-VAR-tT-REUSE/
set -u
P=~/mw-2237cpp/.venv/bin/python
G=~/bal2256-tools/bgate.py
D=~/bal2256-decks
DECKS="$(ls $D/*-f1.nec $D/*-f15.nec) $D/ground/somm-invv.nec $D/ground/buried-radials.nec $(ls $D/exegate/*.nec)"
for reuse in off on; do for t in 4 1 2 8; do for v in sse2 avx2; do
  # every deck at 4 threads; at 1, 2 and 8 the three 1 in 15-frequency
  # decks are left out (the 1-frequency ones carry the same geometry)
  DK="$DECKS"; [ $t != 4 ] && DK=$(echo $DECKS | tr " " "\n" | grep -v -- "-1in-f15" | tr "\n" " ")
  for tree in base head; do
  O=~/bal2256-gate/$1/$tree-$v-t$t-$reuse
  if [ $1 = exe ]; then
    taskset -c 0-5 $P $G exe $O ~/bal2256-$tree-bspline_nec5-$v-Release/momwire-nec5-bs2-standalone $t $reuse $DK
  else
    S=~/mw-2237cpp/src; [ $tree = base ] && S=~/bal2256-base/src
    taskset -c 0-5 $P $G py $O $S $v $t $reuse $DK
  fi
  echo "$1 $tree $v t$t $reuse rc=$?"
done
$P $G cmp ~/bal2256-gate/$1/base-$v-t$t-$reuse ~/bal2256-gate/$1/head-$v-t$t-$reuse > ~/bal2256-gate/$1/cmp-$v-t$t-$reuse.txt 2>&1
echo "CMP $1 $v t$t $reuse rc=$? $(tail -1 ~/bal2256-gate/$1/cmp-$v-t$t-$reuse.txt | cut -c1-60)"
done; done; done
echo ALLDONE
