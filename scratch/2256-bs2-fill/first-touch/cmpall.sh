#!/bin/bash
# base vs head (exe, py), across threads (each side), exe vs python (each side)
. ~/prof-2187/.venv/bin/activate
T=~/ft2256-work/tools/g.py; R=~/ft2256-work/gate; S=~/prof-2187
for v in sse2 avx2; do for t in 1 4 8; do for m in off on; do
  echo "BH exe $v t$t $m: $(python $T $S cmp $R base/exe-$v-t$t/$m head/exe-$v-t$t/$m | tail -1)"
done; done; done
for v in sse2 avx2; do for m in off on; do
  echo "BH py $v t4 $m: $(python $T $S cmp $R base/py-$v-t4/python/$m head/py-$v-t4/python/$m | tail -1)"
done; done
for side in base head; do for v in sse2 avx2; do for t in 1 8; do for m in off on; do
  echo "THR $side exe $v t4-vs-t$t $m: $(python $T $S cmp $R $side/exe-$v-t4/$m $side/exe-$v-t$t/$m | tail -1)"
done; done; done; done
for side in base head; do for v in sse2 avx2; do for m in off on; do
  echo "XP $side $v $m: $(python $T $S cmp $R $side/exe-$v-t4/$m $side/py-$v-t4/python/$m | tail -1)"
done; done; done
