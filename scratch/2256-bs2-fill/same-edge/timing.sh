#!/bin/bash
# momwire#2256 reuse_values: paired interleaved base/head timing, private taper deck, reuse on.
#   timing.sh OUT REPS
set -u
OUT=$1 REPS=$2
DECK=~/bal2256-decks/taper-1in-f15.nec
uptime > $OUT
for r in $(seq $REPS); do
  for v in sse2 avx2; do for T in 1 2 4 8; do
    order="base head"; [ $((r % 2)) = 0 ] && order="head base"
    for tree in $order; do
      exe=~/se2256-build-$tree-bspline_nec5-$v/momwire-nec5-bs2-standalone
      t=$(mktemp -d /tmp/rvt-mwrt-XXXX); cp $DECK $t/d.nec
      (cd $t && env -u MOMWIRE_X_PAIR_REUSE MOMWIRE_X_PAIR_REUSE=1 OPENBLAS_CORETYPE=Haswell MOMWIRE_THREADS=$T MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 \
        taskset -c 0-$((T-1)) $exe d.nec d.out > /dev/null 2> err.txt); rc=$?
      echo "$r $v t$T $tree rc=$rc $(grep -h "^times:" $t/err.txt | tail -1 | grep -o "threads=[0-9]* .*total_ms=[0-9.]*")" >> $OUT
      rm -rf $t
    done
  done; done
done
uptime >> $OUT
