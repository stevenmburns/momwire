#!/bin/bash
# momwire#2256 values first-touch: paired base/head, reuse_values phase (shim) + fill_ms, T=4.
#   rv2256-values-timing.sh OUT REPS
set -u
OUT=$1 REPS=$2; : > $OUT; uptime >> $OUT
for r in $(seq $REPS); do for dk in bent_fs_f6 bent_gn1_f6; do for v in sse2 avx2; do
  order="base head"; [ $((r % 2)) = 0 ] && order="head base"
  for tr in $order; do
    t=$(mktemp -d /tmp/rvt-mwrt-XXXX); cp ~/rv2256/scratch/2256-bs2-fill/values-first-touch/decks/$dk.nec $t/d.nec
    (cd $t && env -u MOMWIRE_X_PAIR_REUSE OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 MOMWIRE_X_PAIR_REUSE=1 MOMWIRE_THREADS=4 MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 BAL_OUT=$t/raw LD_PRELOAD=$HOME/rv2256-work/tools/ompshim.so taskset -c 0-3 ~/rvinst-$tr-$v/momwire-nec5-bs2-standalone d.nec d.out >/dev/null 2>err)
    echo "$r $dk $v 4 $tr $(sed -n 2p $t/raw) $(grep -h "^times:" $t/err | tail -1 | grep -o "fill_ms=[0-9.]*") $(grep -h "^times:" $t/err | tail -1 | grep -o "total_ms=[0-9.]*")" >> $OUT
    rm -rf $t
  done
done; done; done
uptime >> $OUT
