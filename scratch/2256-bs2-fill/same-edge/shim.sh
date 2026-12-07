#!/bin/bash
# reuse_values phase, lost thread-ms, private taper deck, reuse on. shim.sh OUT REPS
OUT=$1 REPS=$2; : > $OUT; uptime >> $OUT
DECK=~/bal2256-decks/taper-1in-f15.nec
for r in $(seq $REPS); do for v in sse2 avx2; do for T in 2 4 8; do for tr in base head; do
  t=$(mktemp -d /tmp/rvs-mwrt-XXXX); cp $DECK $t/d.nec
  (cd $t && OPENBLAS_CORETYPE=Haswell MOMWIRE_X_PAIR_REUSE=1 MOMWIRE_THREADS=$T MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 BAL_OUT=$t/raw LD_PRELOAD=$HOME/rv2256-work/tools/ompshim.so taskset -c 0-$((T-1)) ~/se2256-build-inst$tr-bspline_nec5-$v/momwire-nec5-bs2-standalone d.nec d.out >/dev/null 2>err)
  echo "$r $v $T $tr $(sed -n 2p $t/raw) $(grep -o "fill_ms=[0-9.]*" $t/err)" >> $OUT
  rm -rf $t
done; done; done; done
uptime >> $OUT
