#!/bin/bash
# momwire#2256 lever (a): paired, interleaved timing of the base and head
# bs2 executables and of razor2p (base and head; razor2p shares none of the
# changed loops, so it is a drift control), MOMWIRE_THREADS=4, cores 0-3
# (four physical cores; their HT siblings stay idle), OPENBLAS_CORETYPE=Haswell (no AVX-512 kernels), MOMWIRE_TIMES=1.
#   timing.sh OUT REPS
# Each line: rep engine tree deck reuse rc fill_ms ... total_ms
set -u
OUT=$1 REPS=$2
D=~/bal2256-decks
uptime > $OUT
for r in $(seq $REPS); do
  for spec in single-1in-f15:off taper-1in-f15:off taper-1in-f15:on single-c-f15:off; do
    deck=${spec%:*}; reuse=${spec#*:}
    for eng in bs2 razor2p; do for tree in base head; do
      if [ $eng = bs2 ]; then exe=~/bal2256-$tree-bspline_nec5-sse2-Release/momwire-nec5-bs2-standalone
      else exe=~/bal2256-$tree-razor2p-sse2-Release/momwire-nec5-razor2p-standalone; fi
      t=$(mktemp -d /tmp/bal-mwrt-XXXX); cp $D/$deck.nec $t/d.nec
      x=0; [ $reuse = on ] && x=1
      (cd $t && env -u MOMWIRE_X_PAIR_REUSE MOMWIRE_X_PAIR_REUSE=$x OPENBLAS_CORETYPE=Haswell MOMWIRE_THREADS=4 MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 \
        taskset -c 0-3 $exe d.nec d.out > /dev/null 2> err.txt); rc=$?
      echo "$r $eng $tree $deck $reuse rc=$rc $(grep -h "times:" $t/err.txt | tail -1 | grep -o "threads=[0-9]* .*total_ms=[0-9.]*")" >> $OUT
      rm -rf $t
    done; done
  done
done
uptime >> $OUT
