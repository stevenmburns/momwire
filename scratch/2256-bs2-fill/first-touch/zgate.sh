#!/bin/bash
# zgate.sh SIDE CORES -> ~/ft2256-work/zgate/SIDE/<v>-t<t>-<m>.txt : "deck ZHASH n=.. hash" per solve
set -u
export OPENBLAS_CORETYPE=Haswell
SIDE=$1; C=$2
O=~/ft2256-work/zgate/$SIDE; mkdir -p $O
DECKS="$(ls ~/ft2256-decks/*.nec) $(ls ~/ft2256-decks/exegate/*.nec)"
for v in sse2 avx2; do E=~/ft2256-build-$SIDE-Release-$v/momwire-nec5-bs2-standalone
  echo "$SIDE $v exe $E sha $(sha256sum $E | cut -c1-16)" >> $O/which.txt
  for t in ${ZTHREADS:-4}; do for m in off on; do
    F=$O/$v-t$t-$m.txt; : > $F
    for d in $DECKS; do
      W=$(mktemp -d /tmp/mwrt-XXXX); cp $d $W/
      if [ $m = on ]; then X=MOMWIRE_X_PAIR_REUSE=1; else X=; fi
      (cd $W && env $X MOMWIRE_THREADS=$t MOMWIRE_SOMM_CACHE=0 taskset -c $C $E $(basename $d) out.txt > /dev/null 2> err.txt; echo "rc=$?" >> err.txt)
      grep -E "ZHASH|rc=" $W/err.txt | sed "s|^|$(basename $d .nec) |" >> $F
      rm -rf $W
    done
    echo "z $SIDE $v t$t $m solves=$(grep -c ZHASH $F) rcbad=$(grep -c "rc=[1-9]" $F)"
  done; done; done
