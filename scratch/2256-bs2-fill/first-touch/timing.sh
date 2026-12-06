#!/bin/bash
# timing.sh N DECK[:on]...  paired, interleaved base/head Release sse2 exes,
# MOMWIRE_THREADS=4, MOMWIRE_TIMES=1, taskset -c 0-5; the order alternates
# each run. -> "deck mode tag run fill_ms total_ms usr sys maxrss_kb minflt"
export OPENBLAS_CORETYPE=Haswell
N=$1; shift
W=~/ft2256-work/timing; mkdir -p $W; cd $W
for r in $(seq 1 $N); do
  for dm in "$@"; do
    d=${dm%%:*}; m=off; X=
    case $dm in *:on) m=on; X=MOMWIRE_X_PAIR_REUSE=1;; esac
    if [ $((r % 2)) = 1 ]; then order="base head"; else order="head base"; fi
    for t in $order; do
      E=~/ft2256-build-$t-Release-sse2/momwire-nec5-bs2-standalone
      cp ~/ft2256-decks/$d.nec .
      /usr/bin/time -f "%U %S %M %R" -o tm.txt env $X MOMWIRE_THREADS=4 MOMWIRE_TIMES=1 MOMWIRE_SOMM_CACHE=0 \
        taskset -c 0-5 $E $d.nec $d.$t.out > run.txt 2>&1
      f=$(grep -o "fill_ms=[0-9.]*" run.txt | head -1 | cut -d= -f2)
      tot=$(grep -o "total_ms=[0-9.]*" run.txt | head -1 | cut -d= -f2)
      echo "$d $m $t $r $f $tot $(cat tm.txt)"
    done
  done
done
