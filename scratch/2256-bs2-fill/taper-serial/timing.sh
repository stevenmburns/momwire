#!/bin/bash
# paired, interleaved base/head timing: sse2 exe, 4 threads, MOMWIRE_TIMES=1
# usage: timing.sh N DECK...   -> lines "deck tag run fill_ms total_ms user sys"
N=$1; shift
W=~/taper2256-work/timing; mkdir -p $W; cd $W
for r in $(seq 1 $N); do
  for d in "$@"; do
    # alternate the order each run so neither side always goes first
    if [ $((r % 2)) = 1 ]; then order="base head"; else order="head base"; fi
    for t in $order; do
      E=~/taper2256-build-$t-sse2/momwire-nec5-bs2-standalone
      cp ~/taper2256-work/decks/$d.nec .
      /usr/bin/time -f "%U %S" -o tm.txt env MOMWIRE_THREADS=4 MOMWIRE_TIMES=1 MOMWIRE_SOMM_CACHE=0 ${EXTRA_ENV:-} \
        taskset -c 0-5 $E $d.nec $d.$t.out > run.txt 2>&1
      f=$(grep -o "fill_ms=[0-9.]*" run.txt | head -1 | cut -d= -f2)
      tot=$(grep -o "total_ms=[0-9.]*" run.txt | head -1 | cut -d= -f2)
      echo "$d $t $r $f $tot $(cat tm.txt)"
    done
  done
done
