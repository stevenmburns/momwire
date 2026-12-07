#!/bin/bash
# B14 paired runs: base (~/b14-base, the 144ceb31 worktree with its own build)
# and head (~/b14) alternated, order flipped each rep. One cold process per
# run; /usr/bin/time -v max RSS is the process high-water mark.
#   paired.sh OUT.jsonl REPS SPEC...   SPEC = py:DECK:BASIS | exe:DECK:BASIS(cmake)
P=~/b14/.venv/bin/python
export OMP_NUM_THREADS=${T:-4} OPENBLAS_NUM_THREADS=${T:-4}
OUT=$1; REPS=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
for rep in $(seq $REPS); do
  if [ $((rep % 2)) = 1 ]; then order="base head"; else order="head base"; fi
  for spec in "$@"; do
    IFS=: read kind deck basis <<< "$spec"
    for b in $order; do
      if pgrep -x quartus >/dev/null || pgrep -f quartus_ >/dev/null; then echo "{\"quartus\":true}" >> $OUT; fi
      W=$(mktemp -d /tmp/mwrt-XXXX)
      if [ $kind = py ]; then
        if [ $b = base ]; then PP=$HOME/b14-base/src; else PP=; fi
        PYTHONPATH=$PP /usr/bin/time -v $P $HERE/peakmap.py $HERE/$deck --basis $basis --no-instrument > $W/out 2> $W/err
        st=$?
        wall=$(grep "^deck" $W/out | awk "{print \$(NF-1)}")
        zin=$(grep "^zin" $W/out | sed "s/\"//g")
        which=$(grep "^momwire" $W/out | awk "{print \$2}")
      else
        exe=$(ls ~/b14-exe/$b/$basis-avx2/momwire-*-standalone)
        cp $HERE/$deck $W/d.nec
        ( cd $W && MOMWIRE_SOMM_CACHE=0 /usr/bin/time -v $exe d.nec d.out > out 2> err ); st=$?
        wall=$(grep "Elapsed (wall" $W/err | awk "{print \$NF}")
        zin=$(md5sum $W/d.out 2>/dev/null | cut -c1-12)
        which=$exe
      fi
      rss=$(grep "Maximum resident" $W/err | awk "{print \$NF}")
      echo "{\"rep\":$rep,\"kind\":\"$kind\",\"deck\":\"$deck\",\"basis\":\"$basis\",\"build\":\"$b\",\"exit\":$st,\"maxrss_kb\":${rss:-0},\"wall\":\"$wall\",\"out\":\"$zin\",\"which\":\"$which\",\"load\":\"$(awk '{print $1}' /proc/loadavg)\"}" | tee -a $OUT
      rm -rf $W
    done
  done
done
