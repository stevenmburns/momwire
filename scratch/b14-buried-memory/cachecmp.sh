#!/bin/bash
# B14 #1389: peak RSS with the column cache off (0) and at its default (16 MiB),
# alternated, /usr/bin/time -v max RSS (process high-water), N reps.
P=~/b14/.venv/bin/python
export OMP_NUM_THREADS=${T:-4} OPENBLAS_NUM_THREADS=${T:-4}
OUT=${OUT:-cachecmp.jsonl}
for rep in $(seq ${REPS:-2}); do
for spec in "$@"; do
  deck=${spec%%:*}; basis=${spec##*:}
  for mb in 0 16; do
    MOMWIRE_COLUMN_CACHE_MB=$mb /usr/bin/time -v $P peakmap.py $deck --basis $basis --no-instrument > /tmp/b14cc.out 2> /tmp/b14cc.err
    st=$?
    rss=$(grep "Maximum resident" /tmp/b14cc.err | awk "{print \$NF}")
    wall=$(grep "^deck" /tmp/b14cc.out | awk "{print \$(NF-1)}")
    zin=$(grep "^zin" /tmp/b14cc.out)
    echo "{\"deck\":\"$deck\",\"basis\":\"$basis\",\"cache_mb\":$mb,\"rep\":$rep,\"exit\":$st,\"maxrss_kb\":$rss,\"wall\":$wall,\"zin\":\"${zin//\"/}\"}" | tee -a $OUT
  done
done; done
