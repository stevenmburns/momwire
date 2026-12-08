#!/bin/bash
# run_classes.sh OUT DECK... : each deck off / on / ref (B1 on, c x4), one JSON line each
cd "$(dirname "$0")"
OUT=$1; shift
for d in "$@"; do
  (
    C=$(mktemp -d /tmp/mw2298b1-somm.XXXX)
    for m in off on ref; do
      MOMWIRE_SOMM_CACHE_DIR=$C MOMWIRE_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        ../../.venv/bin/python probe.py "$d" $m 2>/dev/null | tail -1 >> "$OUT"
    done
    rm -rf "$C"
  ) &
done
wait
echo DONE >> "$OUT"
