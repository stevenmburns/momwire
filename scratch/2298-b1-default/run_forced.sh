#!/bin/bash
# run_forced.sh OUT DECK... : declined decks: off, on --force, ref --force (B1 forced: no min-segs, whole grid)
cd "$(dirname "$0")"
OUT=$1; shift
C=$(mktemp -d /tmp/mw2298b1-somm.XXXX)
for d in "$@"; do
  p=$d; [ -f "$p" ] || p=../../$d
  fl=""; case $d in *nec42*) fl=--nec4;; esac
  for m in "off" "on --force" "ref --force"; do
    MOMWIRE_SOMM_CACHE_DIR=$C MOMWIRE_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      timeout 3600 ../../.venv/bin/python probe.py "$p" $m $fl 2>/dev/null | tail -1 | sed "s|^{|{\"path\": \"$d\", |" >> "$OUT"
  done
done
rm -rf "$C"; echo DONE >> "$OUT"
