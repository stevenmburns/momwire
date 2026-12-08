#!/bin/bash
# census.sh OUT : every buried fixture deck with B1 on (the new default) -- which take B1
cd "$(dirname "$0")"
OUT=$1
C=$(mktemp -d /tmp/mw2298b1-somm.XXXX)
for d in $(cd ../.. && grep -rlE "^GE[ ,]+-1" --include=*.nec tests/fixtures | sort) tdecks/*.nec decks/*.nec; do
  p=$d; [ -f "$p" ] || p=../../$d
  fl=""; case $d in *nec42*|*eznec_nec42*) fl=--nec4;; esac
  MOMWIRE_SOMM_CACHE_DIR=$C MOMWIRE_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    timeout 1800 ../../.venv/bin/python probe.py "$p" default $fl 2>/dev/null | tail -1 | sed "s|^{|{\"path\": \"$d\", |" >> "$OUT"
done
rm -rf "$C"; echo DONE >> "$OUT"
