#!/bin/bash
# momwire#2253 Z gate: the buried Z sha1 of each build (swap.sh) on the
# reproducer decks and the #2237 decks, avx2 and sse2, and deck_probe's cache
# counters on two of them.   zgate.sh OUT_DIR
set -uo pipefail
cd ~/danprof
OUT=$(realpath -m "$1")
mkdir -p "$OUT"
PY=~/danprof/.venv/bin/python
S=scratch/2253-column-stream
mkdir -p /tmp/decks2253
(cd scratch/2237-triple-memo && $PY exe_decks.py /tmp/decks2253 > /dev/null)
$PY $S/repro.py deck > /tmp/decks2253/repro_radial36.nec
for build in base head; do
  $S/swap.sh $build
  for v in avx2 sse2; do
    export MOMWIRE_FORCE_VARIANT=$v OMP_NUM_THREADS=8
    for args in "--shape radial" "--shape radial --digits 4" "--shape comb --N 48" \
                "--shape hub --N 116 --slope 0.03"; do
      $PY $S/repro.py run $args --tag "$build/$v/$args" >> "$OUT/repro.jsonl"
    done
    while read -r kind n rest; do
      [ -z "$kind" ] && continue
      (cd scratch/2237-triple-memo && $PY run.py $kind $n $rest --tag "$build/$v") \
        >> "$OUT/d2237.jsonl"
    done < scratch/2237-triple-memo/decks.txt
    for d in repro_radial36 radial32; do
      $PY $S/deck_probe.py /tmp/decks2253/$d.nec > "$OUT/probe_${build}_${v}_$d.jsonl"
    done
  done
done
$S/swap.sh head
echo ZGATE_DONE
