#!/bin/bash
# momwire#2253 exe gate: the bs2 executables (build_exes.sh), base and head,
# avx2 and sse2, against each other and the head Python route
# (#2237's exe_gate.py), switch off, on the #2237 decks and the reproducer.
#   exegate.sh OUT_DIR      (run after zgate.sh: needs /tmp/decks2253)
set -uo pipefail
cd ~/danprof
OUT=$(realpath -m "$1")
PY=~/danprof/.venv/bin/python
G=scratch/2237-triple-memo/exe_gate.py
S=scratch/2253-column-stream
DECKS=(/tmp/decks2253/*.nec)
$S/swap.sh head
for v in avx2 sse2; do
  for b in base head; do
    $PY $G run "$OUT" $b-$v ~/danprof/build-exe-$b-$v/momwire-nec5-bs2-standalone off "${DECKS[@]}"
  done
  MOMWIRE_FORCE_VARIANT=$v $PY $G py "$OUT" off "${DECKS[@]}"
  mv "$OUT/python" "$OUT/python-$v"
done
for v in avx2 sse2; do
  $PY $G cmp "$OUT" base-$v/off head-$v/off > "$OUT/cmp_base-${v}__head-$v.txt"; echo "base~head $v rc=$?"
  $PY $G cmp "$OUT" head-$v/off python-$v/off > "$OUT/cmp_head-${v}__python-$v.txt"; echo "head~python $v rc=$?"
  $PY $G cmp "$OUT" base-$v/off python-$v/off > "$OUT/cmp_base-${v}__python-$v.txt"; echo "base~python $v rc=$?"
done
echo EXEGATE_DONE
