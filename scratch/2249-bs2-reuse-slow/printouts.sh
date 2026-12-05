#!/bin/bash
# printouts.sh OUTDIR LABEL PY|EXE...: every study deck's printout, reuse off
# and on, from the Python launcher (PY: the venv's momwire-nec5-bs2, one-shot
# by a private runtime dir) and each exe, for byte comparisons.
OUT=$1; shift; mkdir -p "$OUT"
D=$(cd "$(dirname "$0")" && pwd)/decks
T=$(mktemp -d /tmp/mwrt-XXXX); export MOMWIRE_PORTAL_RUNTIME_DIR=$T
cut() { sed "s/^FR 0 [0-9]* /FR 0 $2 /" "$1"; }
for spec in inv2249:201 inv422:11 lpda15:11 inv2249_m1:2 dipole_m1:5 yagi10:2 longwire:2 inv22:2 vertical32:2; do
  deck=${spec%%:*}; cut $D/$deck.nec ${spec#*:} > $T/$deck.nec
  for who in "$@"; do
    name=${who%%=*}; cmd=${who#*=}
    for r in 0 1; do
      MOMWIRE_X_PAIR_REUSE=$r $cmd $T/$deck.nec "$OUT/$deck.$name.r$r.out" 2>/dev/null
    done
  done
done
rm -rf $T
