#!/bin/bash
# momwire#2256: base vs head bs2 executables, paired and interleaved
# (base, head, base, head ... per deck per repeat), OMP_NUM_THREADS=4,
# MOMWIRE_TIMES=1, reuse off; one line per run with the times: line.
#   timing.sh OUT REPS EXE_BASE EXE_HEAD DECK...
set -u
OUT=$1 REPS=$2 BASE=$3 HEAD=$4; shift 4
uptime > $OUT
for r in $(seq $REPS); do for d in "$@"; do for tag in base head; do
  exe=$BASE; [ $tag = head ] && exe=$HEAD
  t=$(mktemp -d /tmp/mwrt-XXXX); cp $d $t/d.nec
  (cd $t && env -u MOMWIRE_X_PAIR_REUSE OMP_NUM_THREADS=4 MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 $exe d.nec d.out >/dev/null 2>err.txt); rc=$?
  echo "$r $tag $(basename $d .nec) rc=$rc $(grep -h "times:" $t/err.txt | tail -1 | grep -o "fill_ms=[0-9.]* factor_ms=[0-9.]*.*total_ms=[0-9.]*")" >> $OUT
  rm -rf $t
done; done; done
uptime >> $OUT
