#!/bin/bash
# Paired, interleaved timing (b12 gate 4): each rep runs every cell once, in
# a fresh process, cells in a rotating order. 4 threads (the box is shared).
# usage: timing.sh OUT.jsonl REPS DECK MHZ CELL...   CELL = tree:far:reuse
# (B12_DIALECT=nec4 in the environment reads the deck as NEC-4.2;
# B12_FILL_ONLY=1 times the fill alone)
OUT=$1; REPS=$2; DECK=$3; MHZ=$4; shift 4
PY=$HOME/mw-2238s2-base/.venv/bin/python
export MOMWIRE_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONWARNINGS=ignore
cells=("$@"); n=${#cells[@]}
for ((r=0; r<REPS; r++)); do
  for ((i=0; i<n; i++)); do
    c=${cells[$(( (i + r) % n ))]}
    IFS=: read tree far reuse <<< "$c"
    case $tree in base) src=$HOME/b12-build-basesrc/src;; head) src=$HOME/mw-2238s2-base/src;; esac
    line=$(PYTHONPATH=$src MOMWIRE_X_NEC2_FAR_APPROX=$far MOMWIRE_X_PAIR_REUSE=$reuse \
      $PY $HOME/b12-build-scratch/time_one.py $DECK $MHZ 2>/dev/null | tail -1)
    echo "{\"cell\": \"$c\", \"rep\": $r, \"load\": \"$(cut -d' ' -f1 /proc/loadavg)\", \"r\": $line}" >> $OUT
  done
done
