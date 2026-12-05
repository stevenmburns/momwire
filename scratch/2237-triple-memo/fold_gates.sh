#!/bin/bash
# fold gates: byte gates base (a3877ee8) vs head, exe + Python, on/off
set -u
G=$HOME/mw-2237cpp/scratch/2237-triple-memo/exe_gate.py
PY=$HOME/mw-2237cpp/.venv/bin/python
W=$HOME/fold-work
EB=$HOME/exe-fold
export GATE_ENV=MOMWIRE_X_PAIR_REUSE
for set in buried free; do
  R=$W/res-$set; D=$W/${set}_decks
  decks=$(ls $D/*.nec)
  for mode in off on; do
    for v in avx2 sse2; do
      $PY $G run $R base-$v $EB/base-$v/momwire-nec5-bs2-standalone $mode $decks > $R.base-$v-$mode.log 2>&1 &
      $PY $G run $R head-$v $EB/head-$v/momwire-nec5-bs2-standalone $mode $decks > $R.head-$v-$mode.log 2>&1 &
      wait
    done
    for v in avx2 sse2; do
      fv=""; [ $v = sse2 ] && fv=sse2
      env PYTHONPATH=$HOME/mw-fold-base/src MOMWIRE_FORCE_VARIANT=$fv GATE_PY_TAG=pybase-$v $PY $G py $R $mode $decks > $R.pybase-$v-$mode.log 2>&1 &
      env PYTHONPATH=$HOME/mw-2237cpp/src MOMWIRE_FORCE_VARIANT=$fv GATE_PY_TAG=pyhead-$v $PY $G py $R $mode $decks > $R.pyhead-$v-$mode.log 2>&1 &
      wait
    done
  done
done
echo GATES-DONE
