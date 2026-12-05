#!/bin/bash
# paired, interleaved: base (main) vs head shipped sse2 nec5-bs2, pair_reuse ON, radial 16/32, 3 repeats
set -u
G=$HOME/mw-2237cpp/scratch/2237-triple-memo/exe_gate.py
PY=$HOME/mw-2237cpp/.venv/bin/python
R=$HOME/fold-work/tres
D=$HOME/fold-work/buried_decks
export GATE_TIMES=1 GATE_ENV=MOMWIRE_X_PAIR_REUSE
uptime > $R.uptime_before
for rep in 1 2 3; do
  for deck in radial16 radial32; do
    sides="base head"; [ $((rep % 2)) = 0 ] && sides="head base"
    for side in $sides; do
      $PY $G run $R $side-sse2-r$rep $HOME/exe-fold/$side-sse2/momwire-nec5-bs2-standalone on $D/$deck.nec
    done
  done
done
uptime > $R.uptime_after
echo TIMING-DONE
