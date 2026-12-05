#!/bin/bash
# momwire#2237 step 6 in C++: the certification executables` wall and fill
# time, switch off against on, paired and interleaved, 2 repeats, radial 16
# and 32 (exe_decks.py), avx2 and sse2 builds. Run on an idle machine.
# usage: exe_timing.sh RESULTS DECK_DIR EXE_AVX2 EXE_SSE2
set -u
R=$1 D=$2 A=$3 S=$4
HERE=$(cd "$(dirname "$0")" && pwd)
export GATE_TIMES=1
uptime > "$R.uptime_before"
for rep in 1 2; do
  for deck in radial16 radial32; do
    for v in avx2 sse2; do
      exe=$A; [ $v = sse2 ] && exe=$S
      for m in off on; do
        python "$HERE/exe_gate.py" run "$R" "$v-r$rep" "$exe" $m "$D/$deck.nec"
      done
    done
  done
done
uptime > "$R.uptime_after"
