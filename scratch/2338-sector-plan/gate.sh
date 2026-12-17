#!/bin/bash
# momwire#2338 bit gate driver: every (deck, cfg, cheb, variant, threads) on
# both trees, base (~/sh-12b, PYTHONPATH) and change (~/sh-12), one JSON line
# each into $1 (tagged "tree").
out=$1
cd ~/sh-12/scratch/2338-sector-plan
T=~/sh-12/tests
A="r16.nec r16h.nec $T/data/symmetry_cheb_2316/r2.nec $T/data/symmetry_cheb_2316/r3.nec $T/data/symmetry_cheb_2316/r6h.nec $T/data/symmetry_rows_2320/r16.nec $T/data/symmetry_rows_2320/r16h.nec $T/data/symmetry_rows_2320/r32.nec $T/data/symmetry_rows_2320/r32h.nec $T/fixtures/bspline_printout_buried/ab_hub8.nec $T/fixtures/bspline_printout_buried/ab_hub16.nec $T/fixtures/bspline_printout_crossing/aca_vertical_screen.nec"
one() {  # tree deck cfg cheb variant threads
  local pp=""; [ "$1" = base ] && pp=$HOME/sh-12b/src
  local line
  line=$(flock -s ~/timing.lock env PYTHONPATH=$pp MOMWIRE_FORCE_VARIANT=$5 OMP_NUM_THREADS=$6 MOMWIRE_THREADS=$6 \
    timeout 900 ~/sh-12/.venv/bin/python zgate.py $2 $3 $4 2>>$out.err)
  echo "{\"tree\": \"$1\", \"path\": \"$2\", \"r\": ${line:-null}}" >> $out
}
for v in avx2 sse2; do for th in 1 8; do
  for d in $A; do for c in rot partial; do for ch in 1 0; do
    for tr in base chg; do one $tr $d $c $ch $v $th; done
  done; done; done
  for d in r64.nec r64h.nec; do for c in rot partial; do for ch in 1 0; do
    for tr in base chg; do one $tr $d $c $ch $v $th; done
  done; done; done
  for d in r16.nec r16h.nec $T/fixtures/bspline_printout_buried/ab_hub16.nec $T/fixtures/bspline_printout_crossing/aca_vertical_screen.nec r64.nec; do
    for tr in base chg; do one $tr $d dense 1 $v $th; done
  done
  for tr in base chg; do one $tr r256.nec rot 1 $v $th; done
done; done
echo DONE >> $out.err
