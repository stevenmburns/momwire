#!/bin/bash
# momwire#2430 ladders: every row of ladders.jsonl. Two lanes, 3 GB each.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
run() { systemd-run --user --scope -q -p MemoryMax=3G env OMP_NUM_THREADS=2 $PY ladder.py "$@"; }
lane() {
  local geom=$1 ns=$2
  for a in 5 1; do
    for s in bs2 bs2-ek0 bs2-ek1 bs1 razor2p sin; do run $geom $s $a $ns True; done
    for q in 2 8 16; do run $geom bs2-ek0 $a $ns True n_qp_pair_same_edge=$q; run $geom bs2-ek1 $a $ns True n_qp_pair_same_edge=$q; done
    run $geom bs2-ek0 $a $ns False
    run $geom bs2-ek0 $a $ns False n_qp_pair_same_edge=16
  done
}
lane loop 4,8,16,32,64,128 > ladders_loop.jsonl 2> ladders_loop.err &
lane dipole 10,20,40,80,160,320 > ladders_dipole.jsonl 2> ladders_dipole.err &
wait
