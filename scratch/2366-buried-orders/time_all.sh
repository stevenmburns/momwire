#!/bin/bash
# momwire#2366: the timing table. Run as `flock -x ~/timing.lock time_all.sh`
# once the 1-minute load is under 0.5; it waits for that, then runs the exe
# pairs and the Python pairs back to back.
cd "$(dirname "$0")/../.."
H=scratch/2366-buried-orders
DECKS="$H/decks/buried_hub32_crossing.nec tests/data/crossing_cheb_1173/hub8.nec $H/decks/fx_ab_hub16.nec"
until awk '{exit !($1 < 0.5)}' /proc/loadavg; do sleep 20; done
echo "load at start: $(cat /proc/loadavg)"
.venv/bin/python $H/time_exe.py $H/timing_exe.jsonl "$BASE_EXE" "$CHANGE_EXE" 7 $DECKS
echo "load after exe: $(cat /proc/loadavg)"
MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  .venv/bin/python $H/time_py.py $H/timing_py.jsonl 7 $DECKS
MOMWIRE_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MOMWIRE_FORCE_VARIANT=sse2 \
  .venv/bin/python $H/time_py.py $H/timing_py.jsonl 7 $DECKS
echo "load at end: $(cat /proc/loadavg)"
