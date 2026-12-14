#!/bin/bash
# momwire#2367: the timing table. Run as `flock -x ~/timing.lock time_all.sh`
# with BASE_EXE / CHANGE_EXE set; it waits for the 1-minute load to fall
# under 0.5, then runs the exe pairs and the Python pairs back to back.
cd "$(dirname "$0")/../.."
H=scratch/2367-touching-image
D=scratch/2366-buried-orders/decks
DECKS="$D/buried_hub32_crossing.nec tests/data/crossing_cheb_1173/hub8.nec $D/fx_ab_hub16.nec $D/fx_slant_base_source.nec"
until awk '{exit !($1 < 0.5)}' /proc/loadavg; do sleep 20; done
echo "load at start: $(cat /proc/loadavg)"
.venv/bin/python scratch/2366-buried-orders/time_exe.py $H/timing_exe.jsonl "$BASE_EXE" "$CHANGE_EXE" 7 $DECKS
echo "load after exe: $(cat /proc/loadavg)"
MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  .venv/bin/python $H/time_py.py $H/timing_py.jsonl 7 $DECKS
MOMWIRE_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MOMWIRE_FORCE_VARIANT=sse2 \
  .venv/bin/python $H/time_py.py $H/timing_py.jsonl 7 $DECKS
echo "load at end: $(cat /proc/loadavg)"
