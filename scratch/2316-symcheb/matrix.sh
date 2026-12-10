#!/bin/bash
# The momwire#2316 timing matrix: every deck x route, REPS runs each, run
# only while the box's 1-minute load is under 1.0. One JSON line per run.
cd ~/mw-2316
REPS=${REPS:-3}
DECKS=${DECKS:-"r16 r16h r32 r32h"}
CFGS=${CFGS:-"off rot partial nocheb"}
DIR=${DIR:-scratch/2316-symcheb}
for d in $DECKS; do for c in $CFGS; do for i in $(seq $REPS); do
  while awk '{exit !($1 >= 1.0)}' /proc/loadavg; do sleep 5; done
  OMP_NUM_THREADS=8 .venv/bin/python scratch/2316-symcheb/measure.py $DIR/$d.nec $c 2>/dev/null | tail -1
done; done; done
