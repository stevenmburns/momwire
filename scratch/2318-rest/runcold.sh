#!/bin/bash
cd ~/mw-2318/scratch/2318-rest
OUT=$1; : > $OUT
for d in e32 r16 r32 r32h r64; do for c in off rot; do
  while [ "$(cut -d" " -f1 /proc/loadavg | cut -d. -f1)" -ge 2 ]; do sleep 20; done
  OMP_NUM_THREADS=8 ../../.venv/bin/python families.py $d.nec $c --cold >> $OUT
done; done
