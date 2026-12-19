#!/bin/bash
# momwire#2215: the subdivision each cell needs (probe_theta_need.py), for a table to R_TOP.
# Runs against the FROZEN copy of the package (origin/main's module) so the
# live tree can be edited meanwhile; resumes, skipping cells already recorded.
cd ~/sh-20/scratch/2215-row0
RTOP=$1; OUT=$2; export NULL_FLOOR=1e-3
touch $OUT
for zp in 0.05 0.3; do
for g in "3 0.0001" "5 0.001" "13 0.005" "20 0.03" "80 0.01"; do
for f in 1.8 3.5 7 14 21 28.4 30; do
  set -- $g
  if PYTHONPATH= python3 - "$OUT" $1 $2 $f $zp <<'PY'
import json, sys
out, er, sg, f, zp = sys.argv[1], *map(float, sys.argv[2:])
for l in open(out):
    if l.startswith("{"):
        r = json.loads(l)
        if (r["er"], r["sigma"], r["f_MHz"], r["zp"]) == (er, sg, f, zp):
            sys.exit(0)
sys.exit(1)
PY
  then continue; fi
  PYTHONPATH=$PWD/frozen_r flock -s ~/timing.lock ../../.venv/bin/python probe_theta_need.py $1 $2 $f $zp $RTOP >> $OUT 2>>${OUT%.jsonl}.err
done; done; done
echo SWEEP-DONE >> $OUT
