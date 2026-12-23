#!/bin/bash
# The calibration ladders, one at a time inside one MemoryMax=6G scope.
# cal.jsonl: measured at a9fa230c (PR 1, every break segment asked).
# cal_after.jsonl (OUT=cal_after.jsonl): with the 20-radii rule (Z_on = Z_noek wherever the rule skips).
# tab.txt = python3 tab.py cal.jsonl 20; ratio.txt = python3 ratio.py cal.jsonl.
cd ~/sh-18 && source .venv/bin/activate
D=scratch/2407-break-kernel
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
systemd-run --user --scope -q -p MemoryMax=6G bash -c "
python $D/cal.py $D/${OUT:-cal.jsonl} dip 20,40,80,160,320,640,1280
python $D/cal.py $D/${OUT:-cal.jsonl} fw 42,84,168,336,672,1344,2688
python $D/cal.py $D/${OUT:-cal.jsonl} invv 24,48,96,192,384,768,1536
python $D/cal.py $D/${OUT:-cal.jsonl} rod 40,80,160,320,640
python $D/cal.py $D/${OUT:-cal.jsonl} vert 15,30,60,90,150,300,600
python $D/cal.py $D/${OUT:-cal.jsonl} yagi 10,20,40,80,160,320
python $D/cal.py $D/${OUT:-cal.jsonl} taper 4,10,20,40,80,160
python $D/cal.py $D/${OUT:-cal.jsonl} trap7 10,20,40,80,160,320
python $D/cal.py $D/${OUT:-cal.jsonl} trap14 10,20,40,80,160,320
python $D/cal.py $D/${OUT:-cal.jsonl} bur 10,20,40,80,160,240
"

