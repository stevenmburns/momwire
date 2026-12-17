#!/bin/bash
# momwire#2338 timing, loaded box: r16/r64/r256 rot, base (~/sh-12b) vs
# change, T8 and T1, base/change interleaved per rep, 3 reps, one fresh
# process per run; flock -x held for ONE run at a time (released between
# runs), no quiet-wait; /proc/loadavg recorded before each run.
out=$1
cd ~/sh-12/scratch/2338-sector-plan
for th in 8 1; do for d in r16 r64 r256; do for rep in 1 2 3; do
  if [ $rep = 2 ]; then order="chg base"; else order="base chg"; fi
  for tr in $order; do
    pp=""; [ $tr = base ] && pp=$HOME/sh-12b/src
    line=$(flock -x ~/timing.lock bash -c "echo \$(cut -d' ' -f1-3 /proc/loadavg) >&2; env PYTHONPATH=$pp OMP_NUM_THREADS=$th MOMWIRE_THREADS=$th OPENBLAS_NUM_THREADS=$th ~/sh-12/.venv/bin/python run.py $d.nec rot 0" 2>/tmp/sh12load)
    l=$(head -1 /tmp/sh12load)
    echo "{\"tree\": \"$tr\", \"th\": $th, \"rep\": $rep, \"load\": \"$l\", \"r\": ${line:-null}}" >> $out
  done
done; done; done
echo DONE >> $out
