#!/bin/bash
# Every momwire lane over every deck (NEC-4.2 printouts come from run_nec42.sh).
. ../../.venv/bin/activate
for d in runs/m2_* runs/m3_* runs/m4*; do
  rm -f $d/mw.jsonl
  for e in bs2 bs2seg bs2smooth sinusoidal; do
    OMP_NUM_THREADS=4 flock -s ~/timing.lock python run_mw.py $d $e >> $d/mw.jsonl 2>> $d/mw.err
  done
done
for d in runs/k5*; do
  ./run_launch.sh nec5 bs2 $d; ./run_launch.sh nec5 razor2p $d
done
echo ALLDONE
