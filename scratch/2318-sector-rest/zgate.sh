#!/bin/bash
# Usage: zgate2318.sh OUT TREE(b|c)
out=$1; tree=$2
cd ~/mw-2318c/scratch/2323-razor-sym
pp=""; [ "$tree" = c ] && pp=$HOME/mw-2318c/src
for d in ${DECKS:-r16 r32 r64 r16h r32h r64h}; do for c in ${CFGS:-rot partial}; do for ch in 1 0; do
  flock -s ~/timing.lock env PYTHONPATH=$pp MOMWIRE_THREADS=8 OMP_NUM_THREADS=8 ~/mw-2318b/.venv/bin/python ~/mw-2318c/scratch/zgate2318.py $d.nec $c $ch >> $out 2>> $out.err
done; done; done
echo DONE >> $out.err
