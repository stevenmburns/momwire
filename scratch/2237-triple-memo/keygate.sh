#!/bin/bash
# As run on Rocketlake: head ~/mw-2237s6e, base 45cfbe28 in ~/mw-2237s6e-base2.
# usage: keygate.sh SRC OUT MODE...  (MODE: on on_py off)
src=$1; out=$2; shift 2
PY=$HOME/mw-2237s6e/.venv/bin/python
cd $src
while read -r kind N rest; do
  for mode in "$@"; do
    case $mode in
      on) envs="MOMWIRE_X_CROSS_TRIPLE_REUSE=1";;
      on_py) envs="MOMWIRE_X_CROSS_TRIPLE_REUSE=1 S6_KNOBS=_TRIPLE_KEYS_ACCEL=0";;
      off) envs="MOMWIRE_X_CROSS_TRIPLE_REUSE=0";;
    esac
    env OMP_NUM_THREADS=4 PYTHONPATH=$src/src $envs $PY $HOME/s6e-rw/keygate.py $kind $N $rest | sed "s/^{/{\"mode\": \"$mode\", /" >> $out 2>> $out.err
    echo "$kind $N $rest $mode rc=${PIPESTATUS[0]}" >> $out.rc
  done
done < $HOME/mw-2237s6e/scratch/2237-triple-memo/decks.txt
echo DONE >> $out.rc
