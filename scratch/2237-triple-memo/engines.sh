#!/bin/bash
# As run on Rocketlake: head in ~/mw-2237s6e, base 5583a58f in a worktree ~/mw-2237s6e-base
# sharing its compiled extensions, outputs under ~/s6e-rw.
# usage: engines.sh SRC OUT
src=$1; out=$2; PY=$HOME/mw-2237s6e/.venv/bin/python
cd $src
run() { env OMP_NUM_THREADS=4 PYTHONPATH=$src/src "$@" >> $out 2>> $out.err; echo "rc=$? $*" >> $out.rc; }
for eng in bs2 bs1 sinusoidal sg razor2p; do
  for deck in "radial 8" "radial 8 0.002" "stub 8"; do
    run $PY $HOME/s6e-rw/engines.py $eng $deck
  done
done
for deck in "radial 8" "radial 8 0.002" "stub 8"; do
  run MOMWIRE_CROSSING_FORCE_DENSE=1 $PY $HOME/s6e-rw/engines.py bs2 $deck
  run MOMWIRE_X_CROSS_TRIPLE_REUSE=1 $PY $HOME/s6e-rw/engines.py bs2 $deck
done
echo DONE >> $out.rc
