#!/bin/bash
# usage: gate.sh exe TAG   (TAG base|head)  -> ~/taper2256-work/gate/exe
#        gate.sh py TAG SRCROOT THREADS
set -u
W=~/taper2256-work
G=$W/gate
. ~/prof-2187/.venv/bin/activate
DECKS="$(ls $W/decks/*.nec) $(ls $W/decks/exegate/*.nec)"
GATE=~/prof-2187/scratch/2237-triple-memo/exe_gate.py
case $1 in
exe)
  for v in sse2 avx2; do
    for t in 1 4 8; do
      MOMWIRE_THREADS=$t taskset -c 0-5 python $GATE run $G/exe $2-$v-t$t ~/taper2256-build-$2-$v/momwire-nec5-bs2-standalone off $DECKS > $G/log-exe-$2-$v-t$t.txt 2>&1
      echo "exe $2 $v t$t rc=$? $(grep -c 'rc=0' $G/log-exe-$2-$v-t$t.txt) ok"
    done
  done ;;
py)
  # the Python route, one variant each; SRCROOT holds the momwire tree whose
  # src/ and scripts/core_split are used
  for v in sse2 avx2; do
    R=$G/py-$2-$v-t$4
    PYTHONPATH=$3/src MOMWIRE_FORCE_VARIANT=$v OMP_NUM_THREADS=$4 OPENBLAS_NUM_THREADS=1 taskset -c 0-5 \
      python - $R off $DECKS <<PY > $G/log-$(basename $R).txt 2>&1
import sys, runpy, momwire, momwire._accel as a
print("momwire from", momwire.__file__, flush=True)
sys.path.insert(0, "$3/scratch/2237-triple-memo")
import exe_gate
exe_gate.ROOT = __import__("pathlib").Path("$3")
exe_gate.cmd_py(sys.argv[1], sys.argv[2], sys.argv[3:])
PY
    echo "py $2 $v t$4 rc=$? $(grep -c 'rc=0' $G/log-$(basename $R).txt) ok; $(head -1 $G/log-$(basename $R).txt)"
  done ;;
esac
