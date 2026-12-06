#!/bin/bash
# gate.sh exe SIDE CORES   |  gate.sh py SIDE CORES
# results: ~/ft2256-work/gate/SIDE/... (base and head in separate trees)
set -u
export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
. ~/prof-2187/.venv/bin/activate
SIDE=$2; C=$3
case $SIDE in base) SRC=~/ft2256-build-basesrc;; head) SRC=~/prof-2187;; esac
G=~/ft2256-work/gate/$SIDE; mkdir -p $G
DECKS="$(ls ~/ft2256-decks/*.nec) $(ls ~/ft2256-decks/exegate/*.nec)"
T=~/ft2256-work/tools/g.py
case $1 in
exe)
  for v in sse2 avx2; do E=~/ft2256-build-$SIDE-Release-$v/momwire-nec5-bs2-standalone
    echo "exe $SIDE $v sha $(sha256sum $E | cut -c1-16)" >> $G/which.txt
    for t in 1 4 8; do for m in off on; do
      rm -rf $G/exe-$v-t$t/$m
      MOMWIRE_THREADS=$t taskset -c $C python $T $SRC run $G exe-$v-t$t $E $m $DECKS > $G/log-exe-$v-t$t-$m.txt 2>&1
      echo "exe $SIDE $v t$t $m rc=$? ok=$(grep -c "rc=0" $G/log-exe-$v-t$t-$m.txt) bad=$(grep -c "rc=[1-9]" $G/log-exe-$v-t$t-$m.txt)"
    done; done; done ;;
py)
  for v in sse2 avx2; do for t in 4 1 8; do for m in off on; do
      R=$G/py-$v-t$t
      PYTHONPATH=$SRC/src MOMWIRE_FORCE_VARIANT=$v OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=1 taskset -c $C \
        python -c "import momwire, momwire._accel as a; print(\"py $SIDE $v loaded\", momwire.__file__, getattr(a.acc, \"__file__\", a.acc))" >> $G/which.txt 2>&1
      rm -rf $R/python/$m
      PYTHONPATH=$SRC/src MOMWIRE_FORCE_VARIANT=$v OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=1 taskset -c $C \
        python $T $SRC py $R $m $DECKS > $G/log-py-$v-t$t-$m.txt 2>&1
      echo "py $SIDE $v t$t $m rc=$? ok=$(grep -c "rc=0" $G/log-py-$v-t$t-$m.txt) bad=$(grep -c "rc=[1-9]" $G/log-py-$v-t$t-$m.txt)"
  done; done; done ;;
esac
