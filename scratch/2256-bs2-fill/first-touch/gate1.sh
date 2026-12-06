#!/bin/bash
# gate1.sh SIDE CORES V T M : one exe gate configuration (as gate.sh exe)
set -u
export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
. ~/prof-2187/.venv/bin/activate
SIDE=$1; C=$2; v=$3; t=$4; m=$5
case $SIDE in base) SRC=~/ft2256-build-basesrc;; head) SRC=~/prof-2187;; esac
G=~/ft2256-work/gate/$SIDE
DECKS="$(ls ~/ft2256-decks/*.nec) $(ls ~/ft2256-decks/exegate/*.nec)"
E=~/ft2256-build-$SIDE-Release-$v/momwire-nec5-bs2-standalone
echo "exe $SIDE $v sha $(sha256sum $E | cut -c1-16)" >> $G/which.txt
rm -rf $G/exe-$v-t$t/$m
MOMWIRE_THREADS=$t taskset -c $C python ~/ft2256-work/tools/g.py $SRC run $G exe-$v-t$t $E $m $DECKS > $G/log-exe-$v-t$t-$m.txt 2>&1
echo "exe $SIDE $v t$t $m rc=$? ok=$(grep -c "rc=0" $G/log-exe-$v-t$t-$m.txt) bad=$(grep -c "rc=[1-9]" $G/log-exe-$v-t$t-$m.txt)"
