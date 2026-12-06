#!/bin/bash
# gatep.sh CORES V T M : the poison exe on one configuration -> gate/poison
set -u
export OPENBLAS_CORETYPE=Haswell
. ~/prof-2187/.venv/bin/activate
C=$1; v=$2; t=$3; m=$4
G=~/ft2256-work/gate/poison; mkdir -p $G
DECKS="$(ls ~/ft2256-decks/*.nec) $(ls ~/ft2256-decks/exegate/*.nec)"
E=~/ft2256-build-poison-Release-$v/momwire-nec5-bs2-standalone
rm -rf $G/exe-$v-t$t/$m
MOMWIRE_THREADS=$t taskset -c $C python ~/ft2256-work/tools/g.py ~/prof-2187 run $G exe-$v-t$t $E $m $DECKS > $G/log-exe-$v-t$t-$m.txt 2>&1
echo "poison $v t$t $m rc=$? ok=$(grep -c "rc=0" $G/log-exe-$v-t$t-$m.txt) bad=$(grep -c "rc=[1-9]" $G/log-exe-$v-t$t-$m.txt)"
