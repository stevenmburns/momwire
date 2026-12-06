#!/bin/bash
# shimrun.sh EXE DECK OUT [extra env...]: one run with the region shim, 4 threads
EXE=$1 DECK=$2 OUT=$(realpath -m $3); shift 3
t=$(mktemp -d /tmp/bal-mwrt-XXXX); cp $DECK $t/d.nec
(cd $t && env "$@" OPENBLAS_CORETYPE=Haswell GOMP_SPINCOUNT=30000 OMP_NUM_THREADS=4 MOMWIRE_THREADS=4 MOMWIRE_SOMM_CACHE=0 MOMWIRE_TIMES=1 BAL_OUT=$OUT.raw LD_PRELOAD=$HOME/bal2256-tools/ompshim.so ${TS:-taskset -c 0-3} $EXE d.nec d.out > /dev/null 2> $OUT.err)
echo rc=$? >> $OUT.err
rm -rf $t
