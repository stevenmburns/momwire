#!/bin/bash
# usage: buildexes.sh SRC_ROOT OUT_ROOT [basis...]
set -u
SRC=$1; OUT=$2; shift 2
BASES=${*:-razor2p bspline_nec5 bspline_nec42 sin42}
OB=$HOME/mw-2291-ob
rc=0
for basis in $BASES; do
  for v in avx2; do
    B=$OUT/$basis-$v
    mkdir -p "$B"
    cmake -S "$SRC/standalone" -B "$B" -G Ninja -DMW_EXE_NO_PYTHON=ON -DMW_EXE_BASIS=$basis -DMW_EXE_VARIANT=$v \
      -DMW_OPENBLAS_LIB=$OB/libmwxp.a -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a -DMW_EXE_STATIC_GOMP=ON \
      -DPython3_EXECUTABLE=/usr/bin/python3.12 > "$B.cfg.log" 2>&1 && cmake --build "$B" -j 8 > "$B.build.log" 2>&1
    s=$?; echo "$basis-$v exit=$s"; [ $s -ne 0 ] && rc=1
  done
done
echo ALLDONE rc=$rc
