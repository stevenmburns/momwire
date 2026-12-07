#!/bin/bash
# build.sh TAG SRC VARIANT -> ~/se2256-build-TAG-bspline_nec5-VARIANT (Release, dynamic libgomp)
set -e
TAG=$1 SRC=$2 VAR=$3 OB=$HOME/danprof-ob
B=$HOME/se2256-build-$TAG-bspline_nec5-$VAR
cmake -S $SRC/standalone -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_NO_PYTHON=ON \
  -DMW_EXE_BASIS=bspline_nec5 -DMW_EXE_VARIANT=$VAR -DMW_OPENBLAS_LIB=$OB/libmwxp.a \
  -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a -DMW_EXE_STATIC_GOMP=OFF > $B.log 2>&1
nice -n 10 cmake --build $B -j 4 >> $B.log 2>&1
ls -la $B/momwire-nec5-bs2-standalone
