#!/bin/bash
# momwire#2256: build the bs2 executable (RelWithDebInfo, symbols for perf)
# from SRC as VARIANT into ~/audit3x-build-TAG-VARIANT, 4 jobs.
#   build_exes.sh TAG SRC VARIANT
set -e
TAG=$1; SRC=$2; VAR=$3
export PATH=$HOME/mw-2238s2/.venv/bin:$HOME/.local/bin:$PATH
OB=~/p2229-ob
B=~/audit3x-build-$TAG-$VAR
cmake -S $SRC/standalone -B $B -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMW_EXE_NO_PYTHON=ON \
  -DMW_EXE_BASIS=bspline_nec5 -DMW_EXE_VARIANT=$VAR -DMW_OPENBLAS_LIB=$OB/libmwxp.a \
  -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a > $B.log 2>&1
cmake --build $B -j 3 >> $B.log 2>&1
ls -la $B/momwire-nec5-bs2-standalone
