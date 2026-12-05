#!/bin/bash
# momwire#2253: the bs2 NEC-5 executables (no Python), avx2 and sse2, from
# the sources as checked out: build_exes.sh TAG -> ~/danprof/build-exe-TAG-VARIANT
set -euo pipefail
cd ~/danprof
. .venv/bin/activate
OB=~/danprof-ob
for v in avx2 sse2; do
    B=~/danprof/build-exe-$1-$v
    cmake -S standalone -B $B -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DMW_EXE_NO_PYTHON=ON -DMW_EXE_BASIS=bspline_nec5 -DMW_EXE_VARIANT=$v \
        -DMW_OPENBLAS_LIB=$OB/libmwxp.a -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a > $B.log 2>&1
    cmake --build $B >> $B.log 2>&1
    ls -la $B/momwire-nec5-bs2-standalone
done
