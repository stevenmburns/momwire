#!/bin/bash
# build_exe.sh OUTDIR BASIS [SRC] : no-Python avx2 exe (study). VARIANT env: avx2 (default) or sse2
set -e
d=$1; B=$2; SRC=${3:-$HOME/mw-hca3}; OB=$HOME/mw-2291-ob; V=${VARIANT:-avx2}
cmake -S $SRC/standalone -B $d -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_NO_PYTHON=ON \
  -DMW_EXE_BASIS=$B -DMW_EXE_VARIANT=$V -DMW_OPENBLAS_LIB=$OB/libmwxp.a \
  -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a > $d.cfg.log 2>&1
CCACHE_DISABLE=1 nice cmake --build $d -j ${J:-6} > $d.build.log 2>&1
ls $d/momwire-* | grep -v "\.d$"
