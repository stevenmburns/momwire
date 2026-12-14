#!/bin/bash
# momwire#2367: build the bs2 no-Python standalone (fat) from source tree $1 into $2.
set -e
SRC=$1; OUT=$2
cmake -G Ninja -S $SRC/standalone -B $OUT -DMW_EXE_BASIS=bspline_nec5 -DMW_EXE_NO_PYTHON=ON \
  -DMW_EXE_VARIANT=fat -DMW_OPENBLAS_LIB=$HOME/mw-2291-ob/libmwxp.a \
  -DMW_OPENBLAS_NUMPY_LIB=$HOME/mw-2291-ob/libmwnp.a > $OUT.cfg.log 2>&1
ninja -C $OUT -j 8 > $OUT.build.log 2>&1
ls -la $OUT/momwire-nec5-bs2-standalone
