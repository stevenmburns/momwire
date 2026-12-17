#!/bin/bash
# build the no-Python bs2 exe (avx2) of a tree: exe_build.sh SRC_ROOT BUILD_DIR
set -e
flock -s ~/timing.lock cmake -S $1/standalone -B $2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_BASIS=bspline_nec5 \
  -DMW_EXE_NO_PYTHON=ON -DMW_EXE_VARIANT=avx2 -DMW_OPENBLAS_LIB=$HOME/danprof-ob/libmwxp.a \
  -DMW_OPENBLAS_NUMPY_LIB=$HOME/danprof-ob/libmwnp.a -DPython3_EXECUTABLE=$HOME/sh-12/.venv/bin/python
flock -s ~/timing.lock ninja -C $2 -j 4
