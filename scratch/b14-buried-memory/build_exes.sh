#!/bin/bash
# B14: the no-Python bs2 executables (nec5-bs2, nec42-bs2), avx2 and sse2, from
# the tree as checked out:   build_exes.sh TAG  ->  ~/b14-exe/TAG/<basis>-<variant>/
# Recipe as ~/b13work/build_exes.sh on Rocketlake (OpenBLAS from
# standalone/build_openblas.sh, static libgomp when available).
set -euo pipefail
TREE=~/b14 OB=$HOME/p2229-ob OUT=$HOME/b14-exe/$1
export PATH=$TREE/.venv/bin:$PATH
mkdir -p "$OUT"
GOMP=$(gcc -print-file-name=libgomp.a); STATIC_GOMP=OFF; [ -f "$GOMP" ] && STATIC_GOMP=ON
for basis in ${BASES:-bspline_nec5 bspline_nec42}; do
  for v in ${VARIANTS:-avx2 sse2}; do
    B="$OUT/build-$basis-$v"
    cmake -S "$TREE/standalone" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_NO_PYTHON=ON \
      -DMW_EXE_BASIS=$basis -DMW_EXE_VARIANT=$v -DMW_OPENBLAS_LIB="$OB/libmwxp.a" \
      -DMW_OPENBLAS_NUMPY_LIB="$OB/libmwnp.a" -DMW_EXE_STATIC_GOMP=$STATIC_GOMP > "$OUT/cmake-$basis-$v.log" 2>&1
    nice -n 10 cmake --build "$B" -j ${J:-6} > "$OUT/build-$basis-$v.log" 2>&1
    mkdir -p "$OUT/$basis-$v"
    find "$B" -maxdepth 1 -type f -perm -u+x -name "momwire-*" -exec cp {} "$OUT/$basis-$v/" \;
  done
done
ls -R "$OUT" | grep momwire-
echo BUILT $OUT
