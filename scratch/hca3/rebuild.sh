#!/bin/bash
# rebuild.sh (hca3, after the rebase onto 502d85f8): make build, then the 8 exes.
# Study exes from ~/mw-hca3 (rebased); shipped exes from shipsrc/ = git archive 502d85f8.
cd ~/mw-hca3 && make build > scratch/hca3/makebuild.log 2>&1 || { echo MAKEFAIL; exit 1; }
cd scratch/hca3; S=$PWD/shipsrc
O=${OUT:-bin}; mkdir -p $O
b() { # BUILDDIR BASIS SRC VARIANT BINNAME
  VARIANT=$4 ./build_exe.sh $1 $2 $3 > $1.txt 2>&1 || { echo "EXEFAIL $1"; exit 1; }
  cp $(ls $1/momwire-*-standalone) $O/$5 && rm -rf $1 && echo "built $5"; }
b exe-rz       razor2p      ~/mw-hca3 avx2 rz-v2
b exe-bs2      bspline_nec5 ~/mw-hca3 avx2 bs2-v2
b exe-rz-sse2  razor2p      ~/mw-hca3 sse2 rz-v2-sse2
b exe-bs2-sse2 bspline_nec5 ~/mw-hca3 sse2 bs2-v2-sse2
b exe-ship-rz       razor2p      $S avx2 rz-ship
b exe-ship-bs2      bspline_nec5 $S avx2 bs2-ship
b exe-ship-rz-sse2  razor2p      $S sse2 rz-ship-sse2
b exe-ship-bs2-sse2 bspline_nec5 $S sse2 bs2-ship-sse2
echo REBUILDDONE
