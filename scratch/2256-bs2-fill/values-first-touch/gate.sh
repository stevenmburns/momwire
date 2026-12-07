set -u
cd ~/rv2256; P=.venv/bin/python; OB=${MW_OPENBLAS_DIR:?set to the static OpenBLAS build dir}
GOMP=$(gcc -print-file-name=libgomp.a); SG=OFF; [ -f "$GOMP" ] && SG=ON
for v in sse2 avx2; do
  B=~/rvmine-$v
  cmake -S standalone -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_NO_PYTHON=ON -DMW_EXE_BASIS=bspline_nec5 -DMW_EXE_VARIANT=$v -DMW_OPENBLAS_LIB=$OB/libmwxp.a -DMW_OPENBLAS_NUMPY_LIB=$OB/libmwnp.a -DMW_EXE_STATIC_GOMP=$SG > $B.cfg.log 2>&1; echo cfg-$v=$?
  nice cmake --build $B -j 8 > $B.build.log 2>&1; echo build-$v=$?
done
G=scratch/2256-bs2-fill/balance/bgate.py
DK=$(sed "s,^,$HOME/rv2256/," scratch/2256-bs2-fill/reuse-values/decks.txt)
R=~/rvmine-gate; mkdir -p $R
for v in sse2 avx2; do for t in 4 8; do
  $P $G exe $R/base-$v-t$t ~/rv2256-build-base-bspline_nec5-$v/momwire-nec5-bs2-standalone $t on $DK > /dev/null 2>&1
  $P $G exe $R/head-$v-t$t ~/rvmine-$v/momwire-nec5-bs2-standalone $t on $DK > /dev/null 2>&1
  $P $G cmp $R/base-$v-t$t $R/head-$v-t$t > $R/cmp-$v-t$t.txt 2>&1; echo "CMP $v t$t rc=$? $(tail -1 $R/cmp-$v-t$t.txt | cut -c1-150)"
done; done
$P -m pytest -n 8 -q -p no:cacheprovider tests/ -m "not slow and not memgate and not integration" > $R/full.log 2>&1; echo full=$?; tail -1 $R/full.log
