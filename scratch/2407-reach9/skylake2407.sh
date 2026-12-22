#!/bin/bash
# momwire#2407 reach 9: exe-vs-Python timing of nec5-bs2 and nec42-bs2 with
# MOMWIRE_X_FEED_BREAK=1, on Skylake. Tell the PolarFire and Hermes-Lite2
# sessions before and after.
#
#   bash skylake2407.sh BUNDLE [OPENBLAS_DIR]
#
# BUNDLE: a git bundle of feat/2407-reach-9 (made on Rocketlake with
#   git -C ~/sh-19 bundle create ~/2407-reach9.bundle origin/main..feat/2407-reach-9
# and copied over). A FRESH clone every time (a copied tree measured the
# wrong code once). OPENBLAS_DIR: an existing libmwxp.a + libmwnp.a pair, or
# empty to build one with standalone/build_openblas.sh.
set -euo pipefail
BUNDLE=$(realpath "$1")
W=$HOME/mw-2407-reach9
OB=${2:-$W-ob}
rm -rf "$W"
git clone -q https://github.com/stevenmburns/momwire "$W"
cd "$W"
git fetch -q "$BUNDLE" feat/2407-reach-9:feat/2407-reach-9
git checkout -q feat/2407-reach-9
echo "HEAD $(git rev-parse HEAD)"
python3.12 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q "setuptools>=61.0" wheel pybind11
.venv/bin/pip install -q -e ".[test]" --no-build-isolation
make build PYTHON=.venv/bin/python
ls src/momwire/_accelerators_avx2*.so
[ -f "$OB/libmwxp.a" ] && [ -f "$OB/libmwnp.a" ] || standalone/build_openblas.sh "$OB"
GOMP=$(gcc -print-file-name=libgomp.a); SG=OFF; [ -f "$GOMP" ] && SG=ON
for spec in "bspline_nec5 nec5-bs2" "bspline_nec42 nec42-bs2"; do
  set -- $spec
  cmake -S standalone -B "build-$2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMW_EXE_NO_PYTHON=ON \
    -DMW_EXE_BASIS=$1 -DMW_EXE_VARIANT=avx2 -DMW_OPENBLAS_LIB="$OB/libmwxp.a" \
    -DMW_OPENBLAS_NUMPY_LIB="$OB/libmwnp.a" -DMW_EXE_STATIC_GOMP=$SG \
    -DPython3_EXECUTABLE="$W/.venv/bin/python" > "build-$2.cmake.log"
  cmake --build "build-$2" -j "$(nproc)" > "build-$2.log"
done
# the parity gates first: a time is believed only on a build that answers as its launcher
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MOMWIRE_RAZOR2P_STANDALONE_EXE=$W/build-nec5-bs2/momwire-nec5-bs2-standalone MOMWIRE_STANDALONE_BASIS=bs2 \
  .venv/bin/python -m pytest -q -p no:cacheprovider -n 0 tests/test_standalone_nopython.py -k feed_break
MOMWIRE_NEC42_STANDALONE_EXE=$W/build-nec42-bs2/momwire-nec42-bs2-standalone \
  .venv/bin/python -m pytest -q -p no:cacheprovider -n 0 tests/test_standalone_nec42.py -k feed_break
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS
P=scratch/2407-reach9
.venv/bin/python $P/perf2407.py --runs 5 --threads 1,4 \
  --nec5 build-nec5-bs2/momwire-nec5-bs2-standalone \
  --nec42 build-nec42-bs2/momwire-nec42-bs2-standalone \
  $P/decks/*.nec tests/data/feed_break_2407/yagi3.nec tests/data/feed_break_2407/sites_trap_tl_run.nec \
  | tee "$HOME/perf2407-skylake.log"
