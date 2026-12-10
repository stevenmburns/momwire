#!/bin/bash
# momwire#2314 gates, each to its own log and rc; census hook on throughout.
set -u
cd ~/mw-2314
export MW2314_CENSUS=/tmp/c2314
mkdir -p $MW2314_CENSUS
L=~/mw-2314-gate
E=~/mw-2314-exe
run() { name=$1; shift; "$@" > $L-$name.log 2>&1; echo $? > $L-$name.rc; echo "$name rc=$(cat $L-$name.rc)"; }
git rev-parse HEAD > $L.head
run test make test
run integration make integration
run slow make slow
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run sa-razor2p env MOMWIRE_RAZOR2P_STANDALONE_EXE=$E/razor2p-avx2/momwire-nec5-razor2p-standalone \
  .venv/bin/python -m pytest -q -n 0 -p no:cacheprovider tests/test_standalone_nopython.py tests/test_crossing_cheb_1173.py -rs
run sa-bs2 env MOMWIRE_RAZOR2P_STANDALONE_EXE=$E/bspline_nec5-avx2/momwire-nec5-bs2-standalone MOMWIRE_STANDALONE_BASIS=bs2 \
  .venv/bin/python -m pytest -q -n 0 -p no:cacheprovider tests/test_standalone_nopython.py tests/test_crossing_cheb_bs2_1173.py -rs
run sa-nec42 env MOMWIRE_NEC42_STANDALONE_EXE=$E/bspline_nec42-avx2/momwire-nec42-bs2-standalone \
  .venv/bin/python -m pytest -q -n 4 -p no:cacheprovider tests/test_standalone_nec42.py -rs
run exe-razor2p .venv/bin/python scripts/core_split/exe_compare.py /tmp/exe-2314-razor.jsonl --standalone \
  --exe $E/razor2p-avx2/momwire-nec5-razor2p-standalone --launcher .venv/bin/momwire-nec5-razor2p --workers 8 \
  tests/fixtures scripts/core_split/nx_decks
run exe-bs2 .venv/bin/python scripts/core_split/exe_compare.py /tmp/exe-2314-bs2.jsonl --standalone --basis bs2 \
  --exe $E/bspline_nec5-avx2/momwire-nec5-bs2-standalone --launcher .venv/bin/momwire-nec5-bs2 --workers 8 \
  tests/fixtures scripts/core_split/nx_decks scripts/core_split/bs2_stream_decks
echo GATES-DONE
