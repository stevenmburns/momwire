#!/bin/bash
# momwire#2314 v2 (re-cut on main, 2026-12-19): the gates and the census.
#
#   gates-v2.sh census   every lane with census_hook.py on, one census dir per lane
#                        (nightly and memgate too, which the gate pass skips)
#   gates-v2.sh gates    the same lanes with no hook, for the gate counts
#
# Each lane writes its own log and rc. Run from the clone root after
# `make build` and buildexes-2314.sh. Rocketlake: a lane holds the suite lock
# exclusively and the timing lock shared. MW2314_SKIP="lane ..." skips lanes;
# MW2314_EXE and MW2314_LOGS move the executables and the logs.
set -u
MODE=$1
ROOT=$(pwd)
E=${MW2314_EXE:-$HOME/sh-18-exe}
L=${MW2314_LOGS:-$HOME/sh-18-$MODE}
mkdir -p "$L"
git rev-parse HEAD > "$L/head"
PTH=$ROOT/.venv/lib/python3.12/site-packages/mw2314_census.pth
if [ "$MODE" = census ]; then
  echo "import sys; sys.path.insert(0, '$ROOT/scratch/2314-floor'); import census_hook" > "$PTH"
else
  rm -f "$PTH"
fi
run() {
  name=$1; shift
  case " ${MW2314_SKIP:-} " in *" $name "*) echo "$name skipped"; return;; esac
  if [ "$MODE" = census ]; then
    export MW2314_CENSUS=$L/census/$name
    mkdir -p "$MW2314_CENSUS"
  else
    unset MW2314_CENSUS
  fi
  flock -x ~/suite.lock flock -s ~/timing.lock "$@" > "$L/$name.log" 2>&1
  echo $? > "$L/$name.rc"
  echo "$name rc=$(cat "$L/$name.rc")"
}
PY=.venv/bin/python
run test make test
run integration make integration
run slow make slow
run crossgate make crossgate
if [ "$MODE" = census ]; then
  run nightly make nightly
  run memgate make memgate
fi
run goldens $PY scripts/golden_printouts.py --check
run stable $PY scripts/golden_printouts.py --corpus stable --check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run sa-razor2p env MOMWIRE_RAZOR2P_STANDALONE_EXE=$E/razor2p-avx2/momwire-nec5-razor2p-standalone \
  $PY -m pytest -q -n 0 -p no:cacheprovider tests/test_standalone_nopython.py tests/test_crossing_cheb_1173.py -rs
run sa-bs2 env MOMWIRE_RAZOR2P_STANDALONE_EXE=$E/bspline_nec5-avx2/momwire-nec5-bs2-standalone MOMWIRE_STANDALONE_BASIS=bs2 \
  $PY -m pytest -q -n 0 -p no:cacheprovider tests/test_standalone_nopython.py tests/test_crossing_cheb_bs2_1173.py -rs
run sa-nec42 env MOMWIRE_NEC42_STANDALONE_EXE=$E/bspline_nec42-avx2/momwire-nec42-bs2-standalone \
  $PY -m pytest -q -n 4 -p no:cacheprovider tests/test_standalone_nec42.py -rs
run exe-razor2p $PY scripts/core_split/exe_compare.py "$L/exe-razor2p.jsonl" --standalone \
  --exe $E/razor2p-avx2/momwire-nec5-razor2p-standalone --launcher .venv/bin/momwire-nec5-razor2p --workers 8 \
  tests/fixtures scripts/core_split/nx_decks
run exe-bs2 $PY scripts/core_split/exe_compare.py "$L/exe-bs2.jsonl" --standalone --basis bs2 \
  --exe $E/bspline_nec5-avx2/momwire-nec5-bs2-standalone --launcher .venv/bin/momwire-nec5-bs2 --workers 8 \
  tests/fixtures scripts/core_split/nx_decks scripts/core_split/bs2_stream_decks
rm -f "$PTH"
echo GATES-DONE
