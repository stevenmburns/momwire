#!/bin/bash
# The SHIPPED launchers, the seam a user runs (EZNEC protocol: cwd = run dir,
# two cwd-relative paths). Seam check for run_mw.py and the NEC-5-dialect lane.
# usage: run_launch.sh nec42|nec5 BASIS DECKDIR...
dialect=$1; basis=$2; shift 2
BIN=$HOME/hw-2220/.venv/bin
for d in "$@"; do
  if [ "$dialect" = nec42 ]; then src=model.nec; run=$d/launch_$basis; exe=$BIN/momwire-nec42-$basis
  else src=model5.nec; run=$d/launch5_$basis; exe=$BIN/momwire-nec5-$basis; fi
  rm -rf "$run"; mkdir -p "$run"; cp "$d/$src" "$run/model.nec"
  ( cd "$run" && OMP_NUM_THREADS=4 flock -s ~/timing.lock "$exe" model.nec model.out < /dev/null > stdout.txt 2>&1 )
  echo "$d $basis rc=$?"
done
