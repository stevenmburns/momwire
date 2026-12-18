#!/bin/bash
# Run every deck in decks/ through licensed NEC-5 (black box) on Haswell.
# Usage: run_nec5.sh <decks dir> <outs dir>.  Each deck is copied to m.nec in
# a fresh directory and run as `nec5-ripplefix m.nec m.out`, OMP_NUM_THREADS=1,
# under a shared timing lock.
set -u
decks=$1
outs=$2
exe=$HOME/stevenmburns/bench-nec42/exe/nec5-ripplefix
mkdir -p "$outs"
for d in "$decks"/*.nec; do
  name=$(basename "$d" .nec)
  w=$(mktemp -d)
  cp "$d" "$w/m.nec"
  (cd "$w" && OMP_NUM_THREADS=1 flock -s "$HOME/timing.lock" "$exe" m.nec m.out >/dev/null 2>&1)
  cp "$w/m.out" "$outs/$name.out" 2>/dev/null || echo "no output: $name"
  rm -rf "$w"
done
