#!/bin/bash
# Black-box NEC-4.2: deck in, printout out, a FRESH directory per deck.
# usage: run_nec42.sh DECKDIR...   (each DECKDIR holds model.nec)
EXE=$HOME/stevenmburns/bench-nec42/exe/nec42
for d in "$@"; do
  run="$d/nec42"; rm -rf "$run"; mkdir -p "$run"; cp "$d/model.nec" "$run/"
  ( cd "$run" && OMP_NUM_THREADS=4 flock -s ~/timing.lock "$EXE" model.nec model.out < /dev/null > stdout.txt 2>&1 )
  echo "$d rc=$?"
done
