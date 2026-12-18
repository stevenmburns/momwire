#!/bin/bash
# run_oracle.sh DECKDIR OUTDIR: every deck once, licensed NEC-5 for n5_*,
# licensed NEC-4.2 for n42_*; each in a fresh directory, one thread.
set -u
EXE=~/stevenmburns/bench-nec42/exe
mkdir -p "$2"
for d in "$1"/*.nec; do
  b=$(basename "$d" .nec)
  [ -s "$2/$b.out" ] && continue
  w=$(mktemp -d)
  grep -v '^\s*$' "$d" > "$w/model.nec"
  case "$b" in
    n5_*) (cd "$w" && printf 'model.nec\nmodel.out\n' | OMP_NUM_THREADS=1 timeout 3600 "$EXE/nec5-ripplefix" > run.log 2>&1) ;;
    n42_*) (cd "$w" && OMP_NUM_THREADS=1 timeout 3600 "$EXE/nec42" model.nec model.out > run.log 2>&1) ;;
  esac
  cp "$w/model.out" "$2/$b.out" 2>/dev/null || echo "NO OUTPUT $b"
  rm -rf "$w"
done
echo done
