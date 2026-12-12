#!/bin/bash
# cap.sh MODE DIR OUT : zcap over the bit-identity deck set, 8 threads.
mode=$1; dir=$2; out=$3
D=$HOME/mw-audit/scratch/audit-scaling/decks
cd "$(dirname "$0")"
export MOMWIRE_SOMM_CACHE=0 MOMWIRE_THREADS=${TH:-8} OMP_NUM_THREADS=${TH:-8} OPENBLAS_NUM_THREADS=${TH:-8}
: > "$out"
for d in buried016 buried032 buried064 buried128 hat016 hat032 hat064 hat128 elev016 elev032 elev064 elev128; do
  for c in dense rot partial; do
    flock -s ~/timing.lock systemd-run --user --scope -q -p MemoryMax=16G \
      ../../.venv/bin/python zcap.py $D/$d.nec $c $mode $dir >> "$out" 2>> "$out.err"
    echo "rc=$? $d $c" >> "$out.err"
  done
done
