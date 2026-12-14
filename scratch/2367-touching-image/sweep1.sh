#!/bin/bash
# momwire#2367 sweep 1: every #2366 deck, touching image pairs left out (off) vs graded (buried),
# at today's order and the candidate lower bases, with q = 256 / 384 references in both modes.
cd "$(dirname "$0")/../.."
O=scratch/2367-touching-image/sweep1
mkdir -p $O
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
S=("today=128:0.1@32/1.05@8/4@4" "b64=64:0.1@32/1.05@8/4@4" "b32=32:1.05@8/4@4" "b16=16:1.05@8/4@4" "b8=8:4@4" "ref256=256:" "ref384=384:")
rm -f $O/$name.jsonl $O/$name.log
for mode in off buried; do
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2367-touching-image/probe_touch.py $mode $O/$name.jsonl "$deck" "${S[@]}" >> $O/$name.log 2>&1
  rc=$?
done
echo "$name exit $rc"
