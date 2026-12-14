#!/bin/bash
# momwire#2367: fx_slant_base_source's base-order convergence, touching image pairs off vs graded.
cd "$(dirname "$0")/../.."
O=scratch/2367-touching-image/conv1
mkdir -p $O
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
S=("b16=16:1.05@8/4@4" "b32=32:1.05@8/4@4" "b64=64:0.1@32/1.05@8/4@4" "today=128:0.1@32/1.05@8/4@4" "ref256=256:" "ref384=384:")
for mode in off buried; do
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2367-touching-image/probe_touch.py $mode $O/$name.jsonl "$deck" "${S[@]}" >> $O/$name.log 2>&1
done
echo "$name exit $?"
