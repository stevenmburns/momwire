#!/bin/bash
# momwire#2366 sweep 4 (where the 32 rung can end): every deck at every candidate setting, one process per deck.
cd "$(dirname "$0")/../.."
S=("f8_1=128:0.1@32/1@8/4@4" "f8_10001=128:0.1@32/1.0001@8/4@4" "f8_105=128:0.1@32/1.05@8/4@4" "f8_11=128:0.1@32/1.1@8/4@4" "f8_12=128:0.1@32/1.2@8/4@4")
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2366-buried-orders/probe_orders.py \
  scratch/2366-buried-orders/sweep4/$name.jsonl "$deck" "${S[@]}" \
  > scratch/2366-buried-orders/sweep4/$name.log 2>&1
echo "$name exit $?"
