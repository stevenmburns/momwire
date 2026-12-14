#!/bin/bash
# momwire#2366 sweep 3 (round two, around f8): every deck at every candidate setting, one process per deck.
cd "$(dirname "$0")/../.."
S=("f8_125=128:0.1@32/1.25@8/4@4" "f8_14=128:0.1@32/1.4@8/4@4" "m24f8=128:0.1@24/1.5@8/4@4" "m24=128:0.1@24/1.5@16/2@8/4@4" "b96f8=96:0.1@32/1.5@8/4@4" "f8r35=128:0.1@32/1.5@8/3.5@4" "f8n05=128:0.05@32/1.5@8/4@4")
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2366-buried-orders/probe_orders.py \
  scratch/2366-buried-orders/sweep3/$name.jsonl "$deck" "${S[@]}" \
  > scratch/2366-buried-orders/sweep3/$name.log 2>&1
echo "$name exit $?"
