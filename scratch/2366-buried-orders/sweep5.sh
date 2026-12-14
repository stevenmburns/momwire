#!/bin/bash
# momwire#2366 sweep 5 (the chosen setting on more decks): every deck at every candidate setting, one process per deck.
cd "$(dirname "$0")/../.."
S=("today=128:0.1@32/1.5@16/2@8/4@4" "f8_105=128:0.1@32/1.05@8/4@4" "f8_1=128:0.1@32/1@8/4@4" "ref256=256:")
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2366-buried-orders/probe_orders.py \
  scratch/2366-buried-orders/sweep5/$name.jsonl "$deck" "${S[@]}" \
  > scratch/2366-buried-orders/sweep5/$name.log 2>&1
echo "$name exit $?"
