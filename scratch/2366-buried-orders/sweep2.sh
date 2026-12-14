#!/bin/bash
# momwire#2366 sweep 1: every deck at every candidate setting, one process per deck.
cd "$(dirname "$0")/../.."
S=("ref256=256:" "ref384=384:")
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2366-buried-orders/probe_orders.py \
  scratch/2366-buried-orders/sweep2/$name.jsonl "$deck" "${S[@]}" \
  > scratch/2366-buried-orders/sweep2/$name.log 2>&1
echo "$name exit $?"
