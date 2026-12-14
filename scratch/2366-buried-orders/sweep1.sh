#!/bin/bash
# momwire#2366 sweep 1: every deck at every candidate setting, one process per deck.
# Decks: decklist*.txt. The ak_* rows are antennaknobs catalog exports (MIT,
# github.com/stevenmburns/antennaknobs), not kept here; every other deck is
# invented and lives in decks/.
cd "$(dirname "$0")/../.."
S=(
 "today=128:0.1@32/1.5@16/2@8/4@4"
 "b64=64:0.1@32/1.5@16/2@8/4@4"
 "b32=32:0.1@32/1.5@16/2@8/4@4"
 "b16=16:0.1@32/1.5@16/2@8/4@4"
 "b8=8:0.1@32/1.5@16/2@8/4@4"
 "n02=128:0.02@32/1.5@16/2@8/4@4"
 "m16=128:0.1@16/2@8/4@4"
 "m8=128:0.1@8/4@4"
 "m16from1=128:0.1@32/1@16/2@8/4@4"
 "f8=128:0.1@32/1.5@8/4@4"
 "m16f8=128:0.1@16/1.5@8/4@4"
 "r4at3=128:0.1@32/1.5@16/2@8/3@4"
 "r4at2=128:0.1@32/1.5@16/2@4"
 "b64m16=64:0.1@16/2@8/4@4"
 "ref128=128:"
 "ref256=256:"
)
deck=$1
name=$(basename "$deck" .nec); name=${name/py:/py_}
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MOMWIRE_THREADS=1 \
  .venv/bin/python scratch/2366-buried-orders/probe_orders.py \
  scratch/2366-buried-orders/sweep1/$name.jsonl "$deck" "${S[@]}" \
  > scratch/2366-buried-orders/sweep1/$name.log 2>&1
echo "$name exit $?"
