#!/bin/bash
cd ~/sh-20/scratch/2215-row0
: > val.jsonl
cat val_cells.txt | xargs -P 6 -L 1 bash -c "flock -s ~/timing.lock ../../.venv/bin/python val.py \$0 \$1 \$2 \$3 \$4 >> val.jsonl 2>> val.err"
echo VAL-DONE >> val.jsonl
