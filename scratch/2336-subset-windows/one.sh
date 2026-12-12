#!/bin/bash
# one.sh LABEL DECK CFG THREADS : one timed run, called under flock -x.
# Exits 3 (not started) when the 1-min load is not below 0.5.
label=$1; d=$2; c=$3; th=$4
cd "$(dirname "$0")"
out=$PWD/t_$label.jsonl
PY=$HOME/mw-2336/.venv/bin/python; SPY=$HOME/mw-audit/.venv/bin/py-spy
D=$HOME/mw-audit/scratch/audit-scaling/decks
load=$(cut -d" " -f1 /proc/loadavg)
awk "BEGIN{exit !($load < 0.5)}" || exit 3
echo "$(date -Is) start $(cat /proc/loadavg) $d:$c:$th" >> "$out.log"
export MOMWIRE_SOMM_CACHE=0 MOMWIRE_THREADS=$th OMP_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th MKL_NUM_THREADS=$th
mkdir -p prof
if [ "$th" = 1 ]; then
  timeout 2400 systemd-run --user --scope -q -p MemoryMax=16G \
    "$SPY" record --native -r 100 --format raw -o "prof/$label.$d.$c.txt" -- \
    "$PY" run1.py "$D/$d.nec" bs2 "$c" >> "$out" 2>> "$out.err"
else
  timeout 2400 systemd-run --user --scope -q -p MemoryMax=16G \
    "$PY" run1.py "$D/$d.nec" bs2 "$c" >> "$out" 2>> "$out.err"
fi
echo "$(date -Is) end rc=$? $(cat /proc/loadavg)" >> "$out.log"
exit 0
