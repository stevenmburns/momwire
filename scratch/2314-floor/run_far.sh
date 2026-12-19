#!/bin/bash
# momwire#2314 H (PLAN.md Amendment 4).
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 1 2 4; do
  echo "python far.py --part recip --s $s --out out/h_recip_$s.json > out/h_recip_$s.log 2>&1"
  echo "python far.py --part pair --s $s --out out/h_pair_$s.json > out/h_pair_$s.log 2>&1"
done | xargs -P 6 -d '\n' -I{} sh -c '{}'
echo FAR-DONE
