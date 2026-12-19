#!/bin/bash
# momwire#2314 Amendment 3: F and the extra O-pair rungs.
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python gen_jobs3.py | xargs -P 6 -d '\n' -I{} sh -c '{}'
echo ORACLE3-DONE
