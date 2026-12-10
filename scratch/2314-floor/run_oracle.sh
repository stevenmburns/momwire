#!/bin/bash
# momwire#2314 Amendment 2: D0, O-pair, O-radial; 12 jobs at one thread.
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python gen_jobs.py | xargs -P 12 -d '\n' -I{} sh -c '{}'
echo ORACLE-DONE
