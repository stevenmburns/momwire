#!/bin/bash
# B14: run one build TAG of the nec5-bs2 exe (avx2, sse2) over /tmp/decksb14
# with #2237 exe_gate.py (printout + arrays), switch off.
set -uo pipefail
cd ~/b14
PY=~/b14/.venv/bin/python
G=scratch/2237-triple-memo/exe_gate.py
for v in avx2 sse2; do
  OMP_NUM_THREADS=${T:-8} $PY $G run ~/b14-gate $1-$v ~/b14-exe/$1/bspline_nec5-$v/momwire-nec5-bs2-standalone off /tmp/decksb14/*.nec
done
echo EXEGATE_RUN_DONE $1
