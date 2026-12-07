#!/bin/bash
# B14 Python byte gate: exe_gate.py py (printout + arrays, switch off) on every
# deck in /tmp/decksb14, avx2 and sse2, into RESULTS/py-TAG-VARIANT.
#   pygate.sh RESULTS TAG
set -uo pipefail
cd ~/b14
PY=~/b14/.venv/bin/python
G=scratch/2237-triple-memo/exe_gate.py
R=$(realpath -m "$1")
for v in avx2 sse2; do
  MOMWIRE_FORCE_VARIANT=$v GATE_PY_TAG=py-$2-$v OMP_NUM_THREADS=${T:-8} $PY $G py "$R" off /tmp/decksb14/*.nec
done
echo PYGATE_DONE $2
