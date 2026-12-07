#!/bin/bash
# Gate 1 on the nec_portal corpus: base and branch, the switch off; and the
# branch with the switch on. BASE is a worktree of the base commit with the
# branch build's .so files copied in (no C++ changed on this branch).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../../.venv/bin/python}
BASE=${BASE:?worktree of the base commit}
OUT=${OUT:-$HERE/corpus}
mkdir -p "$OUT"
export OMP_NUM_THREADS=8
for basis in bs2 sinusoidal; do
  for mode in dense rot; do
    (cd /tmp && PYTHONPATH=$BASE/src "$PY" "$HERE/probe_corpus.py" $mode $basis > "$OUT/base_${mode}_$basis.jsonl")
    (cd /tmp && "$PY" "$HERE/probe_corpus.py" $mode $basis > "$OUT/branch_${mode}_$basis.jsonl")
  done
  (cd /tmp && "$PY" "$HERE/probe_corpus.py" partial $basis > "$OUT/branch_partial_$basis.jsonl")
done
