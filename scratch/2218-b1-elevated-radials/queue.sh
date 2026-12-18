#!/usr/bin/env bash
# Run a case list with $JOBS workers, each case its own process under
# `flock -s ~/timing.lock`. A case line is run_case.py's arguments, e.g.
#   --engine bs2-on --n 4 --m 1 --out results.jsonl
# Usage: JOBS=3 ./queue.sh cases.txt
set -u
here=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MOMWIRE_SOMM_CACHE_DIR=${MOMWIRE_SOMM_CACHE_DIR:-$here/.somm-cache}
cd "$here" || exit 1
grep -v '^#' "$1" | xargs -P "${JOBS:-3}" -L 1 \
  flock -s "$HOME/timing.lock" python run_case.py
