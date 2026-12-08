#!/bin/sh
# momwire#2289: paired fills on ONE build, a stage's Python reference (env
# $1=1, e.g. PLAN_PY) against its C++ route, interleaved, fresh processes.
# Usage: time_toggle.sh <ENVVAR> <N> <fine> <pairs> <out.jsonl>
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$(cd "$HERE/../.." && pwd)/.venv/bin/python
i=0
while [ "$i" -lt "$4" ]; do
    i=$((i + 1))
    for side in py cxx; do
        if [ "$side" = py ]; then v=1; else v=0; fi
        line=$(cd /tmp && env "$1=$v" "$PY" "$HERE/run.py" "$2" buried "$3")
        echo "{\"toggle\": \"$1\", \"side\": \"$side\", \"pair\": $i, \"load1\": $(cut -d' ' -f1 /proc/loadavg), \"run\": $line}" >> "$5"
    done
done
