#!/bin/sh
# momwire#2289: paired base/branch fills on the 2238 measuring deck, one
# fresh process each, interleaved. Usage: time_pairs.sh <N> <fine> <pairs> <out.jsonl>
# BASE is the base worktree (default ~/mw-tables-base, at c96cc3fa), with its
# own venv and `make build`.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
BRANCH=$(cd "$HERE/../.." && pwd)
BASE=${BASE:-$HOME/mw-tables-base}
i=0
while [ "$i" -lt "$3" ]; do
    i=$((i + 1))
    for side in base branch; do
        if [ "$side" = base ]; then py="$BASE/.venv/bin/python"; else py="$BRANCH/.venv/bin/python"; fi
        line=$(cd /tmp && "$py" "$HERE/run.py" "$1" buried "$2")
        echo "{\"side\": \"$side\", \"pair\": $i, \"load1\": $(cut -d' ' -f1 /proc/loadavg), \"run\": $line}" >> "$4"
    done
done
