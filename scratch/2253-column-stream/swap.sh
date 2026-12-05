#!/bin/bash
# swap.sh base|head: put that build's compiled extensions (~/danprof/.base_so
# or .head_so) in place, by rename, never by writing into a mapped file.
set -euo pipefail
cd ~/danprof
for f in ".$1_so"/*.so; do
    cp "$f" src/momwire/.swap_tmp
    mv src/momwire/.swap_tmp "src/momwire/$(basename "$f")"
done
