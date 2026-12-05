"""Gate 1 by hash: head against base, the buried fill's Z sha1 (dtype,
shape and bytes) and Zin's repr, per run of two matrix.sh result dirs."""

import json
import sys

H, B = sys.argv[1], sys.argv[2]


def load(d):
    return {
        r["tag"]: r
        for r in map(
            json.loads, (x for x in open(f"{d}/results.jsonl") if x.startswith("{"))
        )
        if "tag" in r
    }


h, b = load(H), load(B)
bad = 0
for tag in b:
    ok = h[tag]["Zsha"] == b[tag]["Zsha"] and h[tag]["zin"] == b[tag]["zin"]
    bad += not ok
    print(f"{tag:28s} {'SAME' if ok else 'DIFF'}  snap {h[tag].get('snap')}")
print("runs", len(b), "BAD", bad)
