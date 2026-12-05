"""Gate 1: head vs base, buried-fill Z by sha1 and np.array_equal, per deck/mode."""

import json
import sys
import numpy as np

H, B = sys.argv[1], sys.argv[2]


def load(d):
    return {r["tag"]: r for r in map(json.loads, open(f"{d}/results.jsonl"))}


h, b = load(H), load(B)
bad = 0
for tag in b:
    zh, zb = np.load(f"{H}/{tag}.npy"), np.load(f"{B}/{tag}.npy")
    eq = (
        zh.dtype == zb.dtype
        and zh.shape == zb.shape
        and np.array_equal(zh, zb)
        and zh.tobytes() == zb.tobytes()
    )
    same_sha = h[tag]["Zsha"] == b[tag]["Zsha"]
    same_zin = h[tag]["zin"] == b[tag]["zin"]
    ok = eq and same_sha and same_zin
    bad += not ok
    print(
        f"{tag:28s} sha {'SAME' if same_sha else 'DIFF'}  array_equal {eq}  zin {'SAME' if same_zin else 'DIFF'}  fill {b[tag]['fill_s']:7.2f} -> {h[tag]['fill_s']:7.2f}  routes_keyed={h[tag]['routes'].get('keyed_main_splits', 0)}/{h[tag]['routes'].get('keyed_declined', 0)}"
    )
print("decks", len(b), "BAD", bad)
