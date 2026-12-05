"""Split flag-on drift into the key's own and the route flips'.
usage: decompose.py BASE HEAD DENSE"""

import json
import sys
import numpy as np

base, head, dense = sys.argv[1:4]


def load(d):
    out = {}
    for line in open(f"{d}/results.jsonl"):
        if line.startswith("{"):
            r = json.loads(line)
            out[r["tag"]] = (d, r)
    return out


R = {
    **load(base),
    **{("H:" + k): v for k, v in load(head).items()},
    **{("D:" + k): v for k, v in load(dense).items()},
}


def drift(a, b):
    if a not in R or b not in R:
        return "      -        "
    (da, ra), (db, rb) = R[a], R[b]
    ta, tb = a.split(":")[-1], b.split(":")[-1]
    A, B = np.load(f"{da}/{ta}.npy"), np.load(f"{db}/{tb}.npy")
    za, zb = complex(ra["zin"][0]), complex(rb["zin"][0])
    return "%.1e %.1e" % (
        float(np.max(np.abs(A - B)) / np.max(np.abs(B))),
        abs(za - zb) / abs(zb),
    )


decks = sorted(
    k[2 : -len("_default")] for k in R if k.startswith("H:") and k.endswith("_default")
)
print(
    f"{'deck':22s} {'key only':16s} {'route flips':16s} {'on~nosheet':16s} {'split~dense':16s} {'on~dense':16s} {'on~default':16s}"
)
for d in decks:
    print(
        f"{d:22s} {drift('H:' + d + '_on_route0', d + '_nosheet')} {drift('H:' + d + '_on_nosheet', 'H:' + d + '_on_route0')} "
        f"{drift('H:' + d + '_on_nosheet', d + '_nosheet')} {drift(d + '_nosheet', 'D:' + d + '_dense')} "
        f"{drift('H:' + d + '_on', 'D:' + d + '_dense')} {drift('H:' + d + '_on', d + '_default')}"
    )
