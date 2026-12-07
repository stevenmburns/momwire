"""Summarise rem_study.py output: compression, counts, on/off ratio."""

import json
import sys

for line in sys.stdin:
    try:
        d = json.loads(line)
    except ValueError:
        print(line.rstrip())
        continue
    p, o = d["plan"], d["orders"]
    P = sum(o.values())
    n = int(round(P**0.5))
    U = n * (n + 1) // 2
    q = int(max(o, key=o.get))
    name, on, off = d["deck"], d["on_ms"], d["off_ms"]
    if p.get("declined"):
        print(
            f"{name:10s} n {n:4d} q {q} declined           on {on:7.2f} off {off:7.2f} ratio {on / off:.3f}"
        )
        continue
    C, S = p["classes"], p["near_pairs"]
    print(
        f"{name:10s} n {n:4d} q {q} comp {U / C:6.3f} Cs {C - S:6d} S {S:5d} U {U:6d} on {on:7.2f} off {off:7.2f} ratio {on / off:.3f}"
    )
