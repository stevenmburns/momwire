"""Summarise timing.sh logs: median wall before / after per (deck, basis),
the median of the per-rep paired ratios, and |dZ|/|Z|."""

import json
import statistics as st
import sys
from collections import defaultdict

runs = defaultdict(lambda: defaultdict(dict))
for path in sys.argv[1:]:
    for line in open(path):
        head, _, js = line.partition(" {")
        if not js:
            continue
        deck, basis, rep, side = head.split()[:4]
        runs[(deck, basis)][rep][side] = json.loads("{" + js)
print(
    "| deck | basis | reps | before median s | after median s | paired after/before (median, min-max) | max abs(dZ)/abs(Z) |"
)
print("|---|---|---|---|---|---|---|")
for (deck, basis), reps in runs.items():
    pairs = [r for r in reps.values() if "before" in r and "after" in r]
    b = [r["before"]["wall"] for r in pairs]
    a = [r["after"]["wall"] for r in pairs]
    ratio = [x / y for x, y in zip(a, b)]
    za = pairs[0]["after"]["z"]
    zb = pairs[0]["before"]["z"]
    dz = max(abs(complex(*p) - complex(*q)) / abs(complex(*q)) for p, q in zip(za, zb))
    print(
        f"| {deck} | {basis} | {len(pairs)} | {st.median(b):.3f} | {st.median(a):.3f} | "
        f"{st.median(ratio):.3f} ({min(ratio):.2f}-{max(ratio):.2f}) | {dz:.1e} |"
    )
