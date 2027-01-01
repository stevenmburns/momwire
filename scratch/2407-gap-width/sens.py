# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""How far the drawn gap's Z moves with its width: |Z(g) - Z(2)|/|Z(2)| %."""

import csv
import glob
import numpy as np

R = {}
for f in glob.glob("ref*_*.csv"):
    for r in csv.DictReader(open(f)):
        R[r["case"], float(r["a"]), int(float(r["g_over_a"]))] = 1 / complex(
            float(r["G"]), float(r["B"])
        )
C = {
    "ordinary": ("dipole", "offcentre", "loop", "monopole", "sommerfeld"),
    "high-Z": ("fullwave", "endfed", "halfloop", "fullmono"),
    "buried": ("buried", "buried7"),
}
print(
    "g/a from 2 to:      1            5            10        and 1 -> 5   (median/worst)"
)
for n, cs in C.items():
    for lab, rr in (
        ("a <= lambda/5000", (2e-5, 2e-4)),
        ("a = lambda/1000", (1e-3,)),
        ("a = lambda/333", (3e-3,)),
        ("a = lambda/100", (1e-2,)),
    ):
        o = []
        for p, q in ((2, 1), (2, 5), (2, 10), (1, 5)):
            v = [
                100 * abs(R[c, a, q] - R[c, a, p]) / abs(R[c, a, p])
                for c in cs
                for a in rr
                if (c, a, q) in R and (c, a, p) in R and c != "buried7"
            ]
            o.append(f"{np.median(v):5.2f}/{max(v):5.1f}")
        print(f"{n:9s} {lab:17s}" + "  ".join(o))
