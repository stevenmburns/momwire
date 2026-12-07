"""Fit the remainders served cost, in the declined fills unordered-pair
units: on = rho * Cs + W + c * P (W the unordered pairs the walk still
forms, (S + n) / 2), with the per-unordered-pair cost a = off / U per deck."""

import json
import sys

import numpy as np

rows, ys, names = [], [], []
for line in open(sys.argv[1]):
    d = json.loads(line)
    p = d["plan"]
    if p.get("declined"):
        continue
    P = sum(d["orders"].values())
    n = int(round(P**0.5))
    U = n * (n + 1) // 2
    a = d["off_ms"] / U
    Cs = p["classes"] - p["near_pairs"]
    W = (p["near_pairs"] + n) / 2
    rows.append([Cs, P])
    ys.append(d["on_ms"] / a - W)
    names.append((d["deck"], U, Cs, W, P, d["on_ms"] / d["off_ms"]))
A, y = np.array(rows, float), np.array(ys)
(rho, c), *_ = np.linalg.lstsq(A, y, rcond=None)
print(
    f"rho {rho:.3f} (a class representative, in walked unordered pairs), c {c:.4f} (a copied ordered pair)"
)
for (nm, U, Cs, W, P, r), _ in zip(names, ys):
    pred = (rho * Cs + W + c * P) / U
    print(f"{nm:10s} measured {r:.3f} predicted {pred:.3f}")
