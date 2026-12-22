"""G and B (mS) per rung from ladders_*.jsonl, for the a = 5 mm ladders and the
default-order solver rows (no qse override), plus B's step per halving in
units of the zero-width gap's rate 4 ln2 w eps0 a."""

import json
import math
import sys
from collections import defaultdict

ETA0 = 376.730313668
rows = []
for f in sys.argv[1:]:
    rows += [json.loads(l) for l in open(f)]
by = defaultdict(dict)
for r in rows:
    if r["extra"] or not r["ek"]:
        continue
    by[(r["geom"], r["a_mm"], r["solver"])][r["n"]] = r
for geom in ("loop", "dipole"):
    for a in (5.0, 1.0):
        keys = [k for k in by if k[0] == geom and k[1] == a]
        ns = sorted({n for k in keys for n in by[k]})
        rate = 4 * math.log(2) * (2 * math.pi / ETA0) * a * 1e-3 * 1e3  # mS
        print(
            f"\n### {geom}, a = {a:g} mm: G / B in mS (gap rate 4ln2 w eps0 a = {rate:.4f} mS)"
        )
        print(
            "| solver | "
            + " | ".join(f"{n} (h/a {by[keys[0]][n]['h_over_a']:.3g})" for n in ns)
            + " | last dB / rate |"
        )
        print("|---" * (len(ns) + 2) + "|")
        for k in keys:
            ys = [1e3 / complex(by[k][n]["re"], by[k][n]["im"]) for n in ns]
            cells = [f"{y.real:.4f} / {y.imag:+.4f}" for y in ys]
            print(
                f"| {k[2]} | "
                + " | ".join(cells)
                + f" | {(ys[-1].imag - ys[-2].imag) / rate:.2f} |"
            )
