"""momwire#2192: Z_in against the licensed NEC-5 (GE -1, black box) on the
issue's invented shape — a 5 m vertical (6 mm), a one-segment stub (6 mm)
through the surface to depth d, 8 radials (4 m, 16 segments) bonded to the
stub's far end at a_s / ratio — over depths, two soils and stub/radial radius
ratios 1 (one radius: the shipped class, the floor), 4 and 8, on every
crossing family. The bar is the crossing decks' existing one: |dZ| <= 1 % of
|Z_nec5| (`tests/test_eznec_one_field_ge_1116.py`, TOLERANCE).

    python agreement.py OUT.json
"""

from __future__ import annotations

import json
import sys

import decks
import engines

BASES = ("bs2", "razor2p", "sg")
rows = []
for soil in ("A", "poor"):
    for depth in (0.05, 0.15, 0.3):
        for ratio in (1, 4, 8):
            t = decks.deck(a_r=0.006 / ratio, depth=depth, soil=soil)
            z5 = engines.z_nec5(t)
            rec = dict(soil=soil, depth=depth, ratio=ratio, z_nec5=repr(z5))
            line = f"soil={soil:<4s} d={depth:<4g} ratio={ratio}  NEC-5 {z5.real:8.3f}{z5.imag:+8.3f}j"
            for b in BASES:
                z = engines.z_momwire(t, basis=b)
                rel = abs(z - z5) / abs(z5)
                rec[b] = repr(z)
                rec[f"{b}_rel"] = rel
                line += f" | {b} {z.real:8.3f}{z.imag:+8.3f}j {100 * rel:5.2f}%"
            rows.append(rec)
            print(line, flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
