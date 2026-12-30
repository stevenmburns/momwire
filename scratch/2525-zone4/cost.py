"""momwire#2525 item 3: what a finer steep-outer lattice costs to fill.

Builds `SommerfeldGrid` eagerly (no cache in the way: the constructor fills
every node itself) for a few grounds and extents, under the lattice variant
MOMWIRE_SOMM_STUDY names, and prints node counts per zone, fill time and the
table's bytes.

    MOMWIRE_SOMM_STUDY=dth4=0.5 python cost.py
"""

import math
import os
import time

from momwire import _sommerfeld as S
from momwire._constants import C_LIGHT

EPS0 = 8.854187817e-12
GROUNDS = {
    "avg 13/0.005 @28.57": (13.0, 0.005, 28.57e6),
    "avg 13/0.005 @7.1": (13.0, 0.005, 7.1e6),
    "poor 5/0.001 @14.2": (5.0, 0.001, 14.2e6),
    "sea 80/5 @7.1": (80.0, 5.0, 7.1e6),
}
R1S = (1.0, 4.0, 9.3, 15.0)

print(f"study={os.environ.get('MOMWIRE_SOMM_STUDY', '') or 'base'}")
for name, (er, sig, f) in GROUNDS.items():
    w = 2 * math.pi * f
    k = w / C_LIGHT
    lam = C_LIGHT / f
    eps_t = er - 1j * sig / (w * EPS0)
    for r1 in R1S:
        t = time.perf_counter()
        g = S.SommerfeldGrid(eps_t, k, r1 * lam, omega=w)
        dt = time.perf_counter() - t
        nodes = [reg["n_r"] * reg["n_th"] for reg in g._regions]
        nbytes = sum(reg["vals"].nbytes for reg in g._regions)
        print(
            f"{name:22s} r1 {r1:5.1f} lam  nodes {sum(nodes):6d} "
            f"(z4 {nodes[3]:5d}{'' if len(nodes) < 6 else f', z6 {nodes[5]:5d}'})"
            f"  fill {dt:6.2f} s  {nbytes / 1e6:6.2f} MB",
            flush=True,
        )
