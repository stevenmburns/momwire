"""A fat polygon loop (h/a 1) plus one long thin wire (two 0.5 m segments) beside it: the pair
search's reach is the deck's max over segments of h/2 + 18a, so one long
segment widens every source's search.

Usage: python patho.py <N> <what>   what in: search-cxx, search-np,
       render-bs2, render-razor2p, render-bs2-off, render-razor2p-off,
       search-cxx-nolong
"""

import math
import os
import resource
import sys
import time
import warnings

N = int(sys.argv[1])
WHAT = sys.argv[2]
if WHAT.startswith("render") and not WHAT.endswith("-off"):
    os.environ["MOMWIRE_X_BEND_EXACT_KERNEL"] = "1"

import numpy as np  # noqa: E402

from momwire import _bend_exact_kernel as BK  # noqa: E402
from momwire import _bend_exact_kernel_bs2 as BB  # noqa: E402


def deck(n, sides=24, long=True):
    r = 1.0 / (2 * math.pi)
    a = 1.0 / n
    per = n // sides
    lines = ["CM invented fat loop and one long thin wire", "CE"]
    for t in range(sides):
        c0, s0 = math.cos(2 * math.pi * t / sides), math.sin(2 * math.pi * t / sides)
        c1, s1 = (
            math.cos(2 * math.pi * (t + 1) / sides),
            math.sin(2 * math.pi * (t + 1) / sides),
        )
        lines.append(
            f"GW {t + 1} {per} {r * c0:.6f} {r * s0:.6f} 0 {r * c1:.6f} {r * s1:.6f} 0 {a:.6g}"
        )
    if long:
        lines.append(f"GW {sides + 1} 2 0 0 0.05 0 0 1.05 {a:.6g}")
    lines += ["GE 0", "FR 0 1 0 0 299.7925", f"EX 0 1 {per // 2 + 1} 0 1", "XQ", "EN"]
    return "\n".join(lines) + "\n"


t = time.perf_counter()
info = ""
if WHAT.startswith("search"):
    from momwire.hmatrix import HMatrixSolver

    sides = 24
    r = 1.0 / (2 * math.pi)
    pts = [
        (
            r * math.cos(2 * math.pi * k / sides),
            r * math.sin(2 * math.pi * k / sides),
            0.0,
        )
        for k in range(sides + 1)
    ]
    wires = [np.array(pts)]
    npe = [[N // sides] * sides]
    if not WHAT.endswith("nolong"):
        wires.append(np.array([(0.0, 0.0, 0.05), (0.0, 0.0, 1.05)]))
        npe.append([2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = HMatrixSolver(
            wires=wires,
            n_per_edge_per_wire=npe,
            wavelength=1.0,
            wire_radius=1.0 / N,
            feeds=[(0, 0.01, 1 + 0j)],
        )
    geom = s._build_geometry()
    args = (geom["seg_l"], geom["seg_r"], geom["tangents"], s._seg_radius(geom))
    BB.USE_ACCEL = WHAT.startswith("search-cxx")
    t = time.perf_counter()
    sel = BB._selected(*args)
    info = f"sel {sel[0].size}"
else:
    from momwire.dropin.nec5._shell import render

    basis = WHAT.split("-")[1]
    BB.clear_stats()
    BK.clear_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        render(deck(N), basis=basis)
    info = f"pairs bs2 {BB.STATS['pairs']} razor2p {BK.STATS['pairs']}"
dt = time.perf_counter() - t
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"N={N:6d} {WHAT:20s} {dt:8.2f} s  peak RSS {rss:7.0f} MB  {info}", flush=True)
