"""Solve wall time, default against the sector route, bs2 (momwire#2320).

Usage: python timeit.py DECK CFG [REPS]
CFG: default (no variable), rot / partial (the variable as it decides), or
rot_force / partial_force (the variable with `_sector_route_slower`
bypassed, so the route runs whatever it decides).
One warm-up solve, then REPS (default 5) timed ones, each a fresh solver:
construction plus `compute_port_solution`. One JSON line: the median and
every rep, the fill's time, the crossing serve's time and routes, the
route taken (or the decline) and the port admittance.
"""

import json
import os
import statistics
import sys
import time
import warnings

import numpy as np

cfg = sys.argv[2]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
for v in (
    "MOMWIRE_X_CROSSING_CHEB",
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
):
    os.environ.pop(v, None)
if cfg.startswith("rot"):
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
elif cfg.startswith("partial"):
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"

from momwire import bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

if cfg.endswith("_force"):
    bspline.BSplineSolver._sector_route_slower = lambda self: None
T = {"serve": 0.0}
o = bspline.BSplineSolver._crossing_cheb_serve


def w(*a, **k):
    t = time.perf_counter()
    try:
        return o(*a, **k)
    finally:
        T["serve"] += time.perf_counter() - t


bspline.BSplineSolver._crossing_cheb_serve = w
warnings.simplefilter("ignore")
text = open(sys.argv[1]).read()


def one():
    t0 = time.perf_counter()
    s = build_solver(parse(text), basis="bs2").solver
    y = np.ravel(s.compute_port_solution().y)
    return time.perf_counter() - t0, s, y


one()
walls, serves = [], []
for _ in range(reps):
    T["serve"] = 0.0
    bspline._CROSSING_CHEB_ROUTE.clear()
    wall, s, y = one()
    walls.append(wall)
    serves.append(T["serve"])
rep = s.fill_report(wires=False)
smap = s._rotational_map
print(
    json.dumps(
        {
            "deck": os.path.basename(sys.argv[1]),
            "cfg": cfg,
            "median_s": round(statistics.median(walls), 4),
            "walls": [round(x, 4) for x in walls],
            "serve_s": round(statistics.median(serves), 4),
            "fill_s": round(rep["times"]["fill_s"], 4),
            "factor_s": round(rep["times"]["factor_s"], 4),
            "routes": dict(bspline._CROSSING_CHEB_ROUTE),
            "sectors": None if smap is None else int(smap.n_sectors),
            "group": None if smap is None else getattr(smap.group, "name", None),
            "declined": s.rotational_symmetry_declined,
            "y": [[float(v.real), float(v.imag)] for v in y],
        }
    )
)
