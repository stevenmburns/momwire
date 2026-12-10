"""The dense table fill (crossing_cheb on, the default) and the table's counts (momwire#2318 Part 3).

Usage: python chebcost.py DECK   -> one JSON line: fill_s, the serve's time, the
C++ table counts of the timed (second, warm) solve."""

import json
import os
import sys
import time
import warnings

for v in (
    "MOMWIRE_X_CROSSING_CHEB",
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
):
    os.environ.pop(v, None)
from momwire import _accel, bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
T = {"serve": 0.0}
o = bspline.BSplineSolver._crossing_cheb_serve


def w(*a, **k):
    t = time.perf_counter()
    try:
        return o(*a, **k)
    finally:
        T["serve"] += time.perf_counter() - t


bspline.BSplineSolver._crossing_cheb_serve = w
text = open(sys.argv[1]).read()
build_solver(parse(text), basis="bs2").solver.compute_port_solution()
T["serve"] = 0.0
_accel.acc.crossing_cheb_counts(True)
bspline._CROSSING_CHEB_ROUTE.clear()
s = build_solver(parse(text), basis="bs2").solver
t0 = time.perf_counter()
s.compute_port_solution()
wall = time.perf_counter() - t0
c = _accel.acc.crossing_cheb_counts(False)
print(
    json.dumps(
        {
            "deck": os.path.basename(sys.argv[1]),
            "wall": round(wall, 4),
            "fill_s": round(s.fill_report(wires=False)["times"]["fill_s"], 4),
            "serve_s": round(T["serve"], 4),
            "route": dict(bspline._CROSSING_CHEB_ROUTE),
            "counts": {k: c[k] for k in c},
        }
    )
)
