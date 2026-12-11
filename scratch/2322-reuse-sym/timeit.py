"""Solve wall time under pair_reuse, dense against the sector routes, bs2
(momwire#2322).

Usage: python timeit.py DECK CFG [REPS]
DECK: a .nec path, or g:N for tests/test_symmetry_ground_2238.py's buried
deck at N radials (a deck whose dense fill keys the cross family).
CFG: any of CFGS (default, reuse, rot, partial, reuse+rot,
reuse+partial); a _force suffix bypasses `_sector_route_slower` so the
route runs whatever it decides.
One warm-up solve, then REPS (default 5) timed ones, each a fresh solver:
construction plus `compute_port_solution`. One JSON line: the median and
every rep, the fill's time, the crossing routes, the route taken or the
decline, what pair_reuse did.
"""

import json
import os
import statistics
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
deck_arg, cfg = sys.argv[1], sys.argv[2]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
sys.argv = sys.argv[:1]

from momwire import _features, bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
REUSE = "MOMWIRE_X_PAIR_REUSE"
CFGS = {
    "default": {},
    "reuse": {REUSE: "1"},
    "rot": {ROT: "1"},
    "partial": {PARTIAL: "1"},
    "reuse+rot": {REUSE: "1", ROT: "1"},
    "reuse+partial": {REUSE: "1", PARTIAL: "1"},
}
base = cfg.removesuffix("_force")
if cfg.endswith("_force"):
    bspline.BSplineSolver._sector_route_slower = lambda self: None
for f in _features.FEATURES.values():
    for v in (f.env, *f.aliases):
        os.environ.pop(v, None)
os.environ.update(CFGS[base])
warnings.simplefilter("ignore")

if deck_arg.startswith("g:"):
    import test_symmetry_ground_2238 as g

    kw = g.deck("buried", n=int(deck_arg[2:]))

    def make():
        return bspline.BSplineSolver(**kw)
else:
    text = open(deck_arg).read()

    def make():
        return build_solver(parse(text), basis="bs2").solver


def one():
    t0 = time.perf_counter()
    s = make()
    y = np.ravel(np.array(s.compute_port_solution().y))
    return time.perf_counter() - t0, s, y


one()
walls = []
for _ in range(reps):
    bspline._CROSSING_CHEB_ROUTE.clear()
    wall, s, y = one()
    walls.append(wall)
rep = s.fill_report(wires=False)
smap = s._rotational_map
print(
    json.dumps(
        {
            "deck": os.path.basename(deck_arg),
            "cfg": cfg,
            "median_s": round(statistics.median(walls), 4),
            "walls": [round(x, 4) for x in walls],
            "fill_s": round(rep["times"]["fill_s"], 4),
            "routes": dict(bspline._CROSSING_CHEB_ROUTE),
            "sectors": None if smap is None else int(smap.n_sectors),
            "declined": s.rotational_symmetry_declined,
            "reuse_declined": s.pair_reuse_declined,
            "cross_keyed": s.__dict__.get("_fill_cross_keyed"),
        }
    )
)
