"""Where a bs2 solve's time goes on the momwire#2316 decks, by route.

Usage: python measure.py DECK CFG [--json OUT]
CFG: off, nocheb (crossing_cheb off), rot / partial (the variable), or
rot_old / partial_old (the variable with the momwire#2316 decline disabled:
the route as 0.103.0 took it).
One configuration per process (the features bind from the environment at
construction). Prints fill / factor wall time, the crossing serve's share,
the cheb route counts, the sector record and the port admittance.
"""

import json
import os
import sys
import time
import warnings

import numpy as np

cfg = sys.argv[2]
os.environ.pop("MOMWIRE_X_ROTATIONAL_SYMMETRY", None)
os.environ.pop("MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY", None)
if cfg in ("rot", "rot_old"):
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
elif cfg in ("partial", "partial_old"):
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"
elif cfg == "nocheb":
    os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"

from momwire import _crossing_fill, bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

T = {}


def timed(owner, name, key):
    f = getattr(owner, name)

    def w(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[key] = T.get(key, 0.0) + time.perf_counter() - t

    setattr(owner, name, w)


if cfg.endswith("_old"):
    bspline.BSplineSolver._sector_route_slower = lambda self: None
timed(bspline.BSplineSolver, "_crossing_cheb_serve", "cheb_serve")
timed(_crossing_fill, "cross_complete_block_split", "cross_blocks")
timed(_crossing_fill, "self_completions", "self_completions")
timed(_crossing_fill, "axis_data", "axis_data")
timed(bspline.BSplineSolver, "_compute_Z_operator", "compute_Z")

text = open(sys.argv[1]).read()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    t0 = time.perf_counter()
    s = build_solver(parse(text), basis="bs2").solver
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = s.compute_port_solution()
    wall = time.perf_counter() - t0
rep = s.fill_report(wires=False)
sec = rep["sector"]
res = {
    "deck": os.path.basename(sys.argv[1]),
    "cfg": cfg,
    "wall_s": wall,
    "build_s": build,
    "fill_s": rep["times"]["fill_s"],
    "factor_s": rep["times"]["factor_s"],
    **{k: round(v, 4) for k, v in T.items()},
    "cheb_route": dict(bspline._CROSSING_CHEB_ROUTE),
    "sector": None
    if sec is None
    else {
        k: sec.get(k)
        for k in ("n_sectors", "axial", "computed_pairs", "pairs", "declined", "group")
    },
    "declined": getattr(s, "rotational_symmetry_declined", None),
    "y": [complex(x) for x in np.ravel(out.y)],
}
print(json.dumps({**res, "y": [str(x) for x in res["y"]]}))
if "--json" in sys.argv:
    np.save(sys.argv[sys.argv.index("--json") + 1], np.ravel(out.y))
