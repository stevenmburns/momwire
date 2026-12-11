"""Port Z under the sector route (the rows table) against the default solve
(the square table), |dZ|/|Z| per deck (momwire#2320).

Usage: python zdrift.py DECK..."""

import json
import os
import sys
import warnings

import numpy as np

from momwire import _features, bspline
from momwire.deck import build_solver, parse

warnings.simplefilter("ignore")
for f in _features.FEATURES.values():
    for v in (f.env, *f.aliases):
        os.environ.pop(v, None)


def solve(path):
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    s = build_solver(parse(open(path).read()), basis="bs2").solver
    z = np.linalg.inv(np.array(s.compute_port_solution().y))
    routes = {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    m = s._rotational_map
    return z, routes, None if m is None else m.n_sectors


for path in sys.argv[1:]:
    z0, r0, _ = solve(path)
    for var in (
        "MOMWIRE_X_ROTATIONAL_SYMMETRY",
        "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    ):
        os.environ[var] = "1"
        z, r, n = solve(path)
        del os.environ[var]
        rel = float(np.max(np.abs(z - z0)) / np.max(np.abs(z0)))
        print(
            json.dumps(
                {
                    "deck": os.path.basename(path),
                    "var": var[11:],
                    "sectors": n,
                    "routes": r,
                    "default_routes": r0,
                    "Z": str(complex(z0.flat[0])),
                    "rel": rel,
                }
            )
        )
