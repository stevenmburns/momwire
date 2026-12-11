"""The restricted table serve against the square serve on the same kept rows (momwire#2320).

Usage: python xref.py DECK [rot|partial]

Inside the route's real fill, each restricted crossing serve is checked:
the kept rows of Z as it stands are copied into a square scratch, the
square table serve folds into the scratch, and its kept rows must equal
what the restricted serve folded into Z, bit for bit."""

import json
import os
import sys
import warnings

import numpy as np

for v in (
    "MOMWIRE_X_CROSSING_CHEB",
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
):
    os.environ.pop(v, None)
from momwire import bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
var = sys.argv[2] if len(sys.argv) > 2 else "rot"
os.environ[
    "MOMWIRE_X_ROTATIONAL_SYMMETRY"
    if var == "rot"
    else "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
] = "1"
bspline.BSplineSolver._sector_route_slower = lambda self: None
orig = bspline.BSplineSolver._crossing_cheb_serve
seen = []


def checked(self, ctx, a_idx, b_idx, Z, z_rows=None):
    if z_rows is None:
        return orig(self, ctx, a_idx, b_idx, Z)
    kept = np.flatnonzero(z_rows >= 0)
    n = z_rows.size
    sq = np.zeros((n, n), dtype=complex)
    sq[kept] = Z[z_rows[kept]]
    before = sq[kept].copy()
    ok_sq = orig(self, ctx, a_idx, b_idx, sq)
    served = orig(self, ctx, a_idx, b_idx, Z, z_rows=z_rows)
    got = np.asarray(Z[z_rows[kept]])
    ref = sq[kept]
    seen.append(
        {
            "served": bool(served),
            "square_served": bool(ok_sq),
            "kept": int(kept.size),
            "n": int(n),
            "bit_identical": bool(np.array_equal(got, ref)),
            "moved": bool(not np.array_equal(before, ref)),
            "max_rel": float(np.abs(got - ref).max() / np.abs(ref).max()),
        }
    )
    return served


bspline.BSplineSolver._crossing_cheb_serve = checked
before = dict(bspline._CROSSING_CHEB_ROUTE)
s = build_solver(parse(open(sys.argv[1]).read()), basis="bs2").solver
s.compute_port_solution()
routes = {
    k: v - before.get(k, 0)
    for k, v in bspline._CROSSING_CHEB_ROUTE.items()
    if v != before.get(k, 0)
}
print(
    json.dumps(
        {
            "deck": os.path.basename(sys.argv[1]),
            "var": var,
            "map": None
            if s._rotational_map is None
            else int(s._rotational_map.n_sectors),
            "routes": routes,
            "serves": seen,
        }
    )
)
