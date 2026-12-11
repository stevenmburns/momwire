"""The restricted (sector) fill against the square fill, at the fill (momwire#2320).

Usage: python zfill.py DECK [OUT.npz]

Prints one JSON line:
  * `square_sha`: sha256 of the default solver's square Z (crossing_cheb on,
    no symmetry) -- the bytes the square table serve must keep;
  * under `rotational_symmetry` (its decline bypassed, so the route's fill
    runs), the route's compact Z against the same solver's square Z on the
    held rows: `bit_identical`, `max_abs_diff`, and the crossing routes each
    fill took (`bspline._CROSSING_CHEB_ROUTE`).
"""

import hashlib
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
from momwire import _rotational_symmetry, bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
deck = sys.argv[1]
text = open(deck).read()
out = {"deck": os.path.basename(deck)}


def routes_of(fn):
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    r = fn()
    return r, {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }


s0 = build_solver(parse(text), basis="bs2").solver
cap = {}
orig = _rotational_symmetry.sector_fill


def grab(solver, geom, supp_seg, polys, *a, **k):
    (Z, row_of), r_route = routes_of(
        lambda: orig(solver, geom, supp_seg, polys, *a, **k)
    )
    cap["Z"] = np.array(Z)
    cap["row_of"] = row_of
    cap["routes_rows"] = r_route
    dense, r_sq = routes_of(lambda: solver._compute_Z_operator(geom, supp_seg, polys))
    cap["dense"] = np.array(dense)
    cap["routes_square"] = r_sq
    return Z, row_of


# the default solve's square Z, through the same hook point the route uses
d_cap = {}
orig_op = bspline.BSplineSolver._compute_Z_operator


def keep_square(self, geom, supp_seg, polys, *a, **k):
    Z = orig_op(self, geom, supp_seg, polys, *a, **k)
    if k.get("rows") is None and "Z" not in d_cap:
        d_cap["Z"] = np.array(Z)
    return Z


bspline.BSplineSolver._compute_Z_operator = keep_square
y0 = np.ravel(s0.compute_port_solution().y)
bspline.BSplineSolver._compute_Z_operator = orig_op
Zsq = d_cap["Z"]
out["n"] = int(Zsq.shape[0])
out["square_sha"] = hashlib.sha256(np.ascontiguousarray(Zsq).tobytes()).hexdigest()[:16]

os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
bspline.BSplineSolver._sector_route_slower = lambda self: None
_rotational_symmetry.sector_fill = grab
s1 = build_solver(parse(text), basis="bs2").solver
y1 = np.ravel(s1.compute_port_solution().y)
_rotational_symmetry.sector_fill = orig
if s1._rotational_map is None:
    out["route"] = "declined: " + str(s1.rotational_symmetry_declined)
else:
    held = np.flatnonzero(cap["row_of"] >= 0) if cap["row_of"] is not None else None
    Zr = cap["Z"]
    D = cap["dense"][held] if held is not None else cap["dense"]
    if held is None:
        out["route"] = "square destination"
    out["rows"] = int(Zr.shape[0])
    out["sectors"] = int(s1._rotational_map.n_sectors)
    out["bit_identical"] = bool(np.array_equal(Zr, D))
    out["max_abs_diff_rel"] = float(np.abs(Zr - D).max() / np.abs(D).max())
    out["routes_rows"] = cap["routes_rows"]
    out["routes_square"] = cap["routes_square"]
    out["y_rel_route_vs_default"] = float(np.abs(y1 - y0).max() / np.abs(y0).max())
if len(sys.argv) > 2:
    np.savez(
        sys.argv[2],
        square=Zsq,
        y0=y0,
        y1=y1,
        **{k: v for k, v in cap.items() if isinstance(v, np.ndarray)},
    )
print(json.dumps(out))
