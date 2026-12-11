"""momwire#2318 gates: route against dense, and the fill bytes for a before /
after comparison. Usage: python zgate.py DECK CFG CHEB

CFG rot / partial, CHEB 1 (default) / 0. One JSON line:
  * sha256 of the route's compact Z, its row map and the dense Z (the same
    solver's square fill), so two trees can be compared byte for byte;
  * whether the route's rows are the dense rows bit for bit, and the
    largest relative row difference;
  * the route's y and coeffs against a dense solve's (no symmetry variable).
"""

import hashlib
import json
import os
import sys
import warnings

import numpy as np

deck, cfg, cheb = sys.argv[1:4]
for v in (
    "MOMWIRE_X_CROSSING_CHEB",
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
):
    os.environ.pop(v, None)
if cheb == "0":
    os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
VAR = (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY"
    if cfg == "rot"
    else "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
)

import momwire  # noqa: E402
from momwire import bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
text = open(deck).read()
cap = {}
orig = bspline.BSplineSolver._compute_Z_operator


def grab(self, geom, supp_seg, polys, *a, rows=None, compact=False, **k):
    out = orig(self, geom, supp_seg, polys, *a, rows=rows, compact=compact, **k)
    if rows is not None and compact:
        Z, held = out
        cap["Z"], cap["held"] = np.array(Z), np.array(held)
        cap["dense"] = np.array(orig(self, geom, supp_seg, polys))
    return out


bspline.BSplineSolver._compute_Z_operator = grab


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def rel(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


os.environ[VAR] = "1"
sr = build_solver(parse(text), basis="bs2").solver
pr = sr.compute_port_solution()
served = "Z" in cap
os.environ.pop(VAR)
sd = build_solver(parse(text), basis="bs2").solver
pd = sd.compute_port_solution()
out = {
    "deck": os.path.basename(deck),
    "cfg": cfg,
    "cheb": cheb,
    "src": os.path.dirname(momwire.__file__),
    "served": served,
    "y_rel": rel(pr.y, pd.y),
    "coeffs_rel": rel(pr.coeffs, pd.coeffs),
}
if served:
    held = cap["held"]
    d = cap["dense"][held]
    out.update(
        {
            "rows": int(held.size),
            "sha_route": sha(cap["Z"]),
            "sha_held": sha(cap["held"]),
            "sha_dense": sha(cap["dense"]),
            "rows_bit_identical": bool(np.array_equal(cap["Z"], d)),
            "rows_rel": rel(cap["Z"], d),
        }
    )
print(json.dumps(out))
