"""Port Z and routes under pair_reuse x the sector routes, bs2 (momwire#2322).

Usage: python probe.py DECK...   One JSON line per deck: per config the
crossing_cheb routes, the sector map, the declines, and port Z; then
max |dZ|/|Z| of each reuse+sym config against reuse alone and sym alone.
`_sector_route_slower` is bypassed so every config runs its route.
"""

import json
import os
import sys
import warnings

import numpy as np

from momwire import _features, bspline
from momwire.deck import build_solver, parse

bspline.BSplineSolver._sector_route_slower = lambda self: None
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
warnings.simplefilter("ignore")


def solve(text, env):
    for f in _features.FEATURES.values():
        for v in (f.env, *f.aliases):
            os.environ.pop(v, None)
    os.environ.update(env)
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    s = build_solver(parse(text), basis="bs2").solver
    y = np.atleast_2d(np.array(s.compute_port_solution().y))
    routes = {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    smap = s._rotational_map
    return (
        s,
        np.linalg.inv(y),
        {
            "routes": routes,
            "sectors": None if smap is None else int(smap.n_sectors),
            "sym_declined": s.rotational_symmetry_declined,
            "reuse_declined": getattr(s, "pair_reuse_declined", None),
            "cross_keyed": s.__dict__.get("_fill_cross_keyed"),
        },
    )


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main(paths):
    for path in paths:
        text = open(path).read()
        out, Z = {"deck": os.path.basename(path)}, {}
        for name, env in CFGS.items():
            _s, Z[name], info = solve(text, env)
            out[name] = info
        for c in ("rot", "partial"):
            rz = Z["reuse+" + c]
            out["drift_" + c] = {
                "vs_reuse": rel(rz, Z["reuse"]),
                "vs_sym": rel(rz, Z[c]),
                "sym_bits": bool(np.array_equal(rz, Z[c])),
                "sym_vs_default": rel(Z[c], Z["default"]),
                "reuse_vs_default": rel(Z["reuse"], Z["default"]),
            }
        print(json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
