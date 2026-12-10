"""Where a buried bs2 fill's time goes, family by family (momwire#2318).

Usage: python families.py DECK off|rot|partial [--npy OUT]
MOMWIRE_X_CROSSING_CHEB=0 on every config, so the crossing serve is the shipped
per-pair serve on both sides. Exclusive times (a family's own time, its
children's subtracted), from wrapped call sites; one solve after a warm-up
solve in the same process (Sommerfeld stores warm).
"""

import json
import os
import sys
import time
import warnings

import numpy as np

cfg = sys.argv[2]
os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
os.environ.pop("MOMWIRE_X_ROTATIONAL_SYMMETRY", None)
os.environ.pop("MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY", None)
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
elif cfg == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"

from momwire import (  # noqa: E402
    _below_interface,
    _crossing_fill,
    _sommerfeld_below,
    bspline,
)
from momwire.deck import build_solver, parse  # noqa: E402

EXC, INC, CNT = {}, {}, {}
STACK = []
ON = [False]


def _key_of(key, a, k):
    if callable(key):
        return key(a, k)
    return key


def wrap(owner, name, key):
    f = getattr(owner, name)

    def w(*a, **k):
        if not ON[0]:
            return f(*a, **k)
        kk = _key_of(key, a, k)
        STACK.append(0.0)
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            dt = time.perf_counter() - t
            child = STACK.pop()
            EXC[kk] = EXC.get(kk, 0.0) + dt - child
            INC[kk] = INC.get(kk, 0.0) + dt
            CNT[kk] = CNT.get(kk, 0) + 1
            if STACK:
                STACK[-1] += dt

    setattr(owner, name, w)


B = bspline.BSplineSolver


def acc_key(a, k):
    # a = (self, Z, geom, k, seg_idx, ...)
    kwave = a[3]
    side = "above" if np.isclose(abs(kwave), abs(a[0].k)) else "below"
    return f"direct+image {side} {'image' if k['mirror_sources'] else 'direct'}"


def fgb_key(a, k):
    return "field_galerkin " + getattr(a[3], "__name__", "?")


wrap(B, "_compute_Z_operator", "fill (total)")
wrap(B, "_accumulate_Z_subset_chunked", acc_key)
wrap(B, "_field_galerkin_block", fgb_key)
wrap(B, "_apply_loading", "loading")
wrap(B, "_crossing_context", "crossing_context")
wrap(B, "_crossing_above_remainder_rule", "B1 above rule")
wrap(B, "_remainder_pair_correction", "B1 raised-pair correction")
wrap(B, "_remainder_pair_entries", "B1 raised-pair entries")
wrap(B, "_somm_grid", "somm_grid (above table)")
wrap(_below_interface, "plan_buried", "plan_buried")
wrap(_below_interface, "crossing_above_grid", "crossing_above_grid")
wrap(_below_interface, "lazy_above_grid", "lazy_above_grid")
wrap(_below_interface, "_crossing_above_remainder", "B1 above remainder (rest)")
wrap(_below_interface, "_below_pair_correction", "below pair correction")
wrap(_sommerfeld_below, "get_grid_below", "get_grid_below")
wrap(_crossing_fill, "axis_data", "crossing axis_data")
wrap(_crossing_fill, "cross_complete_block_split", "crossing cross blocks")
wrap(_crossing_fill, "self_completions", "crossing self completions")
wrap(
    _crossing_fill,
    "cross_complete_blocks_two_radius",
    "crossing two-radius blocks (rest)",
)
wrap(
    _crossing_fill,
    "self_completions_two_radius",
    "crossing self completions (two-radius)",
)
wrap(_crossing_fill, "_ends_and_corner", "crossing ends+corner")
wrap(_crossing_fill, "_fold_pair", "crossing fold_pair")
wrap(_crossing_fill, "_main_split", "crossing main_split (above, unshared)")
wrap(_crossing_fill, "_bnd_and_corner", "crossing self bnd+corner")
wrap(_crossing_fill, "warn_coarse_node", "crossing warn_coarse_node")
wrap(B, "compute_port_solution", "solve (total)")
wrap(B, "_compute_Z_operator_buried", "buried routing (rest)")

text = open(sys.argv[1]).read()
warnings.simplefilter("ignore")
COLD = "--cold" in sys.argv
if not COLD:
    build_solver(parse(text), basis="bs2").solver.compute_port_solution()
s = build_solver(parse(text), basis="bs2").solver
ON[0] = True
t0 = time.perf_counter()
out = s.compute_port_solution()
wall = time.perf_counter() - t0
ON[0] = False
rep = s.fill_report(wires=False)
sec = rep.get("sector")
res = {
    "deck": os.path.basename(sys.argv[1]),
    "cfg": cfg,
    "cold": COLD,
    "wall": round(wall, 4),
    "fill_s": rep["times"]["fill_s"],
    "factor_s": rep["times"]["factor_s"],
    "sector": None
    if sec is None
    else {k: sec.get(k) for k in ("n_sectors", "computed_pairs", "pairs", "group")},
    "declined": getattr(s, "rotational_symmetry_declined", None),
    "exc": {k: round(v, 4) for k, v in sorted(EXC.items(), key=lambda x: -x[1])},
    "cnt": CNT,
}
print(json.dumps(res))
if "--npy" in sys.argv:
    np.save(sys.argv[sys.argv.index("--npy") + 1], np.ravel(out.y))
