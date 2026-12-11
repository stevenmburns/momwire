"""Family-by-family profile of bs2's buried fill, dense vs sector route
(momwire#2318). Usage: python prof.py DECK CFG CHEB [REPS] [PRELOAD]

CFG: dense / rot / partial.  CHEB: 1 (shipped default) / 0
(MOMWIRE_X_CROSSING_CHEB=0).  PRELOAD: 1 (default) / 0 (the test hook that
turns the restricted serve's replay off; changes bits, timing only).
One warm-up render (reported as `cold`), then REPS timed renders of the NEC-5
drop-in. Every family is EXCLUSIVE wall time (a nested timer's time is taken
out of its parent's). One JSON line: per-label median seconds over the reps.
"""

import json
import os
import statistics
import sys
import time
import warnings
from collections import defaultdict

deck, cfg, cheb = sys.argv[1:4]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
preload = (sys.argv[5] if len(sys.argv) > 5 else "1") == "1"
for v in (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
    "MOMWIRE_X_CROSSING_CHEB",
):
    os.environ.pop(v, None)
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
if cfg == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"
if cheb == "0":
    os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"

from momwire import (  # noqa: E402
    _below_interface as bi,
    _crossing_fill as cf,
    _rotational_symmetry as rs,
    _sommerfeld_below as sb,
    _sommerfeld_transmitted as st,
    bspline,
)
from momwire._accel import acc  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
if not preload:
    acc.crossing_cheb_set_preload(False)

T = defaultdict(float)
N = defaultdict(int)
STACK = []


def timed(label_fn):
    def deco(fn):
        def w(*a, **k):
            lab = label_fn(a, k) if callable(label_fn) else label_fn
            STACK.append(0.0)
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                inner = STACK.pop()
                T[lab] += dt - inner
                N[lab] += 1
                if STACK:
                    STACK[-1] += dt

        return w

    return deco


def patch(obj, name, label):
    setattr(obj, name, timed(label)(getattr(obj, name)))


S = bspline.BSplineSolver
ACC_ORDER = ["dir_below", "dir_above", "img_above", "img_below"]
acc_i = [0]


def acc_label(a, k):
    lab = ACC_ORDER[acc_i[0] % 4]
    acc_i[0] += 1
    return lab


patch(S, "_accumulate_Z_subset_chunked", acc_label)
patch(S, "_field_galerkin_block", lambda a, k: "fg_" + a[3].__name__)
patch(S, "_crossing_context", "cross_context")
patch(S, "_crossing_cheb_serve", "cross_cheb_serve")
patch(S, "_somm_grid", "somm_grid")
patch(S, "_apply_loading", "loading")
patch(S, "_crossing_above_remainder_rule", "b1_rule")
patch(S, "_remainder_pair_entries", "b1_pair_entries")
patch(S, "_remainder_pair_correction", "b1_pair_correction")
patch(S, "_compute_Z_operator", "Z_other")
patch(bi, "plan_buried", "plan_buried")
patch(S, "_buried_serve_plan", "plan.serve_plan")
patch(S, "_below_remainder_pairs", "plan.below_pairs")
patch(S, "_buried_nodes", "plan.nodes")
patch(S, "_buried_remainder_nodes", "plan.remainder_nodes")
patch(S, "_crossing_junctions", "plan.crossing_junctions")
patch(S, "_refuse_buried_out_of_scope", "plan.refuse")
patch(bi, "_same_wire", "plan.same_wire")
patch(bi, "_raised_nodes", "plan.raised_nodes")
if hasattr(bi, "grazing_certain"):
    patch(bi, "grazing_certain", "plan.grazing_probe")
patch(bi, "crossing_above_grid", "above_grid")
patch(bi, "lazy_above_grid", "above_grid")
patch(bi, "_crossing_above_remainder", "b1_remainder")
patch(bi, "_below_pair_correction", "below_pair_correction")
patch(bi, "_crossing_basis_rows", "basis_rows")
patch(sb, "get_grid_below", "grid_below")
patch(st, "get_grid_below_above", "grid_transmitted")
patch(cf, "axis_data", "cross_axis_data")
patch(cf, "cross_complete_block_split", "cross_block")
patch(cf, "cross_complete_blocks_two_radius", "cross_block")
patch(cf, "self_completions", "cross_self")
patch(cf, "self_completions_two_radius", "cross_self")
patch(cf, "warn_coarse_node", "cross_warn")
patch(rs, "sector_fill", "sector_fill_other")
patch(rs, "observer_rows", "observer_rows")

L = {}
_orig = _serve._solver_for


def _capture(*a, **k):
    s = _orig(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = _capture
text = open(deck).read()


def one():
    T.clear()
    N.clear()
    acc_i[0] = 0
    acc.crossing_cheb_counts(True)
    t0 = time.perf_counter()
    render(text, basis="bs2")
    tot = time.perf_counter() - t0
    out = dict(T)
    out["render_total"] = tot
    out["render_other"] = tot - sum(T.values())
    c = acc.crossing_cheb_counts(False)
    CNT.clear()
    CNT.update(
        {k: getattr(c, k) for k in dir(c) if not k.startswith("_")}
        if not isinstance(c, dict)
        else c
    )
    return out


CNT = {}
cold = one()
runs = [one() for _ in range(reps)]
keys = sorted(set().union(*runs))
med = {k: round(statistics.median(r.get(k, 0.0) for r in runs), 4) for k in keys}
s = L["s"]
smap = getattr(s, "_rotational_map", None)
print(
    json.dumps(
        {
            "deck": os.path.basename(deck),
            "cfg": cfg,
            "cheb": cheb,
            "preload": preload,
            "n_basis": int(getattr(s, "n_basis", 0) or 0),
            "sectors": None if smap is None else int(smap.n_sectors),
            "routes": dict(bspline._CROSSING_CHEB_ROUTE),
            "calls": dict(N),
            "med": med,
            "cheb_counts": {
                k: v for k, v in CNT.items() if isinstance(v, (int, float))
            },
            "cold": {k: round(v, 4) for k, v in cold.items()},
        }
    )
)
