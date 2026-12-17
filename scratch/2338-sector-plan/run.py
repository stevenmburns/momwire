"""Render an invented deck through the NEC-5 drop-in on bs2 (momwire#2338).

Usage: python run.py DECK dense|rot [REPS]
One JSON line: printout sha256, cold and warm render walls, and the fill /
route walls of the last render (the fill report's own clocks when present).
"""

import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np

deck, cfg = sys.argv[1:3]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
for v in ("MOMWIRE_X_ROTATIONAL_SYMMETRY", "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"):
    os.environ.pop(v, None)
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"

from momwire import _rotational_symmetry as rs, bspline  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
T = {"fill": 0.0, "route": 0.0}
S = bspline.BSplineSolver
_fill = S._compute_Z_operator_buried


def fill(*a, **k):
    t = time.perf_counter()
    try:
        return _fill(*a, **k)
    finally:
        T["fill"] += time.perf_counter() - t


S._compute_Z_operator_buried = fill
_route = rs.sector_fill


ZSHA = []


def route(*a, **k):
    t = time.perf_counter()
    try:
        out = _route(*a, **k)
        Z = out[0]
        ZSHA.append(hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()[:16])
        return out
    finally:
        T["route"] += time.perf_counter() - t


rs.sector_fill = route
L = {}
_orig = _serve._solver_for


def _capture(*a, **k):
    s = _orig(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = _capture
text = open(deck).read()
walls, shas, fills, routes = [], [], [], []
for _ in range(1 + reps):
    T["fill"] = T["route"] = 0.0
    t0 = time.perf_counter()
    out = render(text, basis="bs2")
    walls.append(time.perf_counter() - t0)
    shas.append(hashlib.sha256(out.encode()).hexdigest()[:16])
    fills.append(T["fill"])
    routes.append(T["route"])
from momwire import _bspline_close_pairs as _cp  # noqa: E402
from momwire._accel import acc as _acc  # noqa: E402

BOOK = {}
if hasattr(_acc, "bspline_serve_bookkeeping"):
    BOOK = {
        k: v
        for k, v in _acc.bspline_serve_bookkeeping().items()
        if k.startswith(("far_", "direct_", "aca_", "range_"))
    }
BOOK.update({"cp_" + k: v for k, v in getattr(_cp, "KEPT_STATS", {}).items()})
s = L["s"]
smap = getattr(s, "_rotational_map", None)
print(
    json.dumps(
        {
            "deck": os.path.basename(deck),
            "cfg": cfg,
            "sha": shas[0],
            "sha_same": len(set(shas)) == 1,
            "zsha": ZSHA[:1],
            "zsha_same": len(set(ZSHA)) <= 1,
            "sectors": None if smap is None else int(smap.n_sectors),
            "n_basis": int(getattr(s, "n_basis", 0) or 0),
            "wall": [round(w, 3) for w in walls],
            "fill": [round(w, 3) for w in fills],
            "route": [round(w, 3) for w in routes],
            "book": BOOK,
        }
    )
)
