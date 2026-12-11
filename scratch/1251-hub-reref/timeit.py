"""Drop-in wall time of one deck (momwire#2323 step 0).

Usage: python timeit.py DECK BASIS CFG [REPS]
BASIS: razor2p / bs2.  CFG: default, rot, partial, reuse, reuse_rot,
reuse_partial (the feature variables the drop-in reads).
One warm-up render, then REPS (default 5) timed renders of the whole
NEC-5 drop-in (`_shell.render`, the user path). One JSON line: median, every
rep, the last solver's fill / factor times, the crossing-table routes, the
sector map and the port Z read from the solver.
"""

import json
import os
import statistics
import sys
import time
import warnings

deck, basis, cfg = sys.argv[1:4]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
for v in (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
):
    os.environ.pop(v, None)
if "rot" in cfg:
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
if "partial" in cfg:
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"
if "reuse" in cfg:
    os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"

from momwire import bspline, razor  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
LAST = {}
_orig = _serve._solver_for


def _capture(*a, **k):
    s = _orig(*a, **k)
    LAST["s"] = s
    return s


_serve._solver_for = _capture
text = open(deck).read()
ROUTES = (
    razor._CROSSING_CHEB_ROUTE if basis == "razor2p" else bspline._CROSSING_CHEB_ROUTE
)


def one():
    t0 = time.perf_counter()
    out = render(text, basis=basis)
    return time.perf_counter() - t0, out


_, out = one()
walls = []
for _ in range(reps):
    ROUTES.clear()
    w, out = one()
    walls.append(w)
s = LAST["s"]
try:
    rep = s.fill_report(wires=False)
    times = rep.get("times", {})
except Exception as e:  # noqa: BLE001 - a report is context, not the timing
    times = {"error": repr(e)}
smap = getattr(s, "_rotational_map", None)
line2 = out.splitlines()[1] if len(out.splitlines()) > 1 else ""
print(
    json.dumps(
        {
            "deck": os.path.basename(deck),
            "basis": basis,
            "cfg": cfg,
            "median_s": round(statistics.median(walls), 4),
            "walls": [round(x, 4) for x in walls],
            "fill_s": times.get("fill_s"),
            "factor_s": times.get("factor_s"),
            "times": times,
            "routes": dict(ROUTES),
            "n_basis": int(getattr(s, "n_basis", 0) or 0) or None,
            "sectors": None if smap is None else int(smap.n_sectors),
            "declined": getattr(s, "rotational_symmetry_declined", None),
            "line2": line2,
            "refused": "REFUS" in out.upper()[:4000],
        },
        default=str,
    )
)
