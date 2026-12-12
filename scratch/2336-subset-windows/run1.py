"""One cold drop-in render of one deck, timed (the scaling audit).

Usage: python run1.py DECK BASIS CFG
BASIS: razor2p / bs2.  CFG: dense / rot / partial.
Threads come from MOMWIRE_THREADS / OMP_NUM_THREADS in the environment.
One JSON line: wall of the render, the solver's fill/factor times, basis size,
sector map, crossing routes, the C++ crossing table counters and the
rotational-symmetry stats.  The Sommerfeld disk cache is turned off so every
run pays its own grid (MOMWIRE_SOMM_CACHE=0 is set by the caller).
"""

import json
import os
import sys
import time
import warnings

deck, basis, cfg = sys.argv[1:4]
for v in (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
):
    os.environ.pop(v, None)
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
if cfg == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"

t_imp = time.perf_counter()
from momwire import bspline, razor  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

t_imp = time.perf_counter() - t_imp
warnings.simplefilter("ignore")
LAST = {}
_orig = _serve._solver_for


def _capture(*a, **k):
    s = _orig(*a, **k)
    LAST.setdefault("all", []).append(s)
    LAST["s"] = s
    return s


_serve._solver_for = _capture
text = open(deck).read()
ROUTES = (
    razor._CROSSING_CHEB_ROUTE if basis == "razor2p" else bspline._CROSSING_CHEB_ROUTE
)
ROUTES.clear()
try:
    from momwire import _accel

    _ars = _accel.acc
    _ars.crossing_cheb_counts(True)
except Exception:  # noqa: BLE001 - counters are context
    _ars = None

t0 = time.perf_counter()
err = None
try:
    out = render(text, basis=basis)
except Exception as e:  # noqa: BLE001 - a refusal is a result
    out, err = "", repr(e)[:400]
wall = time.perf_counter() - t0
s = LAST.get("s")
rec = {
    "deck": os.path.basename(deck).removesuffix(".nec"),
    "basis": basis,
    "cfg": cfg,
    "threads": os.environ.get("MOMWIRE_THREADS"),
    "wall_s": round(wall, 4),
    "import_s": round(t_imp, 3),
    "err": err,
    "n_solvers": len(LAST.get("all", [])),
}
if s is not None:
    try:
        rep = s.fill_report(wires=False)
        rec["times"] = rep.get("times")
        rec["route"] = rep.get("route")
        sec = rep.get("sector") or {}
        rec["sector"] = {
            k: sec.get(k)
            for k in ("n_sectors", "axial", "computed_pairs", "pairs", "declined")
        }
    except Exception as e:  # noqa: BLE001
        rec["report_err"] = repr(e)[:200]
    for nb in ("n_basis", "n_bases", "N", "n_unknowns"):
        v = getattr(s, nb, None)
        if isinstance(v, int):
            rec["n_basis"] = v
            break
    st = getattr(s, "rotational_symmetry_stats", None)
    if st:
        rec["rot_stats"] = {
            k: v
            for k, v in st.items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
rec["routes"] = dict(ROUTES)
if _ars is not None:
    try:
        rec["cc_counts"] = dict(_ars.crossing_cheb_counts(False))
    except Exception:  # noqa: BLE001
        pass
lines = out.splitlines()
rec["line2"] = lines[1] if len(lines) > 1 else ""
rec["refused"] = "REFUS" in out.upper()[:4000]
print(json.dumps(rec, default=str), flush=True)
