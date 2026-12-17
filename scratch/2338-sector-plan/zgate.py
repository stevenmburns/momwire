"""momwire#2338 bit gate: one deck, one route, one tree.

Usage: python zgate.py DECK CFG CHEB   (CFG rot / partial / dense, CHEB 1 / 0)
One JSON line: the NEC-5 drop-in printout's sha256, the sha256 of every
restricted compact Z the route filled (in order) and of the port Y, and the
#2338 counters, so two trees (base: PYTHONPATH at the base clone) can be
compared byte for byte. Variant and threads come from the environment
(MOMWIRE_FORCE_VARIANT, OMP_NUM_THREADS)."""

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
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
elif cfg == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"

import momwire  # noqa: E402
from momwire import _accel, bspline  # noqa: E402
from momwire._accel import acc  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


zs = []
orig = bspline.BSplineSolver._compute_Z_operator


def grab(self, geom, supp_seg, polys, *a, rows=None, compact=False, **k):
    out = orig(self, geom, supp_seg, polys, *a, rows=rows, compact=compact, **k)
    if rows is not None:
        zs.append(sha(out[0] if compact else out))
    return out


bspline.BSplineSolver._compute_Z_operator = grab
L = {}
_orig = _serve._solver_for


def _capture(*a, **k):
    s = _orig(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = _capture
text = open(deck).read()
out = render(text, basis="bs2")
s = L.get("s")
book = {}
if acc is not None and hasattr(acc, "bspline_serve_bookkeeping"):
    book = {
        k: v
        for k, v in acc.bspline_serve_bookkeeping().items()
        if k.startswith(("far_", "direct_", "aca_", "range_"))
    }
from momwire import _bspline_close_pairs as cp  # noqa: E402

book.update({"cp_" + k: v for k, v in getattr(cp, "KEPT_STATS", {}).items()})
print(
    json.dumps(
        {
            "deck": os.path.basename(deck),
            "cfg": cfg,
            "cheb": cheb,
            "variant": getattr(_accel, "VARIANT", None)
            or os.environ.get("MOMWIRE_FORCE_VARIANT", "auto"),
            "threads": os.environ.get("OMP_NUM_THREADS"),
            "src": os.path.dirname(momwire.__file__),
            "printout": hashlib.sha256(out.encode()).hexdigest()[:16],
            "zrows": zs,
            "declined": getattr(s, "rotational_symmetry_declined", None) if s else None,
            "book": book,
        }
    )
)
