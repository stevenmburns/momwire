"""razor2p's square fill bytes, and a sector route's restricted fill against
them (momwire#2323). Usage: python zfill.py DECK [rot|partial]

One JSON line:
  * `square_sha`: sha256 of the default solver's square Z (Python fill, the
    drop-in's solver: crossing_cheb on, no symmetry), `exe_sha` of the C++
    front's buried fill of the same deck (`razor_buried_stages` "final");
  * with a CFG, the route's compact Z (`_compute_Z_operator(rows=, compact=
    True)` over the reading's rows) against the square Z's held rows:
    `bit_identical`, `max_abs_diff`, and the crossing routes each fill took.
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
    "MOMWIRE_X_PAIR_REUSE",
):
    os.environ.pop(v, None)
from momwire import razor  # noqa: E402
from momwire._accel import acc  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
L = {}
o = _serve._solver_for


def cap(*a, **k):
    s = o(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = cap


def routes(fn):
    b = dict(razor._CROSSING_CHEB_ROUTE)
    r = fn()
    return r, {
        k: v - b.get(k, 0)
        for k, v in razor._CROSSING_CHEB_ROUTE.items()
        if v != b.get(k, 0)
    }


deck = sys.argv[1]
cfg = sys.argv[2] if len(sys.argv) > 2 else None
text = open(deck).read()
render(text, basis="razor2p")
s0 = L["s"]
g0 = s0._build_geometry()
Zsq, r_sq = routes(lambda: np.asfortranarray(s0._compute_Z_operator(g0)))
out = {
    "deck": os.path.basename(deck),
    "n": int(Zsq.shape[0]),
    "square_sha": hashlib.sha256(Zsq.tobytes(order="F")).hexdigest()[:16],
    "routes_square": r_sq,
}
st = acc.razor_buried_stages(s0._cxx_kwargs, 2000000, "fill")
if "final" in st:
    out["exe_sha"] = hashlib.sha256(
        np.asfortranarray(st["final"]).tobytes(order="F")
    ).hexdigest()[:16]
    out["exe_vs_py_max"] = float(np.max(np.abs(st["final"] - Zsq)))
out["exe_route"] = st.get("route")
if cfg:
    from momwire import _razor_sector

    os.environ[
        "MOMWIRE_X_ROTATIONAL_SYMMETRY"
        if cfg == "rot"
        else "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
    ] = "1"
    render(text, basis="razor2p")
    s1 = L["s"]
    out["declined"] = s1.rotational_symmetry_declined
    if s1._rotational_map is not None:
        g1 = s1._build_geometry()
        r = _razor_sector.reading(s1, s1._rotational_map, g1)
        (Zr, held), r_rows = routes(
            lambda: s1._compute_Z_operator(g1, rows=r.seg_rows, compact=True)
        )
        Zs1, _ = routes(lambda: s1._compute_Z_operator(g1))
        d = Zr - Zs1[held]
        out.update(
            {
                "cfg": cfg,
                "rows": int(held.size),
                "bit_identical": bool(np.array_equal(Zr, Zs1[held])),
                "same_as_default_square": bool(np.array_equal(Zr, Zsq[held])),
                "max_abs_diff": float(np.max(np.abs(d))),
                "routes_rows": r_rows,
            }
        )
print(json.dumps(out), flush=True)
