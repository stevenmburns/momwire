"""`_remainder_qp_pairs` split by step on a deck (momwire#2318). Usage: qpsplit.py DECK"""

import sys
import time
import warnings

import numpy as np
from momwire import bspline, _quadrature
from momwire.deck import build_solver, parse

warnings.simplefilter("ignore")
s = build_solver(parse(open(sys.argv[1]).read()), basis="bs2").solver
g = s._build_geometry()
below = s._below_segments(g)
a_idx = np.nonzero(~below)[0]
sl, sr = g["seg_l"][a_idx], g["seg_r"][a_idx]
T = {}
for name, mod in (
    ("remainder_qp_pairs", _quadrature),
    ("_segment_touch_lists", bspline),
    ("_pair_max", bspline),
    ("_csr_expand", bspline),
):
    f = getattr(mod, name)

    def w(*a, _f=f, _n=name, **k):
        t = time.perf_counter()
        r = _f(*a, **k)
        T[_n] = T.get(_n, 0) + time.perf_counter() - t
        return r

    setattr(mod, name, w)
for rep in range(3):
    T.clear()
    t = time.perf_counter()
    I, J, Q = s._remainder_qp_pairs(sl, sr, s.ground_z)
    T["total"] = time.perf_counter() - t
print(
    len(a_idx),
    I.size,
    {k: round(v, 4) for k, v in T.items()},
    dict(_quadrature._QP_SCAN_ROUTES),
)
