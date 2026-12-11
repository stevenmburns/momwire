"""The restricted table serve on arbitrary whole-wire row sets, replay on
and off (momwire#2323): bits against the square fill's rows, and the
table's counts."""

import sys
import warnings
import numpy as np
from momwire import razor
from momwire._accel import acc
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
L = {}
o = _serve._solver_for


def cap(*a, **k):
    s = o(*a, **k)
    L["s"] = s
    return s


_serve._solver_for = cap
deck = sys.argv[1]
render(open(deck).read(), basis="razor2p")
s = L["s"]
g = s._build_geometry()
off = np.asarray(g["seg_offsets"])
Zsq = s._compute_Z_operator(g)
nw = len(off) - 1
sets = {
    "mast": [0],
    "mast+w1+w2": [0, 1, 2],
    "w1+w2": [1, 2],
    "last2": [nw - 2, nw - 1],
    "odd": list(range(1, nw, 2)),
}
for name, wires in sets.items():
    rows = np.sort(np.concatenate([np.arange(off[w], off[w + 1]) for w in wires]))
    for on in (True, False):
        acc.crossing_cheb_set_preload(on)
        acc.crossing_cheb_counts(True)
        razor._CROSSING_CHEB_ROUTE.clear()
        Zr, held = s._compute_Z_operator(g, rows=rows, compact=True)
        c = acc.crossing_cheb_counts(False)
        d = np.abs(Zr - Zsq[held])
        print(
            name,
            "replay" if on else "no-replay",
            dict(razor._CROSSING_CHEB_ROUTE),
            bool(np.array_equal(Zr, Zsq[held])),
            float(d.max()),
            c,
            flush=True,
        )
acc.crossing_cheb_set_preload(True)
