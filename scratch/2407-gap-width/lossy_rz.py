# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""razor2p's own point feed on the same antenna, NEC-5 dialect, against the same
drawn gap (2 radii): its offset (Y - Yref)/(4 j w eps a) at each load. A feed
artefact that is the port's own reads the same at every load."""

import sys
import re
import numpy as np
import lossy as Q
from momwire.dropin.nec5 import _shell
from momwire.bspline import BSplineSolver

sys.argv = ["x"]
NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def deck(n, rp):
    return (
        f"CM lossy n={n}\nCE\nGW 1,{n},0.,-.25,0.,0.,.25,0.,.0005\nGW 2,{n},.2,-.26,0.,.2,.26,0.,.0005\nGE 0,-1\n"
        + (f"LD 3,1,0,0,{rp!r},0.,0.\n" if rp else "")
        + f"GN -1\nFR 0,1,0,0,299.7925\nEX 4,1,{n // 2 + 1},0,1.,0.\nXQ\nEN\n"
    )


def run(n, rp, b):
    L = _shell.render(deck(n, rp), basis=b, dialect="nec5").splitlines()
    at = next(i for i, l in enumerate(L) if "ANTENNA INPUT PARAMETERS" in l)
    for l in L[at + 1 :]:
        v = NUM.findall(l)
        if len(v) >= 6:
            return 1 / complex(float(v[4]), float(v[5]))


seen = []
i0 = BSplineSolver.__init__


def spy(s, *a, **k):
    i0(s, *a, **k)
    seen.append(s)


BSplineSolver.__init__ = spy
run(33, 0, "bs2")
s = seen[0]
print(
    "bs2 seam feeds",
    s.feeds,
    "node gaps",
    s.node_gaps,
    "wires",
    [len(w) for w in s.wires_polylines],
)
BSplineSolver.__init__ = i0
for rp in (0, 1e4, 1e5):
    R = Q.drawn(rp, 1e-3, 0.5 / 240, k=15, per=12, hend=Q.A / 8)
    for n in (11, 33, 99, 297, 891):
        z, b = run(n, rp, "razor2p"), run(n, rp, "bs2")
        print(
            f"R' {rp:8g} n {n:4d} h/a {0.5 / n / Q.A:6.2f} razor2p err {100 * abs(R / z - 1):6.2f}% offset {(z - R) / Q.U:.3f}   bs2 (dialect) err {100 * abs(R / b - 1):6.2f}% offset {(b - R) / Q.U:.3f}",
            flush=True,
        )
