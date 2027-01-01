# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""A knot port between unequal segments h1, h2, and centre ports whose
neighbours are far longer or shorter: is D the mean of the two sides' D?"""

import numpy as np
from lab import *
from canonical import offset

L = lambda *p: np.array(p, float)
tab = lambda ha, k: offset(ha, (2.0,), k, N=128, P=1500 if ha < 50 else 6000)[0]
for a, h1 in ((1e-2, 0.7), (3e-3, 2.3), (2e-3, 7.6), (1e-3, 23)):
    for r in (3, 10):
        H1 = h1 * a
        H2 = r * H1
        n2 = max(3, round(0.24 / H2))
        n1 = round(n2 * H2 / H1)
        if n1 > 300:
            continue
        w = L((0, 0, 0), (0, n1 * H1, 0), (0, n1 * H1 + n2 * H2, 0))
        d = dict(wires=[w], n=[[n1, n2]], a=a)
        s = (0, n1 * H1)
        D = ((point(d, s) - drawn(d, s, 2 * a)) / unit(d, 0)).real
        p, q = tab(h1, "knot"), tab(r * h1, "knot")
        print(
            f"knot h/a {h1} | {r * h1:5.1f}: D {D:7.3f}  mean {(p + q) / 2:7.3f}  min-side {p:7.3f} max-side {q:7.3f}",
            flush=True,
        )
