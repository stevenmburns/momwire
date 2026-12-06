"""Where the reuse route's fill time goes, far on and off (momwire#2121).

usage: python reuse_profile.py DECK MHZ
Times `_sin_pair_reuse.evaluate` (class values, canonical frame),
`evaluate_near` (near pairs, original frame), `reduce_band` (gather + Φ→Z)
and counts the far-kernel calls, for one solve. Flags from the environment.
"""

import json
import sys
import time
import collections
import numpy as np
from momwire import _sin_pair_reuse as pr
from momwire.deck import build_solver, parse_nec2
from momwire import sinusoidal as sn

T = collections.Counter()
C = collections.Counter()


def wrap(mod, name):
    f = getattr(mod, name)

    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[name] += time.perf_counter() - t0
            C[name] += 1

    setattr(mod, name, w)


for n in ("evaluate", "evaluate_near", "reduce_band", "scatter", "shared"):
    wrap(pr, n)


class Acc:
    def __init__(self, a):
        self._a = a

    def __getattr__(self, n):
        f = getattr(self._a, n)
        if callable(f) and n.startswith("sinusoidal_"):

            def w(*a, **k):
                C["acc." + n] += 1
                t0 = time.perf_counter()
                try:
                    return f(*a, **k)
                finally:
                    T["acc." + n] += time.perf_counter() - t0

            return w
        return f


sn._acc = Acc(sn._acc)

model = parse_nec2(open(sys.argv[1]).read())
t0 = time.perf_counter()
s = build_solver(model, basis="sinusoidal", frequency_mhz=float(sys.argv[2])).solver
zin_, cur = s.compute_impedance()
z = np.concatenate(
    [
        np.atleast_1d(np.asarray(zin_, dtype=complex)),
        np.asarray(cur, dtype=complex).ravel(),
    ]
)
wall = time.perf_counter() - t0
print(
    json.dumps(
        {
            "wall": round(wall, 3),
            "zin": str(complex(z.ravel()[0])),
            "declined": getattr(s, "pair_reuse_declined", None),
            "census": {
                k: list(map(int, v))
                for k, v in getattr(s, "pair_reuse_census", {}).items()
            },
            "t": {k: round(v, 3) for k, v in T.items()},
            "n": dict(C),
        }
    )
)
