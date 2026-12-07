"""Per-stage fill time of the sinusoidal Python route, reuse off / on.

    python stages_sin.py DECK [--freqs 6] [--reuse 0|1] [--dialect nec2]

Builds the deck's sinusoidal solver in this process, fills Z at `--freqs`
wavenumbers (the solver's k scaled by 1.00, 1.01, ...), and prints per-fill
wall and, with reuse, the time in the census, the class evaluation, the near
pairs and the fused reduce. The first fill pays the census.
"""

import argparse
import json
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("deck")
ap.add_argument("--freqs", type=int, default=6)
ap.add_argument("--reuse", type=int, default=1)
ap.add_argument("--dialect", default="nec2")
ap.add_argument("--basis", default="sinusoidal")
a = ap.parse_args()
os.environ["MOMWIRE_X_PAIR_REUSE"] = str(a.reuse)

from momwire import deck as dk  # noqa: E402
from momwire import _sin_pair_reuse as pr  # noqa: E402

acc = {}


def timed(name, fn):
    def w(*x, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*x, **kw)
        finally:
            acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0

    return w


for nm in (
    "evaluate",
    "evaluate_near",
    "evaluate_classes",
    "reduce_band",
    "shared",
    "scatter",
):
    setattr(pr, nm, timed(nm, getattr(pr, nm)))

m = dk.parse(open(a.deck).read(), a.dialect)
s = dk.build_solver(m, basis=a.basis).solver
geom = s._build_geometry()
k0 = s.k
rows = []
for i in range(a.freqs):
    acc.clear()
    k = k0 * (1.0 + 0.01 * i)
    t0 = time.perf_counter()
    s._assemble_Z(geom, k)
    wall = time.perf_counter() - t0
    rows.append(dict(i=i, wall=wall, **{kk: round(v, 4) for kk, v in acc.items()}))
    print(json.dumps(rows[-1]))
print("declined:", getattr(s, "pair_reuse_declined", None))
for blk, v in (getattr(s, "pair_reuse_census", {}) or {}).items():
    print("census", blk, v)
