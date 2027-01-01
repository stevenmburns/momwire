"""Cold eager SommerfeldGrid fills and single evaluations, one package per
process (PYTHONPATH picks it). usage: grid_time.py ref.json -> one JSON line."""

import json
import math
import os
import sys
import time

os.environ["MOMWIRE_SOMM_CACHE"] = "0"

import numpy as np  # noqa: E402

import momwire  # noqa: E402
from momwire import _sommerfeld as sm  # noqa: E402

K2 = 2.0 * math.pi
pts = [p for p in json.load(open(sys.argv[1]))["points"] if p["rho"] >= 2.0 * p["h"]]
grounds = {p["ground"]: complex(*p["eps_t"]) for p in pts}
out = {"file": momwire.__file__, "grid": {}, "eval_us": {}}
for name, eps_t in grounds.items():
    for r1_max in (0.5, 5.0):
        t0 = time.perf_counter()
        sm.SommerfeldGrid(eps_t, K2, r1_max)
        out["grid"][f"{name} {r1_max:g}"] = time.perf_counter() - t0
for r1 in sorted({p["r1_wl"] for p in pts}):
    sel = [p for p in pts if p["r1_wl"] == r1]
    best = np.inf
    for _ in range(5):
        t0 = time.perf_counter()
        for p in sel:
            sm._six_integrals_batch(
                complex(*p["eps_t"]), K2, np.array([p["rho"]]), np.array([p["h"]]), 1e-6
            )
        best = min(best, time.perf_counter() - t0)
    out["eval_us"][f"{r1:g}"] = best / len(sel) * 1e6
print(json.dumps(out))
