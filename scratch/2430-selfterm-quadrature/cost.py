"""momwire#2430 cost: construct + compute_impedance wall time at each same-edge
order, best of 3, on a thin whip-like dipole and on the fat loop."""

import json
import time
import warnings

import numpy as np

from ladder import build

CASES = (
    ("dipole", 0.1e-3, 320, "thin dipole a=0.1mm, 320 segs, h/a 15.6"),
    ("loop", 5e-3, 64, "fat loop a=5mm, 4x64 segs, h/a 0.78"),
)
for geom, a, n, name in CASES:
    for solver in ("bs2", "bs2-ek0"):
        for q in (2, 4, 8, 16):
            best = 1e9
            for _ in range(3):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    t0 = time.perf_counter()
                    s = build(geom, solver, a, n, True, {"n_qp_pair_same_edge": q})
                    z, _ = s.compute_impedance()
                    best = min(best, time.perf_counter() - t0)
            print(
                json.dumps(
                    {
                        "case": name,
                        "solver": solver,
                        "qse": q,
                        "t_s": round(best, 4),
                        "z": str(complex(np.atleast_1d(z)[0])),
                    }
                ),
                flush=True,
            )
