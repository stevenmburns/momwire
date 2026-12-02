"""momwire#2214 table cost by tabulated range, shipped code (no patching):
nodes, table bytes and fill wall time (C++ contour, this laptop, median of 3
fills) for one z' rung."""

import json
import math
import statistics
import time

from momwire import _sommerfeld_transmitted as trans
from probe_accuracy import medium

for soil, f, zp in (("A", 7.1e6, 0.3), ("A", 28.4e6, 0.3), ("A", 7.1e6, 0.02)):
    et, kp, om = medium(soil, f)
    lam = 2 * math.pi / kp
    for r_wl in (1.9, 2.0, 2.37, 3.0, 5.0, 8.0):
        key, top = trans.r_bucket(r_wl * lam, lam)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            g = trans.TransmittedGrid(et, kp, top * lam, zp, zp, rtol=1e-9, omega=om)
            ts.append(time.perf_counter() - t0)
        print(
            json.dumps(
                {
                    "cell": f"{soil}/{f / 1e6:g}MHz",
                    "zp": zp,
                    "deck_r_wl": r_wl,
                    "table_r_wl": top,
                    "n_r": g.n_r,
                    "n_th": g.n_th,
                    "nodes": g.nodes,
                    "bytes": g._vals.nbytes,
                    "fill_s": round(statistics.median(ts), 3),
                    "th_min_deg": round(math.degrees(g.th_min), 4),
                }
            ),
            flush=True,
        )
