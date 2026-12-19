"""momwire#2215: table size and fill time per cell (cold, in-process)."""

import json
import math
import sys
import time
from momwire import _sommerfeld_transmitted as trans

C0 = 299792458.0
E0 = 8.8541878128e-12
for spec in sys.argv[1:]:
    er, sg, fm, zp, rt = (float(x) for x in spec.split(","))
    om = 2 * math.pi * fm * 1e6
    kp = om / C0
    et = complex(er, -sg / (om * E0))
    lam = 2 * math.pi / kp
    t0 = time.perf_counter()
    g = trans.TransmittedGrid(et, kp, rt * lam, zp, zp, rtol=1e-9, omega=om)
    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "cell": spec,
                "n_r": g.n_r,
                "n_th": g.n_th,
                "n_zp": g.n_zp,
                "subdiv": [getattr(g, "r_subdiv", 1), getattr(g, "th_subdiv", 1)],
                "bytes": int(g._vals.nbytes),
                "fill_s": round(dt, 2),
            }
        ),
        flush=True,
    )
