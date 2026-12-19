"""momwire#2215: the theta subdivision each cell needs, on a table whose
ln R step already follows `r_subdivision`.

For m in a ladder, the theta steps `_DTH_DEG` / `_DTH_FAR_DEG` are divided by
m in-process; `eval` is scored at every theta half-step mid-cell (R on every
r_subdiv-th ln R node, R >= 0.01 lambda_p) against direct quadrature, null
floor 1e-4 of the surface's max over the row's theta line. Stops at 5e-4.
Run against a package snapshot carrying the ln R rule only.

    python probe_theta_need.py ER SIGMA F_MHZ ZP R_TOP_WL
"""

import json
import os
import math
import sys
import time
import numpy as np
from momwire import _sommerfeld_transmitted as trans

C0 = 299792458.0
E0 = 8.8541878128e-12
LADDER = (1, 2, 3, 4, 6, 8, 12, 16)

NULL_FLOOR = float(os.environ.get("NULL_FLOOR", "1e-4"))
er, sg, fm, zp, rtop = (float(x) for x in sys.argv[1:6])
om = 2 * math.pi * fm * 1e6
kp = om / C0
et = complex(er, -sg / (om * E0))
lam = 2 * math.pi / kp
d0, d1 = trans._DTH_DEG, trans._DTH_FAR_DEG
rec = {"er": er, "sigma": sg, "f_MHz": fm, "zp": zp, "r_top_wl": rtop, "runs": []}
for m in LADDER:
    trans._DTH_DEG, trans._DTH_FAR_DEG = d0 / m, d1 / m
    t0 = time.perf_counter()
    g = trans.TransmittedGrid(et, kp, rtop * lam, zp, zp, rtol=1e-9, omega=om)
    dt = time.perf_counter() - t0
    rn = np.exp(g.lnr0 + g.dlnr * np.arange(g.n_r))
    rn = rn[(rn >= max(g.r_min, 0.01 * lam)) & (rn <= g.r_max)][:: g.r_subdiv]
    thn = g.th0 + g.dth * np.arange(g.n_th)
    tm = 0.5 * (thn[:-1] + thn[1:])
    R, T = np.meshgrid(rn, tm, indexing="ij")
    got = g.eval(R.ravel(), T.ravel(), -zp)
    ref = trans.t_surfaces_direct(
        et,
        kp,
        (R * np.cos(T)).ravel(),
        (R * np.sin(T)).ravel(),
        -zp,
        rtol=1e-9,
        omega=om,
    )
    err = np.zeros(R.shape)
    for k in trans._SURF_KEYS_T:
        a = np.abs(np.asarray(ref[k])).reshape(R.shape)
        d = np.abs(np.asarray(got[k]) - np.asarray(ref[k])).reshape(R.shape)
        err = np.maximum(
            err, d / np.maximum(a, NULL_FLOOR * a.max(axis=1, keepdims=True))
        )
    i, j = np.unravel_index(np.argmax(err), err.shape)
    rec["runs"].append(
        {
            "m": m,
            "n_sub": g.r_subdiv,
            "n_r": g.n_r,
            "n_th": g.n_th,
            "worst": float(f"{err.max():.3g}"),
            "at_R_wl": round(float(rn[i] / lam), 3),
            "at_th_deg": round(math.degrees(tm[j]), 3),
            "fill_s": round(dt, 2),
        }
    )
    if err.max() <= 5e-4:
        break
print(json.dumps(rec), flush=True)
