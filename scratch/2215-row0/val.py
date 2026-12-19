"""momwire#2215: validate the shipped rule. Build the table exactly as the
live tree lays it (no patching) and score `eval` against `t_surfaces_direct`
at (a) every ln R half-step mid-cell on every theta row <= 20 deg and every
2nd row above, and (b) every theta half-step mid-cell at every ln R node
(every r_subdiv-th), per-surface relative with a null floor of 1e-3 of that
surface's max along the scored line and 1e-8 of its global max. The near band
R < 0.01 lambda_p is reported apart (G-U3-8 pins it at 5e-3).

    python val.py ER SIGMA F_MHZ ZP R_TOP_WL
"""

import json
import math
import sys
import time
import numpy as np
from momwire import _sommerfeld_transmitted as trans

C0 = 299792458.0
E0 = 8.8541878128e-12
FL = 1e-3
er, sg, fm, zp, rtop = (float(x) for x in sys.argv[1:6])
om = 2 * math.pi * fm * 1e6
kp = om / C0
et = complex(er, -sg / (om * E0))
lam = 2 * math.pi / kp
t0 = time.perf_counter()
g = trans.TransmittedGrid(et, kp, rtop * lam, zp, zp, rtol=1e-9, omega=om)
fill = time.perf_counter() - t0
lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
thn = g.th0 + g.dth * np.arange(g.n_th)


def score(R, T, line_axis):
    got = g.eval(R.ravel(), T.ravel(), -zp)
    ref = trans.t_surfaces_direct(
        et,
        kp,
        np.maximum((R * np.cos(T)).ravel(), 0.0),
        np.maximum((R * np.sin(T)).ravel(), 0.0),
        -zp,
        rtol=1e-9,
        omega=om,
    )
    err = np.zeros(R.shape)
    for k in trans._SURF_KEYS_T:
        a = np.abs(np.asarray(ref[k])).reshape(R.shape)
        d = np.abs(np.asarray(got[k]) - np.asarray(ref[k])).reshape(R.shape)
        mx = a.max(axis=line_axis, keepdims=True)
        err = np.maximum(err, d / np.maximum(a, np.maximum(FL * mx, 1e-8 * a.max())))
    return err


# (a) ln R mid-cells
mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
mid = mid[(mid >= g.r_min) & (mid <= g.r_max)]
rows = [j for j in range(g.n_th) if thn[j] <= math.radians(20.0) or j % 2 == 0]
R, T = np.meshgrid(mid, thn[rows], indexing="ij")
ea = score(R, T, 0)
far = mid >= 0.01 * lam
ia, ja = np.unravel_index(np.argmax(np.where(far[:, None], ea, -1)), ea.shape)
# (b) theta mid-cells
rn = np.exp(lnr)
rn = rn[(rn >= max(g.r_min, 0.01 * lam)) & (rn <= g.r_max)][:: g.r_subdiv]
tm = 0.5 * (thn[:-1] + thn[1:])
R2, T2 = np.meshgrid(rn, tm, indexing="ij")
eb = score(R2, T2, 1)
ib, jb = np.unravel_index(np.argmax(eb), eb.shape)
print(
    json.dumps(
        {
            "er": er,
            "sigma": sg,
            "f_MHz": fm,
            "zp": zp,
            "r_top_wl": rtop,
            "n": g.r_subdiv,
            "m": g.th_subdiv,
            "n_r": g.n_r,
            "n_th": g.n_th,
            "fill_s": round(fill, 2),
            "R_worst": float(f"{ea[far].max():.3g}"),
            "R_at": [
                round(float(mid[ia] / lam), 3),
                round(math.degrees(thn[rows][ja]), 3),
            ],
            "row0": float(f"{ea[far, 0].max():.3g}"),
            "near_band": float(f"{ea[~far].max():.3g}") if (~far).any() else None,
            "T_worst": float(f"{eb.max():.3g}"),
            "T_at": [round(float(rn[ib] / lam), 3), round(math.degrees(tm[jb]), 3)],
        }
    ),
    flush=True,
)
