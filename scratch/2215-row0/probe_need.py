"""momwire#2215: the ln R subdivision each (ground, frequency, depth, reach)
actually needs for every theta row to hold 1e-3 at its ln R mid-cells.

For n in a ladder, build the table with Delta ln R = 0.1 / n (module constant
patched in-process) and score `eval` at EVERY ln R half-step mid-cell on the
rows theta <= 20 deg (and every 4th row above), against `t_surfaces_direct`,
per-surface relative with a NULL FLOOR: the denominator is never below 1e-4
of that surface's own max on that row (`worst`), so a surface passing through
a deep null is scored of its scale there rather than against a vanishing
quantity; `worst_raw` is the same with the G-U3-8 floor 1e-10. The near band
R < 0.01 lambda_p is reported apart (its pinned TzV null, G-U3-8).

    python probe_need.py SOIL_ER SOIL_SIGMA F_MHZ ZP R_TOP_WL
"""

import json
import math
import sys
import time

import numpy as np

from momwire import _sommerfeld_below as below
from momwire import _sommerfeld_transmitted as trans

C0 = 299792458.0
EPS0 = 8.8541878128e-12
LADDER = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
BAR = 1e-3
NULL_FLOOR = float(__import__("os").environ.get("NULL_FLOOR", "1e-4"))


def score(g, et, kp, om, zp, lam):
    lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
    mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
    mid = mid[(mid >= g.r_min) & (mid <= g.r_max)]
    thn = g.th0 + g.dth * np.arange(g.n_th)
    rows = [j for j in range(g.n_th) if thn[j] <= math.radians(20.0) or j % 4 == 0]
    R, T = np.meshgrid(mid, thn[rows], indexing="ij")
    got = g.eval(R.ravel(), T.ravel(), -zp)
    h = below.Health()
    ref = trans.t_surfaces_direct(
        et,
        kp,
        (R * np.cos(T)).ravel(),
        (R * np.sin(T)).ravel(),
        -zp,
        rtol=1e-9,
        omega=om,
        health=h,
    )
    err = np.zeros(R.shape)
    raw = np.zeros(R.shape)
    for k in trans._SURF_KEYS_T:
        a = np.abs(np.asarray(ref[k])).reshape(R.shape)
        d = np.abs(np.asarray(got[k]) - np.asarray(ref[k])).reshape(R.shape)
        mx = a.max(axis=0, keepdims=True)
        live = a >= 1e-10 * mx
        raw = np.maximum(raw, np.where(live, d / np.where(live, a, 1.0), 0.0))
        err = np.maximum(
            err, d / np.maximum(a, np.maximum(NULL_FLOOR * mx, 1e-8 * a.max()))
        )
    near = mid < 0.01 * lam
    far = ~near
    i, j = np.unravel_index(np.argmax(np.where(far[:, None], err, -1)), err.shape)
    return {
        "worst": float(f"{err[far].max():.3g}"),
        "worst_raw": float(f"{raw[far].max():.3g}"),
        "at_R_wl": round(float(mid[i] / lam), 3),
        "at_th_deg": round(math.degrees(thn[rows][j]), 3),
        "row0": float(f"{err[far, 0].max():.3g}"),
        "near_band": float(f"{err[near].max():.3g}") if near.any() else None,
        "ref_nonconv": h.nonconvergent,
    }


def main():
    er, sg, fm, zp, rtop = (float(x) for x in sys.argv[1:6])
    om = 2 * math.pi * fm * 1e6
    et = complex(er, -sg / (om * EPS0))
    kp = om / C0
    lam = 2 * math.pi / kp
    km = below.k_medium(et, kp)
    rec = {
        "er": er,
        "sigma": sg,
        "f_MHz": fm,
        "zp": zp,
        "r_top_wl": rtop,
        "km/kp": [round(km.real / kp, 4), round(km.imag / kp, 4)],
        "runs": [],
    }
    base = trans._R_STEP_LOG
    try:
        for n in LADDER:
            trans._R_STEP_LOG = base / n
            t0 = time.perf_counter()
            g = trans.TransmittedGrid(et, kp, rtop * lam, zp, zp, rtol=1e-9, omega=om)
            dt = time.perf_counter() - t0
            s = score(g, et, kp, om, zp, lam)
            s.update({"n": n, "n_r": g.n_r, "n_th": g.n_th, "fill_s": round(dt, 2)})
            rec["runs"].append(s)
            if s["worst"] <= 0.5 * BAR:
                break
    finally:
        trans._R_STEP_LOG = base
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
