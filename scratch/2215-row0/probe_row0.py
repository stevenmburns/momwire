"""momwire#2215: the theta = 0 row of the transmitted table at 28 MHz.

Score `TransmittedGrid.eval` on the theta = 0 row at the half-step mid-cells
of the ln R axis against `t_surfaces_direct` (direct quadrature at the same
point), per-surface relative (floor 1e-10 of the surface's own max) -- the
G-U3-8 metric. Also reports the residual's horizontal wavenumber on a dense
line, to name what the row carries that the lattice does not resolve.

    python probe_row0.py [R_TOP_WL] > row0.jsonl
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
KEYS = trans._SURF_KEYS_T
SOILS = {"A": (13.0, 0.005), "B": (20.0, 0.03), "C": (5.0, 0.001), "D": (3.0, 1e-4)}
CELLS = [
    ("A", 28.4e6, 0.3),
    ("A", 28.4e6, 0.05),
    ("C", 28.4e6, 0.05),
    ("C", 28.4e6, 0.3),
    ("A", 7.0e6, 0.15),
    ("C", 7.0e6, 0.15),
]


def medium(soil, f):
    er, sg = SOILS[soil]
    om = 2.0 * math.pi * f
    return complex(er, -sg / (om * EPS0)), om / C0, om


def rel(got, ref):
    worst, where, at = 0.0, None, None
    for k in KEYS:
        r = np.abs(np.asarray(ref[k]))
        live = r >= 1e-10 * max(float(r.max()), 1e-300)
        e = np.zeros_like(r)
        e[live] = np.abs(np.asarray(got[k]) - np.asarray(ref[k]))[live] / r[live]
        i = int(np.argmax(e))
        if e[i] > worst:
            worst, where, at = float(e[i]), k, i
    return worst, where, at


def main():
    r_top = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    for soil, f, zp in CELLS:
        et, kp, om = medium(soil, f)
        lam_p = 2 * math.pi / kp
        t0 = time.perf_counter()
        g = trans.TransmittedGrid(et, kp, r_top * lam_p, zp, zp, rtol=1e-9, omega=om)
        t_fill = time.perf_counter() - t0
        lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
        mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
        mid = mid[(mid >= g.r_min) & (mid <= g.r_max)]
        th = np.full_like(mid, g.th_min)
        got = g.eval(mid, th, -zp)
        ref = trans.t_surfaces_direct(
            et,
            kp,
            mid * math.cos(g.th_min),
            mid * math.sin(g.th_min),
            -zp,
            rtol=1e-9,
            omega=om,
        )
        rec = {
            "cell": f"{soil}/{f / 1e6:g}MHz",
            "zp": zp,
            "r_top_wl": r_top,
            "dlnr": g.dlnr,
            "n_r": g.n_r,
            "n_th": g.n_th,
            "nodes": g.nodes,
            "fill_s": round(t_fill, 2),
            "th_min_deg": math.degrees(g.th_min),
        }
        bands = {}
        for lo, hi in (
            (0.001, 0.1),
            (0.1, 0.5),
            (0.5, 1.0),
            (1.0, 2.0),
            (2.0, 3.0),
            (3.0, 5.0),
            (5.0, 8.0),
        ):
            s = (mid >= lo * lam_p) & (mid < hi * lam_p)
            if not s.any():
                continue
            w, k, i = rel({q: got[q][s] for q in KEYS}, {q: ref[q][s] for q in KEYS})
            bands[f"[{lo:g},{hi:g})"] = [
                float(f"{w:.3g}"),
                k,
                round(float(mid[s][i] / lam_p), 3),
            ]
        rec["row0_rmid"] = bands
        km = below.k_medium(et, kp)
        rec["k_m_over_k_p"] = [round(km.real / kp, 4), round(km.imag / kp, 4)]
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
