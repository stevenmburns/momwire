"""momwire#2214: the transmitted table past 2 free-space wavelengths.

For each cell, build the table to `R_TOP` λ0 (the cap lifted in-process
only) and score `grid.eval` against `t_surfaces_direct` per surface, per
(R band, θ band), with the G-U3-8 metric (per-surface relative, floor 1e-10
of that surface's own max). Samples: both band edges, three random points,
AND the half-step mid-cells on both axes (the interpolant's worst place).
Also records the fill time, nodes and table bytes at 2 λ0 and at R_TOP.

    python probe_accuracy.py [R_TOP] > accuracy.json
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
R_TOP = float(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 8.0
R_BANDS = [(1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, R_TOP)]
TH_BANDS = [(0.0, 3.0), (3.0, 15.0), (15.0, 45.0), (45.0, 90.0)]
SOILS = {"A": (13.0, 0.005), "B": (20.0, 0.03), "C": (5.0, 0.001)}
CELLS = [
    ("A", 7.0e6, 0.15),
    ("B", 7.0e6, 0.15),
    ("C", 7.0e6, 0.15),
    ("A", 7.1e6, 0.3),
    ("A", 28.4e6, 0.3),
    ("C", 28.4e6, 0.05),
]


def medium(soil, f):
    er, sg = SOILS[soil]
    om = 2.0 * math.pi * f
    et = complex(er, -sg / (om * EPS0))
    kp = om / C0
    return et, kp, om


def per_surface_rel(got, ref, floor_rel=1e-10):
    worst, where = 0.0, None
    for k in KEYS:
        r = np.abs(np.asarray(ref[k]))
        live = r >= floor_rel * max(float(r.max()), 1e-300)
        if not live.any():
            continue
        e = float(
            np.max(np.abs(np.asarray(got[k]) - np.asarray(ref[k]))[live] / r[live])
        )
        if e > worst:
            worst, where = e, k
    return worst, where


def build(et, kp, om, r_wl, zp):
    lam_p = 2.0 * math.pi / kp
    h = below.Health()
    t0 = time.perf_counter()
    g = trans.TransmittedGrid(
        et, kp, r_wl * lam_p, zp, zp, rtol=1e-9, omega=om, health=h
    )
    dt = time.perf_counter() - t0
    return g, h, dt


def main():
    trans._R_CAP_LAMBDA_P = R_TOP  # in-process only: the probe's question
    rng = np.random.default_rng(2214)
    out = []
    for soil, f, zp in CELLS:
        et, kp, om = medium(soil, f)
        lam_p = 2.0 * math.pi / kp
        g2, h2, t2 = build(et, kp, om, 2.0, zp)
        g8, h8, t8 = build(et, kp, om, R_TOP, zp)
        rec = {
            "cell": f"{soil}/{f / 1e6:g}MHz",
            "zp": zp,
            "lam_p": lam_p,
            "cost": {
                "2": {
                    "nodes": g2.nodes,
                    "n_r": g2.n_r,
                    "n_th": g2.n_th,
                    "bytes": g2._vals.nbytes,
                    "fill_s": round(t2, 2),
                    "th_min_deg": math.degrees(g2.th_min),
                    "nonconv": h2.nonconvergent,
                },
                f"{R_TOP:g}": {
                    "nodes": g8.nodes,
                    "n_r": g8.n_r,
                    "n_th": g8.n_th,
                    "bytes": g8._vals.nbytes,
                    "fill_s": round(t8, 2),
                    "th_min_deg": math.degrees(g8.th_min),
                    "nonconv": h8.nonconvergent,
                },
            },
            "bands": {},
        }
        g = g8
        lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
        thn = g.th0 + g.dth * np.arange(g.n_th)
        for rb in R_BANDS:
            rlo, rhi = rb[0] * lam_p, min(rb[1] * lam_p, g.r_max)
            mid_r = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
            mid_r = mid_r[(mid_r >= rlo) & (mid_r <= rhi)]
            for tb in TH_BANDS:
                tlo = max(tb[0], math.degrees(g.th_min))
                thi = tb[1]
                mid_t = 0.5 * (thn[:-1] + thn[1:])
                mid_t = mid_t[
                    (mid_t >= math.radians(tlo)) & (mid_t <= math.radians(thi))
                ]
                rq = np.concatenate(
                    [
                        [rlo, rhi],
                        np.exp(rng.uniform(math.log(rlo), math.log(rhi), 3)),
                        mid_r[:: max(1, len(mid_r) // 4)],
                    ]
                )
                tq = np.concatenate(
                    [
                        np.radians([tlo, thi]),
                        np.radians(rng.uniform(tlo, thi, 3)),
                        mid_t[:: max(1, len(mid_t) // 3)],
                    ]
                )
                R, T = np.meshgrid(rq, tq, indexing="ij")
                R, T = R.ravel(), T.ravel()
                got = g.eval(R, T, -zp)
                hd = below.Health()
                ref = trans.t_surfaces_direct(
                    et,
                    kp,
                    np.maximum(R * np.cos(T), 0.0),
                    np.maximum(R * np.sin(T), 0.0),
                    -zp,
                    rtol=1e-9,
                    omega=om,
                    health=hd,
                )
                w, k = per_surface_rel(got, ref)
                rec["bands"][f"R[{rb[0]:g},{rb[1]:g})_th[{tb[0]:g},{tb[1]:g})"] = {
                    "worst": w,
                    "on": k,
                    "n": int(R.size),
                    "ref_nonconv": hd.nonconvergent,
                }
        print(json.dumps(rec), flush=True)
        out.append(rec)


if __name__ == "__main__":
    main()
