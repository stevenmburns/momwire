"""momwire#2214: which axis carries the interpolation error past 2 λ0.

On a table built to 8 λ0, score the grid at (R mid-step, θ on a node) and
(R on a node, θ mid-step) separately, per R band, θ < 15° (the bands that
missed in probe_accuracy). `DTH` (deg) overrides the θ step to test a finer
lattice: python probe_axis.py [DTH]
"""

import json
import math
import sys

import numpy as np

from momwire import _sommerfeld_transmitted as trans
from probe_accuracy import CELLS, R_BANDS, medium, per_surface_rel

DTH = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
R_TOP = 8.0


def main():
    trans._R_CAP_LAMBDA_P = R_TOP
    trans._DTH_DEG = DTH
    for soil, f, zp in CELLS:
        et, kp, om = medium(soil, f)
        lam_p = 2.0 * math.pi / kp
        g = trans.TransmittedGrid(et, kp, R_TOP * lam_p, zp, zp, rtol=1e-9, omega=om)
        lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
        thn = g.th0 + g.dth * np.arange(g.n_th)
        rec = {"cell": f"{soil}/{f / 1e6:g}MHz", "zp": zp, "dth": DTH, "nodes": g.nodes}
        for rb in R_BANDS:
            rn = np.exp(lnr)
            sel = (rn >= rb[0] * lam_p) & (rn <= rb[1] * lam_p)
            r_node = rn[sel]
            r_mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
            r_mid = r_mid[(r_mid >= rb[0] * lam_p) & (r_mid <= rb[1] * lam_p)]
            t_node = thn[thn <= math.radians(15.0)]
            t_mid = 0.5 * (thn[:-1] + thn[1:])
            t_mid = t_mid[t_mid <= math.radians(15.0)]
            for tag, rq, tq in (("R_mid", r_mid, t_node), ("th_mid", r_node, t_mid)):
                R, T = np.meshgrid(rq, tq, indexing="ij")
                R, T = R.ravel(), T.ravel()
                if R.size == 0:
                    continue
                got = g.eval(R, T, -zp)
                ref = trans.t_surfaces_direct(
                    et,
                    kp,
                    np.maximum(R * np.cos(T), 0.0),
                    np.maximum(R * np.sin(T), 0.0),
                    -zp,
                    rtol=1e-9,
                    omega=om,
                )
                w, k = per_surface_rel(got, ref)
                rec[f"R[{rb[0]:g},{rb[1]:g})_{tag}"] = [float(f"{w:.3g}"), k]
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
