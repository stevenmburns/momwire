"""Pointwise ground-part error vs h = z + z_wire_centre (api route), to locate a band edge."""

import sys
import numpy as np
import truth as T
import api_check as A
from momwire import _near_readout as NR

rho = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
T.RHO = rho
eps_t = T.EC
ground = NR.NearGround("compose", 0.0, eps_t, (eps_t - 1) / (eps_t + 1))
free = NR.NearGround("free")
zb, top = 7.0, 9.65
zc, cur = T.currents(f"w1_somm_zb{zb:g}_t{top:g}.bs2.out")
els, mz, mdl = A.elements(zb, top, zc, cur)
zo = np.arange(0.05, 20.0, 0.05)
pts = np.c_[np.zeros_like(zo), np.full_like(zo, rho), zo]
gp = NR.near_field_at(pts, els, T.K, 5e-4, False, ground, T.W) - NR.near_field_at(
    pts, els, T.K, 5e-4, False, free, T.W
)
rr = T.reflected(zo, mz, mdl)
e = abs(gp[:, 2] - rr[0]) / np.max(abs(rr[0]))
h = zo + 0.5 * (zb + top)
for a in np.arange(8, 28, 0.5):
    m = (h >= a) & (h < a + 0.5)
    if m.any():
        print(
            f"h {a:5.1f}  h/lambda {a / T.LAM:5.3f}  max|dEz|/max|Ez_r| {e[m].max():.1e}"
        )
