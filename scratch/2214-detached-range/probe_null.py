"""momwire#2214: where the 28 MHz grazing TphiH error sits, and whether it
is a null of the surface (relative metric vs a vanishing quantity) or a
resolution failure. Prints the worst points with |ref| against the
surface's max over the same R row."""

import math
import sys

import numpy as np

from momwire import _sommerfeld_transmitted as trans
from probe_accuracy import medium

soil, f, zp, rtop = (
    sys.argv[1],
    float(sys.argv[2]),
    float(sys.argv[3]),
    float(sys.argv[4]),
)
trans._R_CAP_LAMBDA_P = rtop
et, kp, om = medium(soil, f)
lam_p = 2 * math.pi / kp
g = trans.TransmittedGrid(et, kp, rtop * lam_p, zp, zp, rtol=1e-9, omega=om)
lnr = g.lnr0 + g.dlnr * np.arange(g.n_r)
thn = g.th0 + g.dth * np.arange(g.n_th)
r_mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
r_mid = r_mid[(r_mid >= 0.5 * lam_p) & (r_mid <= rtop * lam_p)]
R, T = np.meshgrid(r_mid, thn, indexing="ij")
got = g.eval(R.ravel(), T.ravel(), -zp)
ref = trans.t_surfaces_direct(
    et,
    kp,
    np.maximum(R * np.cos(T), 0).ravel(),
    np.maximum(R * np.sin(T), 0).ravel(),
    -zp,
    rtol=1e-9,
    omega=om,
)
for k in trans._SURF_KEYS_T:
    a = np.abs(ref[k]).reshape(R.shape)
    e = np.abs(got[k] - ref[k]).reshape(R.shape)
    rel = e / a
    rowmax = a.max(axis=1, keepdims=True)
    ofrow = e / rowmax
    i, j = np.unravel_index(np.argmax(rel), rel.shape)
    i2, j2 = np.unravel_index(np.argmax(ofrow), ofrow.shape)
    print(
        f"{k}: worst rel {rel[i, j]:.2e} at R={R[i, j] / lam_p:.3f} wl th={math.degrees(T[i, j]):.2f} "
        f"|ref|/rowmax={a[i, j] / rowmax[i, 0]:.2e};  worst of-row {ofrow[i2, j2]:.2e} at "
        f"R={R[i2, j2] / lam_p:.3f} th={math.degrees(T[i2, j2]):.2f}"
    )
