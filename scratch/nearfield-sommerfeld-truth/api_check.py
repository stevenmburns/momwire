"""Below the printout floor: momwire's near-field composition called directly
on a KNOWN current, against truth.py's integrals over the same current.

The printout route (truth.py) is floored near 1e-3 by the printed currents
(five digits, linear interpolation between segment centres) -- the PEC
control in README.md shows the same floor with no Sommerfeld term at all.
Here the current is fixed (a printed bs2 current, taken as exact and
piecewise linear), resampled into fine elements, and handed to
`_near_readout.near_field_at` over the composed ground and over free space;
their difference is momwire's ground part (C2*image + remainder), compared
with truth.py's `reflected` over the identical current.

Usage: python api_check.py [rho ...]   (default 6); z runs 0.05..zmax m.
"""

import sys

import numpy as np

import truth as T
from momwire import _near_readout as NR

ZMAX = 40.0
SUB = 16  # fine elements per printed segment


def elements(zb, top, zc, cur):
    zz = np.r_[zb, zc, top]
    ii = np.r_[0, cur, 0]
    nodes_z = np.linspace(zb, top, (len(zc)) * SUB + 1)
    mid_z = 0.5 * (nodes_z[1:] + nodes_z[:-1])
    dl = np.diff(nodes_z)
    i_mid = np.interp(mid_z, zz, ii.real) + 1j * np.interp(mid_z, zz, ii.imag)
    n = len(mid_z)
    mid = np.c_[np.zeros(n), np.zeros(n), mid_z]
    moment = np.c_[np.zeros(n), np.zeros(n), i_mid * dl].astype(complex)
    nodes = np.c_[np.zeros(n + 1), np.zeros(n + 1), nodes_z]
    padded = np.r_[0, i_mid, 0]
    delta = padded[:-1] - padded[1:]
    return (mid, moment, nodes, delta), mid_z, i_mid * dl


def run(rho):
    T.RHO = rho
    eps_t = T.EC
    ground = NR.NearGround("compose", 0.0, eps_t, (eps_t - 1) / (eps_t + 1))
    free = NR.NearGround("free")
    zo = np.arange(0.05, ZMAX + 1e-9, 0.05)
    pts = np.c_[np.zeros_like(zo), np.full_like(zo, rho), zo]
    for zb, top in T.CASES:
        tag = f"zb{zb:g}_t{top:g}"
        zc, cur = T.currents(f"w1_somm_{tag}.bs2.out")
        els, mz, mdl = elements(zb, top, zc, cur)
        out = []
        for magnetic in (False, True):
            g = NR.near_field_at(pts, els, T.K, 5e-4, magnetic, ground, T.W)
            f = NR.near_field_at(pts, els, T.K, 5e-4, magnetic, free, T.W)
            gp = g - f
            out.append(gp)
        # truth over the identical fine elements (midpoint moments)
        rr = T.reflected(zo, mz, mdl)
        r1 = T.reflected(zo, mz, mdl, rone=True)
        img = T.direct(zo, mz, mdl, sign=-1.0)
        chk = max(np.max(abs(a - b)) / np.max(abs(b)) for a, b in zip(r1, img))
        mw = (out[0][:, 2], out[0][:, 1], -out[1][:, 0])
        h = zo + 0.5 * (zb + top)
        print(f"rho={rho:g} {tag}  (truth R=1 image check {chk:.1e})")
        for i, name in enumerate(T.COMPS):
            err = mw[i] - rr[i]
            l2 = np.linalg.norm(err) / np.linalg.norm(rr[i])
            pt = abs(err) / np.maximum(abs(rr[i]), 1e-300)
            j = int(np.argmax(pt))
            prof = []
            for a, b in ((0, 10), (10, 15.5), (15.5, 20), (20, 30), (30, 52)):
                m = (h >= a) & (h < b)
                if m.any():
                    prof.append(
                        f"[{a:g},{b:g}) {np.linalg.norm(err[m]) / np.linalg.norm(rr[i][m]):.1e}"
                    )
            print(
                f"  {name:5s} rel L2 {l2:.2e} | worst pointwise {pt[j]:.2e} @ z={zo[j]:.2f} | h bands "
                + " ".join(prof)
            )


if __name__ == "__main__":
    for r in [float(x) for x in sys.argv[1:]] or [6.0]:
        run(r)
