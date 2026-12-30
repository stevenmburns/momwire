"""Independent direct-Sommerfeld check of a near field over a lossy half-space.

One vertical wire's PRINTED segment currents (linear between segment centres,
zero at the wire ends) radiate; the field along x=0, y=6 m is computed as

  direct:  closed-form Hertzian-dipole fields of the current elements,
  ground:  the reflected-field Sommerfeld integrals, by direct quadrature,

        Pz^r  = Idl/(4 pi j w eps0) Int R l/g2 e^{-g2 (z+z')} J0(l rho) dl
        Ez^r  = Idl/(4 pi j w eps0) Int R l^3/g2 e^{-g2 h} J0(l rho) dl  [(k^2+dz^2)Pz]
        Erho^r= Idl/(4 pi j w eps0) Int R l^2    e^{-g2 h} J1(l rho) dl  [dz drho Pz]
        Hphi^r= Idl/(4 pi)          Int R l^2/g2 e^{-g2 h} J1(l rho) dl  [-jw eps0 drho Pz]

  with h = z+z', g2 = sqrt(l^2-k^2), g1 = sqrt(l^2-eps_c k^2), and the TM
  coefficient R = (eps_c g2 - g1)/(eps_c g2 + g1).  R = 1 must reproduce the
  image elements at -z' for every component (printed as the integrator check).

The ENGINE's ground part is its NE/NH (Sommerfeld deck) minus the direct field
of the engine's OWN printed currents, compared with the integral over those same
currents, so a current difference between engines cannot masquerade as a
ground-field error.  On the line x=0, y=6: E_rho = EY, H_phi = -HX.

Usage: python truth.py <suffix> [<suffix> ...]   e.g. bs2 razor2p sg
reads w1_somm_<case>.<suffix>.out (and w1_free_<case>.<suffix>.out if present).
Constants are NEC's: c = 299.8 MHz*m, eps_c = eps_r - j sigma lambda 59.96.
"""

import cmath
import math
import os
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import j0, j1

C = 299.8e6
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C * C)
F = 28.57e6
W = 2 * np.pi * F
K = W / C
LAM = C / F
EC = 13.0 - 1j * 0.005 / (W * EPS0)
RHO = 6.0
CASES = ((7.0, 9.65), (4.0, 9.65), (4.0, 6.65))
JE = 1 / (4 * np.pi * 1j * W * EPS0)


def table(path, title):
    """Rows (xyz, [Fx, Fy, Fz]) of the first table headed ``title``."""
    rows, on = [], False
    for line in open(path):
        if title in line:
            on = True
            continue
        if on:
            p = line.split()
            if len(p) == 9:
                try:
                    v = list(map(float, p))
                except ValueError:
                    continue
                f = [
                    v[3 + 2 * i] * cmath.exp(1j * math.radians(v[4 + 2 * i]))
                    for i in range(3)
                ]
                rows.append((v[:3], f))
            elif rows and not p:
                break
    return rows


def currents(path):
    z, cur, on = [], [], False
    for line in open(path):
        if "Wire Currents" in line:
            on = True
            continue
        p = line.split()
        if on and len(p) == 10 and p[0].isdigit():
            z.append(float(p[4]) * LAM)
            cur.append(float(p[6]) + 1j * float(p[7]))
        elif on and z and not p:
            break
    return np.array(z), np.array(cur)


def sources(z, cur, zb, top, ng=6):
    zz = np.r_[zb, z, top]
    ii = np.r_[0, cur, 0]
    x, wq = leggauss(ng)
    zs = np.concatenate(
        [0.5 * (b - a) * x + 0.5 * (b + a) for a, b in zip(zz[:-1], zz[1:])]
    )
    ws = np.concatenate([0.5 * (b - a) * wq for a, b in zip(zz[:-1], zz[1:])])
    return zs, (np.interp(zs, zz, ii.real) + 1j * np.interp(zs, zz, ii.imag)) * ws


def direct(zo, zs, idl, sign=1.0):
    """(Ez, Erho, Hphi) of z-directed elements at zo (sign=-1: their images)."""
    dz = zo[:, None] - sign * zs[None, :]
    r = np.sqrt(dz**2 + RHO**2)
    g = np.exp(-1j * K * r) / r
    g1 = -(1j * K + 1 / r) * g  # dg/dr
    g2 = ((1j * K + 1 / r) ** 2 + 1 / r**2) * g  # d2g/dr2
    dzz = g2 * (dz / r) ** 2 + g1 * (1 / r - dz**2 / r**3)
    drz = (RHO * dz / r**2) * (g2 - g1 / r)
    ez = JE * (K * K * g + dzz) @ idl
    er = JE * drz @ idl
    hp = (-(RHO / r) * g1 / (4 * np.pi)) @ idl
    return ez, er, hp


def lam_nodes(nt=600, nu=600, umax=9.0):
    """lambda nodes on [0,k] (l = k sin t) and [k,inf) (l = k cosh u); dl and g2."""
    x, wt = leggauss(nt)
    t = 0.25 * np.pi * (x + 1)
    wt = 0.25 * np.pi * wt
    x, wu = leggauss(nu)
    u = 0.5 * umax * (x + 1)
    wu = 0.5 * umax * wu
    lam = np.r_[K * np.sin(t), K * np.cosh(u)]
    g2 = np.r_[1j * K * np.cos(t), K * np.sinh(u)]
    dl = np.r_[K * np.cos(t) * wt, K * np.sinh(u) * wu]
    return lam, g2, dl


def reflected(zo, zs, idl, rone=False):
    lam, g2, dl = lam_nodes()
    if rone:
        R = np.ones_like(lam)
    else:
        g1 = np.sqrt(lam**2 - EC * K * K + 0j)
        R = (EC * g2 - g1) / (EC * g2 + g1)
    src = np.exp(-np.outer(zs, g2)).T @ idl
    obs = np.exp(-np.outer(zo, g2))
    base = R * dl * src
    ez = JE * obs @ (base * lam**3 / g2 * j0(lam * RHO))
    er = JE * obs @ (base * lam**2 * j1(lam * RHO))
    hp = obs @ (base * lam**2 / g2 * j1(lam * RHO)) / (4 * np.pi)
    return ez, er, hp


COMPS = ("Ez", "Erho", "Hphi")


def engine_fields(path):
    ne = table(path, "NEAR ELECTRIC FIELDS")
    nh = table(path, "NEAR MAGNETIC FIELDS")
    zo = np.array([p[0][2] for p in ne])
    ez = np.array([p[1][2] for p in ne])
    er = np.array([p[1][1] for p in ne])
    hp = -np.array([p[1][0] for p in nh]) if nh else None
    return zo, (ez, er, hp)


def check(suffix, band_edges=(0, 10, 13, 15.5, 18, 22)):
    print(f"== {suffix}")
    for zb, top in CASES:
        tag = f"zb{zb:g}_t{top:g}"
        path = f"w1_somm_{tag}.{suffix}.out"
        if not os.path.exists(path):
            continue
        zc, cur = currents(path)
        zs, idl = sources(zc, cur, zb, top)
        zo, eng = engine_fields(path)
        d = direct(zo, zs, idl)
        img = direct(zo, zs, idl, sign=-1.0)
        r1 = reflected(zo, zs, idl, rone=True)
        rr = reflected(zo, zs, idl)
        chk = max(np.max(abs(a - b)) / np.max(abs(b)) for a, b in zip(r1, img))
        free = f"w1_free_{tag}.{suffix}.out"
        print(
            f" {tag}  (R=1 image check {chk:.1e}; wire centre {0.5 * (zb + top):.3f} m)"
        )
        h = zo + 0.5 * (zb + top)
        for i, name in enumerate(COMPS):
            if eng[i] is None:
                print(f"   {name:5s} not served")
                continue
            gpart = eng[i] - d[i]
            err = gpart - rr[i]
            l2 = np.linalg.norm(err) / np.linalg.norm(rr[i])
            scale = np.max(abs(rr[i]))
            j = int(np.argmax(abs(err)))
            pt = abs(err) / np.maximum(abs(rr[i]), 1e-300)
            jp = int(np.argmax(pt))
            tot = np.linalg.norm(eng[i] - (d[i] + rr[i])) / np.linalg.norm(d[i] + rr[i])
            line = (
                f"   {name:5s} ground rel L2 {l2:.2e} | worst |d|/max {abs(err[j]) / scale:.2e} @ z={zo[j]:.2f}"
                f" | worst pointwise {pt[jp]:.2e} @ z={zo[jp]:.2f} | total rel L2 {tot:.2e}"
            )
            if os.path.exists(free):
                zf, curf = currents(free)
                zsf, idf = sources(zf, curf, zb, top)
                _, engf = engine_fields(free)
                if engf[i] is not None:
                    df = direct(zo, zsf, idf)[i]
                    line += f" | free-deck direct {np.linalg.norm(engf[i] - df) / np.linalg.norm(df):.2e}"
            print(line)
            prof = []
            for a, b in zip(band_edges[:-1], band_edges[1:]):
                m = (h >= a) & (h < b)
                if m.any():
                    prof.append(
                        f"h[{a:g},{b:g}) {np.linalg.norm(err[m]) / np.linalg.norm(rr[i][m]):.1e}"
                    )
            print("         height profile (h = z + wire centre): " + "  ".join(prof))


if __name__ == "__main__":
    for s in sys.argv[1:] or ("razor2p", "bs2", "sg"):
        check(s)
