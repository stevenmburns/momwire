"""Independent high-precision reference for momwire#2309 (REF-I).

Quantities: the six NEC-2 Sommerfeld lambda-integrals (theory manual eqs
148-153, D1/D2 of eqs 154-155) in the BESSEL form, and the four surfaces
I_rho^V, I_z^V, I_rho^H, I_phi^H (eqs 156-159) assembled from them exactly as
momwire's `iv_surfaces_direct` documents (inputs/outputs only were read).

    V22 = int_0^inf D2(l) exp(-g2 h) J0(l rho) l dl,   U22 = same with D1
    six = [d2V/drho2, d2V/dz2, d2V/drho dz, (1/rho) dV/drho, V, U]
    g_i = (l^2 - k_i^2)^(1/2), Re g >= 0, = +j sqrt(k^2 - l^2) for real l < k
    e^{+j w t}; eps_t = eps_r - j sigma/(w eps0); k1 = k2 sqrt(eps_t), Im k1 <= 0.

Route (deliberately NOT the evaluator's): no fig-13/fig-14 contour, no Hankel
form, no adaptive-bisection-plus-panel-tail.  Instead:

  path R ("real"):  the undeformed Sommerfeld path, the REAL lambda axis.
     [0, k2]  substituted l = k2 sin(phi)   (g2 = j k2 cos phi, exact)
     [k2, L]  substituted l = k2 cosh(u)    (g2 = k2 sinh u,   exact)
              - the 1/g2 branch-point singularity at k2 is removed
              analytically; split at Re k1.
     [L, oo)  real-axis tail: geometric chunks up to the first period, then
              intervals of length pi/rho summed with Levin-u extrapolation
              (or plain summation where exp(-l h) decays fast).
  path D ("deformed"): a polygon in the first quadrant
     0 -> 0.5 k2 + j b -> 1.25 Re k1 + 0.5 k2 + j b -> L2 (real), then the
     real-axis tail from L2 with a different offset and Levin-t.
     Both g's are analytic in the closed first quadrant with principal
     square roots (Im(l^2 - k^2) >= 0 there; Im k1^2 < 0), and the pole of
     1/(k1^2 g2 + k2^2 g1) lies below the axis, so R and D must agree.

D1, D2 in the single-denominator form (no subtraction of near-equal terms):
    D1 = 2 (k1^2 g2 - k2^2 g1) / [(g1+g2) g2 (k1^2+k2^2)]
    D2 = 2 k2^2 (k1^2-k2^2) / [(g1+g2)(k1^2 g2 + k2^2 g1) g2 (k1^2+k2^2)]
(derived here from eqs 154-155, and run at >= 40 digits anyway).

A 7th component carries the Sommerfeld identity
    int_0^inf (l/g2) exp(-g2 h) J0(l rho) dl = exp(-j k2 R)/R,  R = R1 here
through the same machinery at every point: an exact per-point check of the
path, the branch choice and the tail extrapolation.

Quadrature: vector Gauss-Legendre (mpmath nodes), 48 vs 96 points per
interval, adaptive bisection.  Everything at mp.dps = DPS.
"""

import json
import math
import sys
import time

import mpmath as mp
from mpmath.calculus.quadrature import GaussLegendre

EPS0 = 8.8541878128e-12
C_LIGHT = 299792458.0
MU0 = 4e-7 * math.pi
K2_REF = 2.0 * math.pi  # wavelength units, as momwire's normalized masters

_GL_CACHE = {}


def gl_nodes(degree):
    key = (degree, mp.mp.prec)
    if key not in _GL_CACHE:
        g = GaussLegendre(mp.mp)
        _GL_CACHE[key] = g.calc_nodes(degree, mp.mp.prec + 20)
    return _GL_CACHE[key]


class Problem:
    def __init__(self, eps_t, k2, rho, h):
        self.k2 = mp.mpf(k2)
        self.eps = mp.mpc(eps_t)
        k1 = self.k2 * mp.sqrt(self.eps)
        if mp.im(k1) > 0:
            k1 = mp.conj(k1)
        self.k1 = k1
        self.k1s = k1 * k1
        self.k2s = self.k2 * self.k2
        self.rho = mp.mpf(rho)
        self.h = mp.mpf(h)
        self.nevals = 0

    def comps(self, lam, g2=None):
        """7-vector of integrands at lam (g2 may be supplied exactly)."""
        self.nevals += 1
        k1s, k2s = self.k1s, self.k2s
        if g2 is None:
            g2 = mp.sqrt(lam * lam - k2s)
        g1 = mp.sqrt(lam * lam - k1s)
        s = k1s + k2s
        gg = g1 + g2
        d1 = 2 * (k1s * g2 - k2s * g1) / (gg * g2 * s)
        d2 = 2 * k2s * (k1s - k2s) / (gg * (k1s * g2 + k2s * g1) * g2 * s)
        e = mp.exp(-g2 * self.h)
        x = lam * self.rho
        if x == 0:
            j0, j1x = mp.mpf(1), mp.mpf(0.5)
        else:
            j0 = mp.besselj(0, x)
            j1x = mp.besselj(1, x) / x
        l2 = lam * lam
        l3 = l2 * lam
        c = d2 * e
        return [
            c * (j1x - j0) * l3,  # d2V/drho2: J0'' = J1/x - J0, times l^2
            c * g2 * g2 * j0 * lam,  # d2V/dz2
            c * g2 * (j1x * x) * l2,  # d2V/drho dz: (-g2)(-l J1)
            -c * j1x * l3,  # (1/rho) dV/drho
            c * j0 * lam,  # V
            d1 * e * j0 * lam,  # U
            lam / g2 * e * j0,  # Sommerfeld identity
        ]


NC = 7


def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


def gl_vec(fun, a, b, degree):
    """Vector GL of fun(t)->list over [a,b] (t real or complex endpoints)."""
    mid = (a + b) / 2
    half = (b - a) / 2
    acc = [mp.mpf(0)] * NC
    for x, w in gl_nodes(degree):
        v = fun(mid + half * x)
        wh = w * half
        acc = [s + wh * vi for s, vi in zip(acc, v)]
    return acc


def adapt(fun, a, b, scale, tol, depth=0):
    lo = gl_vec(fun, a, b, 5)  # 48 points
    hi = gl_vec(fun, a, b, 6)  # 96 points
    ok = all(abs(x - y) <= tol * sc for x, y, sc in zip(lo, hi, scale))
    if ok or depth >= 45:
        if not ok:
            adapt.unconverged += 1
        return hi
    m = (a + b) / 2
    return vadd(
        adapt(fun, a, m, scale, tol, depth + 1), adapt(fun, m, b, scale, tol, depth + 1)
    )


adapt.unconverged = 0


def near_real(P, scale, tol, L):
    """[0, L] on the real axis with exact g2 near the k2 branch point."""
    k2 = P.k2

    def fa(phi):  # l = k2 sin phi
        lam = k2 * mp.sin(phi)
        g2 = mp.j * k2 * mp.cos(phi)
        return [v * k2 * mp.cos(phi) for v in P.comps(lam, g2)]

    def fb(u):  # l = k2 cosh u
        lam = k2 * mp.cosh(u)
        g2 = k2 * mp.sinh(u)
        return [v * g2 for v in P.comps(lam, g2)]

    tot = adapt(fa, mp.mpf(0), mp.pi / 2, scale, tol)
    rk1 = mp.re(P.k1)
    knots = [mp.mpf(0)]
    if rk1 > k2 * 1.0001 and rk1 < L:
        knots.append(mp.acosh(rk1 / k2))
    knots.append(mp.acosh(L / k2))
    for a, b in zip(knots[:-1], knots[1:]):
        tot = vadd(tot, adapt(fb, a, b, scale, tol))
    return tot


def near_deformed(P, scale, tol, L2):
    k2 = P.k2
    rk1 = mp.re(P.k1)
    b = min(0.4 * k2, 0.5 / P.rho) if P.rho > 0 else 0.4 * k2
    pts = [mp.mpc(0), mp.mpc(0.5 * k2, b), mp.mpc(1.25 * rk1 + 0.5 * k2, b), mp.mpc(L2)]
    tot = [mp.mpf(0)] * NC
    for z0, z1 in zip(pts[:-1], pts[1:]):

        def f(t, z0=z0, z1=z1):
            return P.comps(t)

        # straight segment in complex lambda: parametrize directly
        tot = vadd(tot, adapt(f, z0, z1, scale, tol))
    return tot


def tail(P, scale, tol, L, offset_frac, variant, dps):
    """Real-axis tail [L, oo)."""
    f = P.comps
    rho, h = P.rho, P.h
    Pd = mp.pi / rho if rho > 0 else mp.inf
    tot = [mp.mpf(0)] * NC
    # geometric pre-chunks from L up to A
    if h > 0:
        A = max(L, min(Pd, 1 / h))
    else:
        A = max(L, Pd)
    if A > L:
        A = A * (1 + offset_frac)
        a = L
        while a < A:
            b = min(a * 2, A)
            tot = vadd(tot, adapt(f, a, b, scale, tol))
            a = b
    else:
        A = L
    delta = min(Pd, 2 / h) if h > 0 else Pd
    decays = h > 0 and h * delta >= 1
    info = {"A": float(A), "delta": float(delta), "mode": "sum" if decays else "levin"}
    if decays:
        a = A
        small = 0
        n = 0
        while True:
            t = adapt(f, a, a + delta, scale, tol)
            tot = vadd(tot, t)
            a += delta
            n += 1
            if all(abs(x) <= mp.mpf(10) ** (-dps - 2) * sc for x, sc in zip(t, scale)):
                small += 1
            else:
                small = 0
            if small >= 3 or n > 600:
                break
        info["n"] = n
        return tot, info
    # Levin on partial sums of period integrals
    nterms = 50 if dps <= 45 else 70
    psums = []
    s = [mp.mpf(0)] * NC
    a = A
    for _ in range(nterms):
        t = adapt(f, a, a + delta, scale, tol)
        s = vadd(s, t)
        psums.append(s)
        a += delta
    out = []
    errs = []
    for c in range(NC):
        seq = [ps[c] for ps in psums]
        L1 = mp.levin(method="levin", variant=variant)
        v1, e1 = L1.update_psum(seq)
        L2 = mp.levin(method="levin", variant=variant)
        v2, e2 = L2.update_psum(seq[:-10])
        out.append(v1)
        errs.append(float(abs(v1 - v2) / scale[c]))
    info["n"] = nterms
    info["levin_drift"] = max(errs)
    return vadd(tot, out), info


def six_ref(eps_t, k2, rho, h, dps, path):
    with mp.workdps(dps):
        P = Problem(eps_t, k2, rho, h)
        rk1 = mp.re(P.k1)
        # Scale: rough low-precision pass of the same route.
        R1 = mp.sqrt(P.rho**2 + P.h**2)
        if path == "R":
            L = 1.3 * rk1 + 3 * P.k2
        else:
            L = 1.6 * rk1 + 2 * P.k2
        with mp.workdps(20):
            sc0 = [mp.mpf(1) / R1**3] * NC
            Pr = Problem(eps_t, k2, rho, h)
            rough = vadd(
                near_real(Pr, sc0, mp.mpf(10) ** -8, L),
                tail(Pr, sc0, mp.mpf(10) ** -8, L, 0, "u", 20)[0],
            )
        scale = [max(abs(x), mp.mpf(10) ** -30 / R1**3) for x in rough]
        tol = mp.mpf(10) ** (-dps + 6)
        if path == "R":
            near = near_real(P, scale, tol, L)
            tl, info = tail(P, scale, tol, L, 0.0, "u", dps)
        else:
            near = near_deformed(P, scale, tol, L)
            tl, info = tail(P, scale, tol, L, 0.37, "t", dps)
        tot = vadd(near, tl)
        # Sommerfeld identity check, component 6 (h=z+z' -> R = R1)
        exact = mp.exp(-mp.j * P.k2 * R1) / R1
        info["somm_id_rel"] = float(abs(tot[6] - exact) / abs(exact))
        info["nevals"] = P.nevals
        return tot, info


def surfaces(six, eps_t, k2, r1, omega):
    k2 = mp.mpf(k2)
    k1s = k2 * k2 * mp.mpc(eps_t)
    k2s = k2 * k2
    c1 = -mp.j * mp.mpf(omega) * MU0 / (4 * mp.pi * k2s)
    v_rr, v_zz, v_rz, v_r1, v, u = six[:6]
    ph = mp.mpf(r1) * mp.exp(mp.j * k2 * mp.mpf(r1))
    return {
        "IrhoV": c1 * ph * k1s * v_rz,
        "IzV": c1 * ph * k1s * (v_zz + k2s * v),
        "IrhoH": c1 * ph * k2s * (v_rr + u),
        "IphiH": -c1 * ph * k2s * (v_r1 + u),
    }, c1


def s20(z):
    return [mp.nstr(mp.re(z), 25), mp.nstr(mp.im(z), 25)]


GROUNDS = [
    # (name, eps_r, sigma S/m, f MHz)
    ("avg13_5m_14", 13.0, 0.005, 14.0),
    ("poor4_1m_28", 4.0, 0.001, 28.0),
    ("wet80_30m_3.5", 80.0, 0.03, 3.5),
    ("lowloss80_1m_28", 80.0, 0.001, 28.0),
    ("g13_30m_3.5", 13.0, 0.03, 3.5),
]
R1_WL = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
THETAS = [0.0, 0.1, 0.45, 0.6, 1.2]


def point_list():
    import numpy as np

    pts = []
    for gname, er, sig, fmhz in GROUNDS:
        w = 2 * math.pi * fmhz * 1e6
        eps_t = complex(er, -sig / (w * EPS0))
        for r1 in R1_WL:
            for th in THETAS:
                rho = float(np.maximum(r1 * np.cos(th), 0.0))
                h = float(np.maximum(r1 * np.sin(th), 0.0))
                pts.append(
                    dict(
                        ground=gname,
                        eps_r=er,
                        sigma=sig,
                        f_mhz=fmhz,
                        eps_t=[eps_t.real, eps_t.imag],
                        r1_wl=r1,
                        theta=th,
                        rho=rho,
                        h=h,
                    )
                )
    return pts


def run(shard, nshard, out, checks):
    k2 = K2_REF
    omega = K2_REF * C_LIGHT
    pts = point_list()
    res = []
    for i, p in enumerate(pts):
        if i % nshard != shard:
            continue
        t0 = time.time()
        eps_t = complex(*p["eps_t"])
        main, info = six_ref(eps_t, k2, p["rho"], p["h"], 40, "R")
        rec = dict(p, index=i, info_R40=info)
        with mp.workdps(40):
            sm, c1 = surfaces(main, eps_t, k2, p["r1_wl"], omega)
            rec["six_ref"] = [s20(z) for z in main[:6]]
            rec["surf_ref"] = {k: s20(v) for k, v in sm.items()}
            rec["c1"] = s20(c1)
        if checks:
            for tag, dps, path in (("R55", 55, "R"), ("D40", 40, "D")):
                alt, ainfo = six_ref(eps_t, k2, p["rho"], p["h"], dps, path)
                with mp.workdps(40):
                    sa, _ = surfaces(alt, eps_t, k2, p["r1_wl"], omega)
                    smax = max(abs(v) for v in sm.values())
                    ainfo["surf_maxdiff_rel"] = float(
                        max(abs(sa[k] - sm[k]) for k in sm) / smax
                    )
                    ainfo["six_maxdiff_rel"] = [
                        float(abs(a - b) / abs(b)) if b != 0 else 0.0
                        for a, b in zip(alt[:6], main[:6])
                    ]
                rec["info_" + tag] = ainfo
        rec["seconds"] = time.time() - t0
        res.append(rec)
        print(
            i,
            p["ground"],
            p["r1_wl"],
            p["theta"],
            f"{rec['seconds']:.1f}s",
            "sid",
            f"{info['somm_id_rel']:.1e}",
            "chk",
            [
                f"{rec.get('info_' + t, {}).get('surf_maxdiff_rel', -1):.1e}"
                for t in ("R55", "D40")
            ],
            flush=True,
        )
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    shard, nshard = int(sys.argv[1]), int(sys.argv[2])
    out = sys.argv[3]
    checks = len(sys.argv) <= 4 or sys.argv[4] != "nochecks"
    run(shard, nshard, out, checks)
