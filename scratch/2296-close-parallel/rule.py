"""momwire#2296 scratch: the graded close-pair rule, and its error study.

J_pq = int_0^Li int_0^Lj u^p v^q exp(-jkR)/(4 pi R) du dv,
R^2 = |r_i(u) - r_j(v)|^2 + a^2  (bs2's reduced kernel, observer radius a).

    python rule.py curve      # GL8 product error vs d_min / L, per shape
    python rule.py selfcheck  # graded rule vs scipy nested quad
"""

from __future__ import annotations

import sys

import numpy as np
from numpy.polynomial.legendre import leggauss


def gl01(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def product_gl(li, ri, lj, rj, a, k, d, n):
    t, w = gl01(n)
    Li, Lj = np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    pi_ = li + t[:, None] * (ri - li)
    pj_ = lj + t[:, None] * (rj - lj)
    R = np.sqrt(((pi_[:, None] - pj_[None]) ** 2).sum(-1) + a * a)
    G = np.exp(-1j * k * R) / (4 * np.pi * R)
    u, v = t * Li, t * Lj
    wu, wv = w * Li, w * Lj
    U = np.stack([wu * u**p for p in range(d + 1)])
    V = np.stack([wv * v**q for q in range(d + 1)])
    return U @ G @ V.T


def seg_seg_closest(p0, p1, q0, q1):
    """(s, t, dist): closest points p0 + s (p1-p0), q0 + t (q1-q0), s,t in [0,1]."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-14 * a * e else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return s, t, np.linalg.norm(p0 + s * d1 - q0 - t * d2)


def graded_breaks(lo, hi, toward, h0, growth=2.0):
    """Panel breakpoints on [lo, hi], panels growing by `growth` away from
    each point in `toward` (sorted, inside [lo, hi]), the smallest h0."""
    pts = sorted({lo, hi, *[x for x in toward if lo < x < hi]})
    out = [lo]
    for x0, x1 in zip(pts[:-1], pts[1:]):
        g0 = x0 in toward or x0 == lo and lo in toward
        g1 = x1 in toward or x1 == hi and hi in toward
        span = x1 - x0
        left, right = [], []
        if g0 and g1:
            half = 0.5 * span
            h = h0
            acc = 0.0
            while acc + h < half:
                acc += h
                left.append(x0 + acc)
                right.append(x1 - acc)
                h *= growth
            mid = [0.5 * (x0 + x1)]
            seq = left + mid + right[::-1]
        elif g0 or g1:
            h = h0
            acc = 0.0
            seq = []
            while acc + h < span:
                acc += h
                seq.append(acc)
                h *= growth
            if seq and span - seq[-1] < 0.5 * (
                seq[-1] - (seq[-2] if len(seq) > 1 else 0.0)
            ):
                seq.pop()
            seq = [x0 + s for s in seq] if g0 else [x1 - s for s in seq[::-1]]
        else:
            seq = []
        out.extend(seq)
        out.append(x1)
    return np.array(out)


def panels_rule(br, n):
    t, w = gl01(n)
    lo, hi = br[:-1], br[1:]
    x = (lo[:, None] + (hi - lo)[:, None] * t[None]).ravel()
    wx = ((hi - lo)[:, None] * w[None]).ravel()
    return x, wx


def graded_pair(li, ri, lj, rj, a, k, d, n=8, growth=2.0):
    Li, Lj = np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    ti, tj = (ri - li) / Li, (rj - lj) / Lj
    s, t, dmin = seg_seg_closest(li, ri, lj, rj)
    rho = np.hypot(dmin, a)
    toward = {s * Li}
    for q in (lj, rj):
        uq = float((q - li) @ ti)
        toward.add(min(max(uq, 0.0), Li))
    bu = graded_breaks(0.0, Li, toward, rho, growth)
    u, wu = panels_rule(bu, n)
    J = np.zeros((d + 1, d + 1), complex)
    for uk, wk in zip(u, wu):
        r = li + uk * ti
        v0 = float(np.clip((r - lj) @ tj, 0.0, Lj))
        rho_in = np.hypot(np.linalg.norm(r - lj - v0 * tj), a)
        bv = graded_breaks(0.0, Lj, {v0}, rho_in, growth)
        v, wv = panels_rule(bv, n)
        pts = lj + v[:, None] * tj
        R = np.sqrt(((r - pts) ** 2).sum(-1) + a * a)
        G = np.exp(-1j * k * R) / (4 * np.pi * R)
        gv = np.stack([wv * v**q for q in range(d + 1)]) @ G
        J += wk * np.outer(uk ** np.arange(d + 1), gv)
    return J


SHAPES = {
    # name: (li, ri, lj, rj) for unit segments, offset parameter x
    "aligned": lambda x: (
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 0.0]),
        np.array([x, 0, 1.0]),
    ),
    "half": lambda x: (
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 0.5]),
        np.array([x, 0, 1.5]),
    ),
    "next": lambda x: (
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 1.0]),
        np.array([x, 0, 2.0]),
    ),
    "anti": lambda x: (
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 1.0]),
        np.array([x, 0, 0.0]),
    ),
    "skew": lambda x: (
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, -0.5, 0.5]),
        np.array([x, 0.5, 0.5]),
    ),
    "vee20": lambda x: (  # j leaves a point x from i's end at 20 degrees
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 1.0]),
        np.array([x + np.sin(np.radians(20)), 0, 1.0 + np.cos(np.radians(20))]),
    ),
    "tee": lambda x: (  # j perpendicular, its end x from i's middle
        np.array([0, 0, 0.0]),
        np.array([0, 0, 1.0]),
        np.array([x, 0, 0.5]),
        np.array([x + 1, 0, 0.5]),
    ),
}


def rel(A, B):
    return float(np.max(np.abs(A - B)) / np.max(np.abs(B)))


def curve():
    a, k, d = 0.02, 0.15, 2
    xs = (2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.1, 0.04)
    print("rel error of GL8 product vs graded(n=16, growth 1.5); a/L=0.02, kL=0.15")
    print("shape    " + " ".join(f"{x:>9g}" for x in xs))
    for name, f in SHAPES.items():
        row = []
        for x in xs:
            g = f(x)
            ref = graded_pair(*g, a, k, d, n=16, growth=1.5)
            row.append(rel(product_gl(*g, a, k, d, 8), ref))
        print(f"{name:8s} " + " ".join(f"{e:9.1e}" for e in row), flush=True)
    print("rel error of graded(n=8, growth 2) vs graded(n=16, growth 1.5)")
    for name, f in SHAPES.items():
        row = []
        for x in xs:
            g = f(x)
            ref = graded_pair(*g, a, k, d, n=16, growth=1.5)
            row.append(rel(graded_pair(*g, a, k, d), ref))
        print(f"{name:8s} " + " ".join(f"{e:9.1e}" for e in row), flush=True)


def selfcheck():
    from scipy.integrate import quad

    a, k = 0.02, 0.15
    for name in ("aligned", "skew", "vee20"):
        g = SHAPES[name](0.04)
        li, ri, lj, rj = g
        Li, Lj = 1.0, 1.0
        ti, tj = (ri - li) / Li, (rj - lj) / Lj

        def inner(u, p=0, q=0, part=0, li=li, ti=ti, lj=lj, tj=tj, Lj=Lj):
            r = li + u * ti

            def f(v):
                R = np.sqrt(np.sum((r - lj - v * tj) ** 2) + a * a)
                G = np.exp(-1j * k * R) / (4 * np.pi * R)
                return (G.real if part == 0 else G.imag) * v**q

            v0 = float(np.clip((r - lj) @ tj, 0, Lj))
            return (
                quad(f, 0, Lj, points=[v0], limit=200, epsabs=0, epsrel=1e-13)[0] * u**p
            )

        J = graded_pair(*g, a, k, 2)
        for p, q in ((0, 0), (2, 1)):
            re = quad(
                lambda u, p=p, q=q: inner(u, p, q, 0),
                0,
                Li,
                limit=200,
                epsabs=0,
                epsrel=1e-12,
                points=[0.5],
            )[0]
            im = quad(
                lambda u, p=p, q=q: inner(u, p, q, 1),
                0,
                Li,
                limit=200,
                epsabs=0,
                epsrel=1e-12,
                points=[0.5],
            )[0]
            ref = re + 1j * im
            print(name, p, q, ref, abs(J[p, q] - ref) / abs(ref), flush=True)


if __name__ == "__main__":
    {"curve": curve, "selfcheck": selfcheck}[sys.argv[1]]()
