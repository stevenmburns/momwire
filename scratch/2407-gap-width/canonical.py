# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The feed offset D from first principles: bs2's own Galerkin on an infinite
straight tube, static, exact ring kernel, against a uniform field over a gap.

Static tube: a current wave of wavenumber q needs the field
W(q) = q^2 I0(qa) K0(qa) / (2 pi j w eps), so with everything in units of the
log coefficient 4 j w eps a,

    Y_gap(g)  = (1/2) Int_0^inf sinc^2(qg/2) / (a q^2 I0 K0) dq
    Y_bs2(h)  = b^T K^-1 b,   K the Galerkin matrix of W on bs2's splines

and D(h/a, g/a) = Y_bs2 - Y_gap. Both diverge together at q -> 0 (an infinite
wire), so q^2 -> q^2 + s^2 with s h << 1, and only the difference is read. No
momwire code and no antenna enters: this is the check on the solver's table.

The splines: quadratic, uniform knots h; a break adds one (knot port) or two
(centre port: halved segment, double knot) functions to the shift-invariant
space, so K is a folded symbol plus a 2 x 2 Schur complement.
"""

import numpy as np
from scipy.special import i0e, k0e

NG = 24
XG, WG = np.polynomial.legendre.leggauss(NG)


def _bspl(t, x):
    """Quadratic B-spline on the 4 knots t (repeats allowed), at x."""
    t = np.asarray(t, float)
    B = [
        np.where((x >= t[i]) & (x < t[i + 1]), 1.0, 0.0) if t[i + 1] > t[i] else 0 * x
        for i in range(3)
    ]
    for d in (1, 2):
        N = []
        for i in range(3 - d):
            u = 0 * x
            if t[i + d] > t[i]:
                u = u + (x - t[i]) / (t[i + d] - t[i]) * B[i]
            if t[i + d + 1] > t[i + 1]:
                u = u + (t[i + d + 1] - x) / (t[i + d + 1] - t[i + 1]) * B[i + 1]
            N.append(u)
        B = N
    return B[0]


def _ft(t, q):
    """Fourier transform of that spline at the wavenumbers q (h = 1)."""
    out = np.zeros(q.shape, complex)
    small = np.abs(q) < 6.0
    # moments by quadrature at small q; the jump form at large q
    ts = np.unique(t)
    for lo, hi in zip(ts[:-1], ts[1:], strict=True):
        x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * XG
        w = 0.5 * (hi - lo) * WG * _bspl(t, x)
        out[small] += np.exp(-1j * np.outer(q[small], x)) @ w
        # integrate the polynomial piece by parts (exact)
        c = np.polyfit(x, _bspl(t, x), 2)
        ql = q[~small]
        acc = 0
        for s, e in ((hi, 1.0), (lo, -1.0)):
            p = np.poly1d(c)
            term = 0
            for n in range(3):
                term = term + p.deriv(n)(s) / (1j * ql) ** (n + 1)
            acc = acc - e * np.exp(-1j * ql * s) * term
        out[~small] += acc
    return out


def offset(ha, gas, kind="centre", N=256, P=6000, s=0.02):
    """(D for each g/a in gas), h/a = ha; kind "centre" (halved and broken),
    "knot" (broken), "smooth" (centre, unbroken)."""
    m = np.arange(-N * P, N * P) + 0.5  # antiperiodic: no q = 0
    q = 2 * np.pi * m / N  # h = 1, a = 1/ha
    Q = np.sqrt(q * q + s * s)
    W = ha * Q * Q * i0e(Q / ha) * k0e(Q / ha)  # a q^2 I0 K0, over a^2
    dq = 2 * np.pi / N
    W = W / ha**2
    if kind == "knot":
        base, extra = (0.0, 1.0, 2.0, 3.0), [(-1.0, 0.0, 0.0, 1.0)]
    else:
        base = (-0.5, 0.5, 1.5, 2.5)
        extra = [(-0.5, 0, 0, 0.5), (-0.5, 0, 0.5, 1.5)]
    fb = _ft(base, q)
    fold = lambda v: v.reshape(2 * P, N).sum(0)  # noqa: E731
    w = 0.5 * 0.5 * dq  # (1/2) Int_0^inf = (1/4) Int over all q
    # shift-invariant part: K(theta) = sum_p W |f|^2, b(theta) = sum_p f*
    one = np.ones_like(q)
    K = fold(W * abs(fb) ** 2)
    b = fold(np.conj(fb) * one)
    Y = (abs(b) ** 2 / K).real.sum() * w
    if kind != "smooth":
        fe = [_ft(t, q) for t in extra]
        C = [fold(np.conj(fb) * W * f) for f in fe]
        n = len(fe)
        S = np.zeros((n, n), complex)
        r = np.zeros(n, complex)
        for i in range(n):
            r[i] = (np.conj(fe[i]) * one).sum() - (np.conj(C[i]) * b / K).sum()
            for j in range(n):
                S[i, j] = (np.conj(fe[i]) * W * fe[j]).sum() - (
                    np.conj(C[i]) * C[j] / K
                ).sum()
        Y += (np.conj(r) @ np.linalg.solve(S, r)).real * w
    out = []
    for g in gas:
        z = q * g / ha / 2
        Yg = ((np.sin(z) / z) ** 2 / W).sum() * w
        # the tail past the last q: sinc^2 -> 1/2z^2, W -> q/2 (units of a)
        out.append(Y - Yg)
    return np.array(out)


if __name__ == "__main__":
    for kind in ("centre", "knot", "smooth"):
        for ha in (0.5, 2.3, 7.6, 22.9, 114.0, 1143.0):
            P = 1500 if ha < 50 else 8000
            d = offset(ha, (2, 5, 1), kind, P=P)
            d2 = offset(ha, (2, 5, 1), kind, N=128, P=P, s=0.05)
            print(kind, ha, np.round(d, 4), np.round(d - d2, 4), flush=True)


def offset_matrix(ha, g, sites, N=128, P=None, s=0.02):
    """D between broken centre ports at the integer segment offsets `sites`
    (each segment halved and broken), a gap g at each. sites (0, 1): a port
    and its neighbour, or a base port and its image."""
    P = P or (1500 if ha < 50 else 6000)
    m = np.arange(-N * P, N * P) + 0.5
    q = 2 * np.pi * m / N
    Q = np.sqrt(q * q + s * s)
    W = Q * Q * i0e(Q / ha) * k0e(Q / ha) / ha
    w = 0.25 * 2 * np.pi / N
    fb = _ft((-0.5, 0.5, 1.5, 2.5), q)
    fold = lambda v: v.reshape(2 * P, N).sum(0)  # noqa: E731
    sh = [np.exp(-1j * q * n) for n in sites]
    e0 = [_ft(t, q) for t in ((-0.5, 0, 0, 0.5), (-0.5, 0, 0.5, 1.5))]
    fe = [e * p for p in sh for e in e0]
    K = fold(W * abs(fb) ** 2)
    b = [fold(np.conj(fb) * p) for p in sh]
    C = [fold(np.conj(fb) * W * f) for f in fe]
    n, k = len(fe), len(sites)
    S = np.array([[(np.conj(fe[i]) * W * fe[j]).sum() - (np.conj(C[i]) * C[j] / K).sum()
                   for j in range(n)] for i in range(n)])  # fmt: skip
    r = np.array([[(np.conj(fe[i]) * sh[p]).sum() - (np.conj(C[i]) * b[p] / K).sum()
                   for p in range(k)] for i in range(n)])  # fmt: skip
    Y = np.array(
        [[(np.conj(b[i]) * b[j] / K).sum() for j in range(k)] for i in range(k)]
    )
    Y = (Y + np.conj(r.T) @ np.linalg.solve(S, r)).real * w
    z = q * g / ha / 2
    box = (np.sin(z) / z) ** 2 / W
    G = np.array(
        [[(box * np.cos(q * (a - b_))).sum() * w for b_ in sites] for a in sites]
    )
    return Y - G
