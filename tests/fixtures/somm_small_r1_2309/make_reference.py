"""Writes reference.json beside it: the six above-ground Sommerfeld
lambda-integrals at small R1, at 40 digits, for tests/test_somm_small_r1_2309.py
(momwire#2309).

    python tests/fixtures/somm_small_r1_2309/make_reference.py   # ~15 min, needs mpmath

Independent of the evaluator it checks: no momwire import, no shared
quadrature, no shared Bessel functions, and not the evaluator's contours. Only
the DEFINITIONS are shared, as `_sommerfeld._integrand_six` documents them:
gamma(lam, k) = sqrt(lam^2 - k^2) with its cuts running down from +k (spelled
sqrt(-i(lam - k)) sqrt(i(lam + k))), the kernel pair in its textbook two-term
form

    D1 = 2/(g1 + g2) - 2 k2^2 / (g2 (k1^2 + k2^2))
    D2 = 2/(k1^2 g2 + k2^2 g1) - 2 / (g2 (k1^2 + k2^2))

and, over x = lam rho and e = exp(-g2 h),

    0: D2 e lam^3 (J1/x - J0)    1: D2 g2^2 e J0 lam    2: D2 g2 e J1 lam^2
    3: -D2 e lam^3 J1/x          4: D2 e J0 lam         5: D1 e J0 lam

integrated over lam from 0 to infinity. The two-term D-pair is the spelling
whose cancellation momwire#2309 is about: it loses up to 2 log10(lam/k) digits
(~16 at lam ~ 1e7), which 40 digits absorb.

Contour: 0 -> (1 + i) d -> L + i d -> L, above both downward cuts, with
geometric breaks from the branch-point scale out to L = 3 max(|k1|, k2) + 1/rho;
then the real axis from L. For h > 0 the envelope e^{-lam h} ends it
(Gauss-Legendre chunks one J0 half-period long, out to e^{-lam h} = 1e-25);
at h = 0 the decay is algebraic and `mp.quadosc` sums the periods. Every
piece is 48- against 96-node Gauss-Legendre, bisected until the two agree to
1e-18 of the piece's integral of |f| (per component).

Each point is computed twice, the second time at 48 digits on another contour
(d = 0.3 k2 instead of 0.5 k2, L with 5 max(|k1|, k2)); `check` records their
largest per-integral relative difference, the reference's own error bar.
"""

import json
import math
import sys
from pathlib import Path

import mpmath as mp

K2 = 2.0 * math.pi * 7.0e6 / 299792458.0  # 7 MHz
EPS0 = 8.8541878128e-12
OMEGA = 2.0 * math.pi * 7.0e6
GROUNDS = {
    # eps_r 13, sigma 0.005 S/m (average ground) and eps_r 81, sigma 5 S/m (sea)
    "average": [13.0, -0.005 / (OMEGA * EPS0)],
    "sea": [81.0, -5.0 / (OMEGA * EPS0)],
}
R1S = (1e-3, 1e-4, 1e-5)
# 0 and 0.45 take the Hankel form (rho >= 2h), 1.2 the Bessel form.
THETAS = (0.0, 0.45, 1.2)
DPS = 40


def gamma(lam, k):
    return mp.sqrt(-1j * (lam - k)) * mp.sqrt(1j * (lam + k))


def make_f(rho, h, k1, k2):
    k1s, k2s = k1 * k1, k2 * k2
    memo = {}

    def six(lam):
        lam = mp.mpc(lam)
        key = (lam.real, lam.imag)
        hit = memo.get(key)
        if hit is not None:
            return hit
        g1 = gamma(lam, k1)
        g2 = gamma(lam, k2)
        d1 = 2 / (g1 + g2) - 2 * k2s / (g2 * (k1s + k2s))
        d2 = 2 / (k1s * g2 + k2s * g1) - 2 / (g2 * (k1s + k2s))
        e = mp.exp(-g2 * h)
        x = lam * rho
        if abs(x) < mp.mpf(10) ** (-(mp.mp.dps // 2)):
            b0 = 1 - x * x / 4
            b1 = x / 2 - x**3 / 16
        else:
            b0 = mp.besselj(0, x)
            b1 = mp.besselj(1, x)
        b1x = b1 / x if x != 0 else mp.mpf(1) / 2
        c = d2 * e
        l2 = lam * lam
        l3 = l2 * lam
        out = (
            c * (b1x - b0) * l3,
            c * g2 * g2 * b0 * lam,
            c * g2 * b1 * l2,
            -c * b1x * l3,
            c * b0 * lam,
            d1 * e * b0 * lam,
        )
        memo[key] = out
        return out

    return six


_NODES = {}


def _gl(degree):
    key = (degree, mp.mp.prec)
    if key not in _NODES:
        from mpmath.calculus.quadrature import GaussLegendre

        _NODES[key] = GaussLegendre(mp.mp).calc_nodes(degree, mp.mp.prec + 20)
    return _NODES[key]


def _rule(f, a, b, degree):
    mid = (a + b) / 2
    half = (b - a) / 2
    acc = [mp.mpc(0)] * 6
    l1 = [mp.mpf(0)] * 6
    for x, w in _gl(degree):
        v = f(mid + half * x)
        for i in range(6):
            acc[i] += w * v[i]
            l1[i] += w * abs(v[i])
    return [half * s for s in acc], [abs(half) * s for s in l1]


def segment(f, a, b, tol, depth=30):
    lo, _ = _rule(f, a, b, 5)
    hi, l1 = _rule(f, a, b, 6)
    if all(abs(p - q) <= tol * s for p, q, s in zip(lo, hi, l1)):
        return hi
    if depth == 0:
        raise RuntimeError(f"no convergence on {a} .. {b}")
    m = (a + b) / 2
    left = segment(f, a, m, tol, depth - 1)
    right = segment(f, m, b, tol, depth - 1)
    return [p + q for p, q in zip(left, right)]


def polyline(f, pts, tol):
    tot = [mp.mpc(0)] * 6
    for a, b in zip(pts[:-1], pts[1:]):
        tot = [p + q for p, q in zip(tot, segment(f, a, b, tol))]
    return tot


def evaluate(eps_t, k2, rho, h, dfac=0.5, lfac=3.0):
    k2 = mp.mpf(k2)
    k1 = k2 * mp.sqrt(mp.mpc(*eps_t))
    if mp.im(k1) > 0:
        k1 = mp.conj(k1)
    rho = mp.mpf(rho)
    h = mp.mpf(h)
    d = dfac * k2
    L = lfac * max(abs(k1), k2) + 1 / rho
    f = make_f(rho, h, k1, k2)
    tol = mp.mpf("1e-18")
    pts = [mp.mpc(0), mp.mpc(d, d)]
    x = d * mp.mpf(1.5)
    while x < L:
        pts.append(mp.mpc(x, d))
        x *= mp.mpf(1.5)
    pts += [mp.mpc(L, d), mp.mpc(L, 0)]
    head = polyline(f, pts, tol)
    if h > 0:
        end = L + 25 * mp.log(10) / h
        step = mp.pi / rho
        n = int(mp.ceil((end - L) / step))
        tail = polyline(f, [mp.mpc(L + i * step) for i in range(n + 1)], tol)
    else:
        tail = [
            mp.quadosc(lambda t, i=i: f(t)[i], [L, mp.inf], omega=rho) for i in range(6)
        ]
    return [p + q for p, q in zip(head, tail)]


def main():
    grounds = []
    for name, eps_t in GROUNDS.items():
        rows = []
        for r1 in R1S:
            for th in THETAS:
                rho = r1 * math.cos(th)
                h = r1 * math.sin(th)
                mp.mp.dps = DPS
                six = evaluate(eps_t, K2, rho, h)
                mp.mp.dps = DPS + 8
                alt = evaluate(eps_t, K2, rho, h, dfac=0.3, lfac=5.0)
                check = max(float(abs(a - b) / abs(b)) for a, b in zip(six, alt))
                rows.append(
                    {
                        "r1": r1,
                        "theta": th,
                        "rho": rho,
                        "h": h,
                        "six": [[float(v.real), float(v.imag)] for v in six],
                        "check": check,
                    }
                )
                print(f"{name} R1={r1:g} theta={th} check={check:.1e}", flush=True)
        grounds.append({"name": name, "eps_t": eps_t, "rows": rows})
    out = {
        "generator": "tests/fixtures/somm_small_r1_2309/make_reference.py",
        "mpmath": mp.__version__,
        "dps": DPS,
        "k2": K2,
        "grounds": grounds,
    }
    path = Path(__file__).with_name("reference.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
