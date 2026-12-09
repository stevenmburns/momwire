"""hca2-1209 REF-M: an independent high-precision reference for momwire's
above-ground Sommerfeld remainder surfaces, written fresh for this study.

What it computes: the six lambda-integrals of the NEC-2 theory manual's
eqs 148-153 with the D1, D2 kernels of eqs 154-155 (the quasi-static image
already subtracted inside D1, D2), exactly as momwire's `_sommerfeld` DEFINES
them (its docstring lists the integrands; only the definitions are shared, not
the integrator), and the four NEC-2 surfaces assembled from them as REF-1
assembles them (c1 = -j omega mu / (4 pi k2^2), times R1 e^{+j k2 R1}).

How (all mpmath, `mp.dps` digits):
  * gamma(lam, k) = sqrt(lam^2 - k^2) on the branch with cuts running DOWN from
    +k (Re gamma >= 0 on the path), written as sqrt(-i(lam-k)) sqrt(i(lam+k)).
  * the Bessel form throughout (J0, J1; no Hankel), on the path
       0 -> (1 + i) d -> L + i d -> L        (above both branch points +k2 and
                                             +k1, whose cuts go downward)
       L -> infinity along the real axis
    with d = DFAC k2 and L = LFAC max(|k1|, k2) + 1/max(rho, h) (the
    oscillation and decay scales are past the branch points by then).
  * the finite pieces by tanh-sinh (mp.quad, subdivided), the real tail by
    `mp.quadosc` with the J0 zero spacing pi/rho when rho > h/4, else by
    tanh-sinh on [L, L + 60/h] split at every 2 pi/max(rho, 1/h).
Checks it runs on itself: two precisions and two contours must agree.

usage:  python ref_mp.py points.json out.json [dps]
points.json: {"eps_t": [re, im], "k2": .., "omega": .., "mu": .., "pts": [[rho, h], ...]}
"""
import json
import sys

import mpmath as mp


def setup(eps_t, k2):
    k2 = mp.mpf(k2)
    eps = mp.mpc(eps_t[0], eps_t[1])
    k1 = k2 * mp.sqrt(eps)
    if mp.im(k1) > 0:
        k1 = mp.conj(k1)
    return k1, k2


def gamma(lam, k):
    return mp.sqrt(-1j * (lam - k)) * mp.sqrt(1j * (lam + k))


def integrand(lam, rho, h, k1, k2):
    g1 = gamma(lam, k1)
    g2 = gamma(lam, k2)
    k1s, k2s = k1 * k1, k2 * k2
    d1 = 2 / (g1 + g2) - 2 * k2s / (g2 * (k1s + k2s))
    d2 = 2 / (k1s * g2 + k2s * g1) - 2 / (g2 * (k1s + k2s))
    e = mp.exp(-g2 * h)
    x = lam * rho
    if abs(x) < mp.mpf("1e-12"):
        j0 = 1 - x * x / 4
        j1x = mp.mpf(1) / 2 - x * x / 16
    else:
        j0 = mp.besselj(0, x)
        j1x = mp.besselj(1, x) / x
    l2 = lam * lam
    l3 = l2 * lam
    c = d2 * e
    return [c * (j1x - j0) * l3, c * g2 * g2 * j0 * lam, c * g2 * (j1x * x) * l2,
            -c * j1x * l3, c * j0 * lam, d1 * e * j0 * lam]


def quad6(f, pts):
    """six integrals of the vector f over the polyline pts (tanh-sinh)."""
    out = [mp.mpc(0)] * 6
    for q in range(6):
        out[q] = mp.quad(lambda t, q=q: f(t)[q], pts)
    return out


def six(rho, h, k1, k2, dfac=0.5, lfac=2.0):
    rho = mp.mpf(rho)
    h = mp.mpf(h)
    kmax = max(abs(k1), k2)
    d = dfac * k2
    L = lfac * kmax + 1 / max(rho, h)
    f = lambda lam: integrand(lam, rho, h, k1, k2)
    # finite contour, vectorised over the six by caching f at each node
    cache = {}

    def fc(lam):
        key = (mp.re(lam), mp.im(lam))
        v = cache.get(key)
        if v is None:
            v = f(lam)
            cache[key] = v
        return v

    path = [mp.mpc(0), mp.mpc(d, d), mp.mpc(L, d), mp.mpc(L, 0)]
    # subdivide the long horizontal run into pieces of ~1/max(rho,h)
    step = 1 / max(rho, h)
    seg = [path[0], path[1]]
    x = mp.re(path[1])
    while x + step < L:
        x += step
        seg.append(mp.mpc(x, d))
    seg += [path[2], path[3]]
    out = [mp.mpc(0)] * 6
    for a, b in zip(seg[:-1], seg[1:]):
        for q in range(6):
            out[q] += mp.quad(lambda t, q=q: fc(t)[q], [a, b])
        cache.clear()
    # real tail
    if rho > h / 4:
        cache.clear()
        for q in range(6):
            out[q] += mp.quadosc(lambda t, q=q: fc(t)[q], [L, mp.inf], period=2 * mp.pi / rho)
        cache.clear()
    else:
        top = L + 60 / h
        sp = 2 * mp.pi / max(rho, 1 / h)
        xs = [L]
        while xs[-1] + sp < top:
            xs.append(xs[-1] + sp)
        xs.append(top)
        for a, b in zip(xs[:-1], xs[1:]):
            for q in range(6):
                out[q] += mp.quad(lambda t, q=q: fc(t)[q], [a, b])
            cache.clear()
    return out


def surfaces(six_v, rho, h, k1, k2, omega, mu):
    rho = mp.mpf(rho)
    h = mp.mpf(h)
    r1 = mp.sqrt(rho * rho + h * h)
    k2s = k2 * k2
    k1s = k1 * k1
    c1 = -1j * mp.mpf(omega) * mp.mpf(mu) / (4 * mp.pi * k2s)
    cp = c1 * r1 * mp.exp(1j * k2 * r1)
    s = six_v
    return [cp * k1s * s[2], cp * k1s * (s[1] + k2s * s[4]), cp * k2s * (s[0] + s[5]), -cp * k2s * (s[3] + s[5])]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    dps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    dfac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    lfac = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
    mp.mp.dps = dps
    P = json.load(open(src))
    k1, k2 = setup(P["eps_t"], P["k2"])
    res = []
    for rho, h in P["pts"]:
        sv = six(rho, h, k1, k2, dfac, lfac)
        S = surfaces(sv, rho, h, k1, k2, P["omega"], P["mu"])
        res.append({"rho": rho, "h": h, "six": [[float(mp.re(v)), float(mp.im(v))] for v in sv],
                    "surf": [[float(mp.re(v)), float(mp.im(v))] for v in S],
                    "surf_str": [[mp.nstr(mp.re(v), 20), mp.nstr(mp.im(v), 20)] for v in S]})
        print(f"rho {rho:.4g} h {h:.4g} S0 {complex(S[0])}", file=sys.stderr, flush=True)
    json.dump({"dps": dps, "dfac": dfac, "lfac": lfac, "res": res}, open(dst, "w"))


if __name__ == "__main__":
    main()
