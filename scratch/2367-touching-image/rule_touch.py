"""momwire#2367: #2296's graded rule (`_bspline_close_pairs._graded_pair`,
the production function) on the touching IMAGE pairs the census used to
leave out, against nested adaptive quadrature (scipy `quad`, epsrel 1e-13
inner / 1e-12 outer), as `scratch/2296-close-parallel/rule.py selfcheck`
measured the direct pairs. Also the fill's product rule at 8 / 32 / 128,
which is what each pair got before.

Shapes are the decks' own (`census_touch.py`): a shallow buried radial and
its own image (wedge 2.29 deg, fx_slant_base_source; 5.72 deg, hub3), the
same radial against the image of its twin (a straight continuation through
the node), a vertical and its own image (coaxial), a short rod. k is the
deck's lower-medium k_m (eps_r 13, 5 mS/m, 14 MHz) and free space.

    python rule_touch.py [NAME-SUBSTRING ...]
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.integrate import quad

from momwire import _bspline_close_pairs as cp

C0 = 299792458.0
EPS0 = 8.8541878128e-12
F = 14e6
W = 2 * np.pi * F
K0 = W / C0
KM = K0 * np.sqrt(13.0 - 1j * 0.005 / (W * EPS0))


def mir(p):
    q = np.array(p, float)
    q[2] = -q[2]
    return q


def shapes():
    o = np.zeros(3)
    s = np.array([0.625, 0.0, -0.0125])
    t = np.array([-0.625, 0.0, -0.0125])
    h3 = 0.3004 * np.array([np.cos(np.radians(2.86)), 0.0, -np.sin(np.radians(2.86))])
    v = np.array([0.0, 0.0, 0.625])
    rod = np.array([0.0, 0.0, -0.05])
    return {
        "slant self 2.29": (o, s, o, mir(s), 0.003),
        "hub3 self 5.72": (o, h3, o, mir(h3), 0.001),
        "slant twin 180": (o, s, o, mir(t), 0.003),
        "vertical self 180": (o, v, o, mir(v), 0.003),
        "rod self 180": (o, rod, o, mir(rod), 0.003),
        # the observer starting AT the far end: the node at u = L
        "slant self rev": (s, o, mir(s), o, 0.003),
        # beyond the decks: thinner, shallower, fatter
        "1 deg a/L 1e-4": (o, sh(1.0, 0.5), o, mir(sh(1.0, 0.5)), 1e-4),
        "0.5 deg a/L 1e-3": (o, sh(1.0, 0.25), o, mir(sh(1.0, 0.25)), 1e-3),
        "20 deg a/L 0.05": (o, sh(1.0, 10.0), o, mir(sh(1.0, 10.0)), 0.05),
        "twin 1 deg a/L 1e-4": (o, sh(1.0, 0.5), o, mir(sh(-1.0, 0.5)), 1e-4),
    }


def sh(L, deg):
    """A segment of length |L| leaving the node at `deg` below the plane."""
    t = np.radians(deg)
    return np.array([L * np.cos(t), 0.0, -abs(L) * np.sin(t)])


def nested(li, ri, lj, rj, a, k, p, q):
    Li, Lj = np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    ti, tj = (ri - li) / Li, (rj - lj) / Lj

    def inner(u, part):
        r = li + u * ti

        def f(v):
            R = np.sqrt(np.sum((r - lj - v * tj) ** 2) + a * a)
            G = np.exp(-1j * k * R) / (4 * np.pi * R) * v**q
            return G.real if part == 0 else G.imag

        v0 = float(np.clip((r - lj) @ tj, 0, Lj))
        pts = sorted({min(max(v0 + s, 0.0), Lj) for s in (-10 * a, -a, 0.0, a, 10 * a)})
        return quad(f, 0, Lj, points=pts, limit=400, epsabs=0, epsrel=1e-13)[0] * u**p

    pts = [
        x for x in (a, 10 * a, 100 * a, Li - 100 * a, Li - 10 * a, Li - a) if 0 < x < Li
    ]
    re = quad(
        lambda u: inner(u, 0), 0, Li, points=pts, limit=400, epsabs=0, epsrel=1e-12
    )[0]
    im = quad(
        lambda u: inner(u, 1), 0, Li, points=pts, limit=400, epsabs=0, epsrel=1e-12
    )[0]
    return re + 1j * im


def main():
    tg, wg = cp._gl01(cp.N_QP)
    print(f"k0 {K0:.6g}, k_m {KM:.6g}")
    only = sys.argv[1:]
    for name, (li, ri, lj, rj, a) in shapes().items():
        if only and not any(o in name for o in only):
            continue
        for kname, k in (("k0", K0), ("km", KM)):
            g = (li, ri, lj, rj, a, a, k, False, 2)
            J = cp._graded_pair(*g, tg, wg)
            worst = 0.0
            prod = {n: cp._product_pair(*g, *cp._gl01(n)) for n in (8, 32, 128)}
            perr = {n: 0.0 for n in prod}
            for p in range(3):
                for q in range(3):
                    ref = nested(li, ri, lj, rj, a, k, p, q)
                    worst = max(worst, abs(J[p, q] - ref) / abs(ref))
                    for n in prod:
                        perr[n] = max(perr[n], abs(prod[n][p, q] - ref) / abs(ref))
            print(
                f"{name:18s} {kname}: graded {worst:.1e} | product "
                + " ".join(f"q{n} {perr[n]:.1e}" for n in prod),
                flush=True,
            )


if __name__ == "__main__":
    main()
