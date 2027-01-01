# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The tube integral with the wire's own series impedance in it: the field a
current wave needs is q^2 I0 K0/(2 pi j w eps) + Z', so W -> W + 2 pi j w eps a Z' h
in canonical.py's units (h = 1). Nothing else changes. Prints
D(Z') - D(0) for the broken centre port and what D alone does per e-fold."""

import numpy as np
from scipy.special import i0e, k0e
from canonical import _ft
from momwire import _feed_gap as FG

WE = 2 * np.pi * 299.7925e6 * 8.8541878188e-12
A = 5e-4


def D(ha, gs, rp, N=256, P=4000, s=0.02):
    q = 2 * np.pi * (np.arange(-N * P, N * P) + 0.5) / N
    Q = np.sqrt(q * q + s * s)
    W = Q * Q * i0e(Q / ha) * k0e(Q / ha) / ha + 2j * np.pi * WE * A * rp * (ha * A)
    fb = _ft((-0.5, 0.5, 1.5, 2.5), q)
    fe = [_ft(t, q) for t in ((-0.5, 0, 0, 0.5), (-0.5, 0, 0.5, 1.5))]
    fold = lambda v: v.reshape(2 * P, N).sum(0)
    w = 0.25 * 2 * np.pi / N
    c = np.conj
    K = fold(W * abs(fb) ** 2)
    b = fold(c(fb))
    r = np.array([c(f).sum() - (fold(c(f) * W * fb) * b / K).sum() for f in fe])
    l = np.array([f.sum() - (c(b) * fold(c(fb) * W * f) / K).sum() for f in fe])
    S = np.array(
        [
            [
                (c(f) * W * e).sum()
                - (fold(c(f) * W * fb) * fold(c(fb) * W * e) / K).sum()
                for e in fe
            ]
            for f in fe
        ]
    )
    Y = ((c(b) * b / K).sum() + l @ np.linalg.solve(S, r)) * w
    return [Y - (np.sinc(q * g / ha / 2 / np.pi) ** 2 / W).sum() * w for g in gs]


if __name__ == "__main__":
    print("h/a   g/a :  D(0) table, then D(Z')-D(0) at 1e4 and 1e5 ohm/m")
    for n in (11, 33, 99, 297, 891):
        ha = 0.5 / n / A
        z = D(ha, (2, 5, 10), 0)
        for rp in (1e4, 1e5):
            d = D(ha, (2, 5, 10), rp)
            print(
                f"{ha:6.2f} R'{rp:g} "
                + "  ".join(
                    f"g{g} {FG.centre_offset(ha, g):6.3f} {u.real:6.3f} {complex(v - u):.3f}"
                    for g, u, v in zip((2, 5, 10), z, d)
                )
            )
    x = [0.5 / n / A for n in (11, 33, 99, 297, 891)]
    for lab, f in (("centre", FG.centre_offset), ("knot", FG.knot_offset)):
        print(
            lab,
            "slope of D per ln h between those meshes:",
            " ".join(
                f"{(f(q, 2) - f(p, 2)) / np.log(q / p):.2f}" for p, q in zip(x, x[1:])
            ),
        )
