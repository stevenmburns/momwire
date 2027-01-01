# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""momwire#2410's family: heavy distributed loss on the driven wire.

A 0.5 m dipole (a = 0.5 mm, 299.7925 MHz) with a 0.52 m parasite 0.2 m away,
R' = 0, 1e4, 1e5 ohm/m (LD 3) on the dipole. bs2 as today, with `feed_break`
and with `feed_gap`, n = 11 to 891 on both wires, against a drawn gap of
2, 5 and 10 radii: k equal segments in the gap, sizes doubling outward to
hmax, the same engine. `local` is the drawn gap put into the mesh of n itself
(refined inside the feed's neighbourhood only), so its difference from `n`'s
point feed is the feed model and the rest is the mesh."""

import os
import sys
import math
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
warnings.simplefilter("ignore")
import numpy as np
from momwire.bspline import BSplineSolver
from momwire._wire_loading import DistributedRLC

C0 = 299792458.0
F = 299.7925e6
A = 5e-4
L = 0.5
U = 4j * 2 * math.pi * F * 8.8541878188e-12 * A


def rlc(rp):
    return None if not rp else [DistributedRLC("parallel", r=float(rp)), None]


def ends(hmax, hend, per=6):
    """sizes doubling from hend at an open end to hmax"""
    e = []
    h = hend
    u = 0
    while h < hmax:
        e.append((per * h, per))
        u += per * h
        h *= 2
    return e, u


def build(runs, nq, feeds, rp, pruns=None, **kw):
    y = np.concatenate([[0], np.cumsum([r[0] for r in runs])]) - L / 2
    pruns = pruns or [(0.52, nq)]
    x = np.concatenate([[0], np.cumsum([r[0] for r in pruns])]) - 0.26
    w = [np.column_stack([0 * y, y, 0 * y]), np.column_stack([0 * x + 0.2, x, 0 * x])]
    return BSplineSolver(
        wires=w,
        n_per_edge_per_wire=[[r[1] for r in runs], [r[1] for r in pruns]],
        feeds=feeds,
        wavelength=C0 / F,
        wire_radius=A,
        exact_kernel="auto",
        distributed_rlc=rlc(rp),
        **kw,
    )


def point(n, rp, **kw):
    return complex(
        build([(L, n)], n, [(0, L / 2, 1.0)], rp, **kw).compute_y_matrix()[0, 0]
    )


def shells(hmax, g, k, half, per=8):
    e = []
    h = g / k
    u = 0
    while h * 2 < hmax and u + per * h * 2 < half:
        h *= 2
        e.append((per * h, per))
        u += per * h
    return e, u


def drawn(rp, g, hmax, k=9, per=8, hend=A / 2):
    """graded to the gap and to all four open ends"""
    half = (L - g) / 2
    e, u = shells(hmax, g, k, half, per)
    t, ut = ends(hmax, hend)
    r = half - u - ut
    e = e + [(r, math.ceil(r / hmax))] + t[::-1]
    runs = e[::-1] + [(g, k)] + e
    r = 0.52 - 2 * ut
    pr = t + [(r, math.ceil(r / hmax))] + t[::-1]
    f = [(0, half + (i + 0.5) * g / k, 1 / k) for i in range(k)]
    v = np.full(k, 1 / k)
    return complex(
        v
        @ build(
            runs, 0, f, rp, pr, feed_model="segment", feed_break=False
        ).compute_y_matrix()
        @ v
    )


def local(n, rp, g, k=9, per=6):
    """the drawn gap inside n's own mesh: whole segments of size h outside"""
    h = L / n
    q = 0
    while (2 * q + 1) * h < g * 1.5 + 0.3 * h:
        q += 1
    half = ((2 * q + 1) * h - g) / 2
    e, u = shells(h, g, k, half, per)
    r = half - u
    e.append((r, math.ceil(r / min(h, (e[-1][0] / per * 2 if e else 2 * g / k)))))
    m = (n - 2 * q - 1) // 2
    runs = (
        ([(m * h, m)] if m else [])
        + e[::-1]
        + [(g, k)]
        + e
        + ([(m * h, m)] if m else [])
    )
    f = [(0, L / 2 - g / 2 + (i + 0.5) * g / k, 1 / k) for i in range(k)]
    v = np.full(k, 1 / k)
    return complex(
        v
        @ build(
            runs, n, f, rp, feed_model="segment", feed_break=False
        ).compute_y_matrix()
        @ v
    )


if __name__ == "__main__":
    for rp in (0, 1e4, 1e5):
        # skin of the loss along the wire: q^2 ln(1/qa) / (2 pi w eps) = R'
        for ga in (2.0, 5.0, 10.0):
            g = ga * A
            a = drawn(rp, g, L / 80)
            R = drawn(rp, g, L / 240, k=15, per=12, hend=A / 8)
            print(
                f"\nR' {rp:g}  g {ga:g}a  Zref {1 / R:.2f}  coarser reference off {abs(R / a - 1):.1e}"
            )
            for n in (11, 33, 99, 297, 891):
                ha = L / n / A
                E = lambda y: f"{100 * abs(R / y - 1):6.2f}"
                t, b, p = (
                    point(n, rp, feed_break=False),
                    point(n, rp, feed_break=True),
                    point(n, rp, feed_gap=True, feed_gap_radii=ga),
                )
                o = f" mesh alone {E(local(n, rp, g))}" if n <= 297 else ""
                print(
                    f"  n {n:4d} h/a {ha:6.2f}  Z err% today {E(t)} break {E(b)} gap {E(p)}{o}   offset left (Yp-Yref)/4jwea {(p - R) / U:.2f}",
                    flush=True,
                )
