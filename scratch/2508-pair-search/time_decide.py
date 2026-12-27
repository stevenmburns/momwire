"""The array-block / H-matrix routes' bend_exact_kernel decision: the
constructor with exact_kernel="auto", flag off vs on, the pair test alone
(`has_pairs`), and the BendExactKernelDeclined warnings each emits.

Usage: python time_decide.py
"""

import math
import time
import warnings

import numpy as np

from momwire import _bend_exact_kernel as BK
from momwire import _bend_exact_kernel_bs2 as BB
from momwire.array_block import ArrayBlockSolver
from momwire.hmatrix import HMatrixSolver

REPS = 5


def straight_array(n_side, nseg, a, lam=1.0):
    """n_side x n_side half-wave dipoles, 0.6 lambda apart, fed mid-wire."""
    half = 0.24 * lam
    wires, feeds = [], []
    for i in range(n_side):
        for j in range(n_side):
            x, y = 0.6 * lam * i, 0.6 * lam * j
            wires.append(np.array([(x, y, -half), (x, y, half)]))
            feeds.append((len(wires) - 1, None, 1 + 0j))
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg]] * len(wires),
        wavelength=lam,
        wire_radius=a,
        feeds=feeds,
    )


def v_array(n_side, nseg_leg, a, lam=1.0):
    """n_side x n_side fat V elements (legs 60 degrees apart, one polyline
    each), fed on leg one."""
    leg = 0.12 * lam
    th = math.radians(60.0)
    wires, feeds = [], []
    for i in range(n_side):
        for j in range(n_side):
            x, y = 0.6 * lam * i, 0.6 * lam * j
            p = np.array([x, y, -leg])
            o = np.array([x, y, 0.0])
            q = np.array([x + leg * math.sin(th), y, leg * math.cos(th)])
            wires.append(np.array([p, o, q]))
            feeds.append((len(wires) - 1, 0.5 * leg, 1 + 0j))
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg_leg, nseg_leg]] * len(wires),
        wavelength=lam,
        wire_radius=a,
        feeds=feeds,
    )


def loop(n, a, lam=1.0, sides=24):
    """One fat polygon loop, circumference ~ lambda, n segments in all."""
    r = lam / (2 * math.pi)
    pts = [
        (
            r * math.cos(2 * math.pi * t / sides),
            r * math.sin(2 * math.pi * t / sides),
            0.0,
        )
        for t in range(sides + 1)
    ]
    return dict(
        wires=[np.array(pts)],
        n_per_edge_per_wire=[[max(1, n // sides)] * sides],
        wavelength=lam,
        wire_radius=a,
        feeds=[(0, 0.5 * (2 * r * math.sin(math.pi / sides)), 1 + 0j)],
        junctions=[[(0, "end"), (0, "start")]],
    )


def tmin(fn):
    best, out = math.inf, None
    for _ in range(REPS):
        BK.clear()
        BB.clear()
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def ctor(cls, kw, on):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s = cls(**kw, exact_kernel="auto", bend_exact_kernel=on)
    n = sum(1 for w in rec if w.category is BK.BendExactKernelDeclined)
    return s, n


def main():
    cases = [
        ("straight 10x10x30 fat", straight_array(10, 30, 0.24 / 30)),
        ("straight 10x10x30 thin", straight_array(10, 30, 1e-4)),
        ("fat V array 8x8x40", v_array(8, 20, a=0.12 / 20)),
        ("fat V array 10x10x30", v_array(10, 15, a=0.12 / 15)),
        ("fat loop N2400", loop(2400, a=1.0 / 2400)),
    ]
    for label, kw in cases:
        for cls in (ArrayBlockSolver, HMatrixSolver):
            t_off, (_s, w_off) = tmin(lambda c=cls, k=kw: ctor(c, k, False))
            t_on, (s_on, w_on) = tmin(lambda c=cls, k=kw: ctor(c, k, True))
            geom = s_on._build_geometry()
            args = (
                geom["seg_l"],
                geom["seg_r"],
                geom["tangents"],
                s_on._seg_radius(geom),
            )
            t_hp, hp = tmin(lambda a=args: BB.has_pairs(*a))
            t_sel, sel = tmin(lambda a=args: BB._selected(*a))
            print(
                f"{label:24s} {cls.__name__:16s} N={len(geom['seg_l']):5d} "
                f"ctor off {t_off:6.3f} on {t_on:6.3f} | has_pairs {t_hp:6.4f} ({hp}) "
                f"_selected {t_sel:6.4f} ({sel[0].size}) | warn off {w_off} on {w_on} "
                f"declined={s_on.bend_exact_kernel_declined!r}",
                flush=True,
            )


if __name__ == "__main__":
    main()
