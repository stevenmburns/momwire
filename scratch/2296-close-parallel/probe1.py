"""momwire#2296 probe 1: reproduce, the m-ladder, and the quadrature lever.

Deck (invented): two parallel 12 m lines of 1 mm wire d apart in free space,
each one polyline graded to 0.05 m segments near its middle node.

    python probe1.py table|ladder|qp|entries
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver
from momwire.razor import RazorSolver
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

sys.path.insert(0, "tests")
from test_crossing_serve_524 import WL7  # noqa: E402  (the deck's wavelength)

A = 0.001
VERTS = [-2.0, -0.5, -0.1, 0.0, 0.1, 0.5, 10.0]
NSEG = [3, 2, 2, 2, 2, 19]
FEED = 2.0 + 4.3333333333


def deck(d, m=1, **kw):
    line = np.array([(0.0, 0.0, z) for z in VERTS])
    shift = np.array([d, 0.0, 0.0])
    n = [x * m for x in NSEG]
    return dict(
        wires=[line, line + shift],
        n_per_edge_per_wire=[n, list(n)],
        feeds=[(0, FEED, 1 + 0j), (1, FEED, 1 + 0j)],
        wavelength=WL7,
        wire_radius=A,
        **kw,
    )


def zport(s):
    return np.linalg.inv(np.asarray(s.compute_port_solution().y, dtype=complex))


def bs2(d, m=1, fix=True, **kw):
    cp.ENABLED = fix
    try:
        return zport(BSplineSolver(**deck(d, m, **kw)))
    finally:
        cp.ENABLED = True


def sg(d, m=1):
    return zport(SinusoidalGalerkinSolver(**deck(d, m)))


def razor(d, m=1):
    kw = deck(d, m)
    kw["nec5_quadrature"] = True
    return zport(RazorSolver(**kw))


def fmt(z):
    return f"Z11={z[0, 0]:.3f} Z12={z[0, 1]:.3f}"


def table():
    for d in (0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002):
        for m in (1, 4):
            z0, zb = bs2(d, m, fix=False), bs2(d, m)
            zs, zr = sg(d, m), razor(d, m)
            print(
                f"d={d:<6g} m={m} bs2(main) {fmt(z0)} | bs2(fix) {fmt(zb)} | "
                f"sg {fmt(zs)} | razor2p {fmt(zr)}",
                flush=True,
            )


def ladder():
    d = 0.005
    ref = sg(d, 32)
    print(f"sg m=32 reference {fmt(ref)}", flush=True)
    for m in (1, 2, 4, 8, 16):
        t0 = time.time()
        z0, zb, zs = bs2(d, m, fix=False), bs2(d, m), sg(d, m)
        e = lambda z: abs(z[0, 1] - ref[0, 1]) / abs(ref[0, 1])  # noqa: E731
        print(
            f"m={m:<2d} bs2(main) {fmt(z0)} {e(z0):.3e} | bs2(fix) {fmt(zb)} {e(zb):.3e}"
            f" | sg {fmt(zs)} {abs(zs[0, 1] - ref[0, 1]) / abs(ref[0, 1]):.3e}"
            f" ({time.time() - t0:.1f}s)",
            flush=True,
        )


def qp():
    for d in (0.02, 0.005, 0.002):
        for q in (8, 16, 32, 64, 128):
            z = bs2(d, 1, fix=False, n_qp_pair=q, pair_order_ladder=())
            print(f"d={d:<6g} m=1 bs2 n_qp_pair={q:<3d} {fmt(z)}", flush=True)


def main():
    warnings.simplefilter("ignore")
    {"table": table, "ladder": ladder, "qp": qp}[sys.argv[1]]()


if __name__ == "__main__":
    main()
