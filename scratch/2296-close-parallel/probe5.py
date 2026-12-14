"""momwire#2296 probe 5: the buried fill's and the image term's close pairs.

    python probe5.py collapse     # g2209 eps~ = 1 two-node collapse, rule on
    python probe5.py screen N     # N-radial h = 2a screen: Sommerfeld, refl-coef
    python probe5.py buried       # two parallel buried wires 5 mm apart
    python probe5.py tilted       # a tilted wire's self-image over PEC / refl-coef

Every row prints Z (or the 2x2 Z) with the close-pair rule on and off at
the fill's order, against the rule OFF at a high order (the product rule
refined on direct and image pairs alike): the rule should land on it.
All decks invented.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "tests")

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402


def zin(kw, on, **extra):
    cp.ENABLED = on
    try:
        s = BSplineSolver(**kw, **extra)
        return complex(np.ravel(s.compute_impedance()[0])[0])
    finally:
        cp.ENABLED = True


def zmat(kw, on, **extra):
    cp.ENABLED = on
    try:
        y = BSplineSolver(**kw, **extra).compute_port_solution().y
        return np.linalg.inv(y)
    finally:
        cp.ENABLED = True


def ladder(label, f, base, top):
    t0 = time.perf_counter()
    ref = f(False, top)
    rows = [(base, False), (base, True), (top, True)]
    print(f"{label}: ref (rule off, q={top}) {ref:.8f}", flush=True)
    for q, on in rows:
        z = f(on, q)
        print(
            f"  q={q:3d} rule={'on ' if on else 'off'} {z:.8f}  |dZ|/|Z| {abs(z - ref) / abs(ref):.2e}",
            flush=True,
        )
    print(f"  ({time.perf_counter() - t0:.0f} s)", flush=True)


def collapse():
    import test_crossing_serve_524 as t

    for spelling in ("A", "B"):
        z, z_truth = t._two_node_eps1(
            t._below_interface.MIN_CROSSING_NODE_SEPARATION_M, spelling
        )
        worst = float(np.abs(z - z_truth).max())
        print(
            f"spelling {spelling}: worst |Z - Z_truth| {worst:.4e} ohm (bar 2.227e-4)"
        )
        print(f"  Z12 {z[0, 1]:.6f}  truth {z_truth[0, 1]:.6f}")


def screen(n):
    from test_remainder_pair_order_1189 import surface_screen_deck

    kw = surface_screen_deck(n)
    ladder(f"{n} radials sommerfeld", lambda on, q: zin(kw, on, n_qp_pair=q), 8, 128)
    kw2 = dict(kw, ground_model="refl-coef")
    ladder(f"{n} radials refl-coef", lambda on, q: zin(kw2, on, n_qp_pair=q), 8, 128)


def buried_deck(m, d=0.005, depth=0.3, eps=(13.0, 0.005)):
    """Two parallel horizontal wires `d` apart at `depth` in soil, each
    driven at its centre: 4 m long, 0.5 mm radius, 7 MHz."""
    n = 11 * m
    w1 = np.array([(-2.0, 0.0, -depth), (2.0, 0.0, -depth)])
    w2 = w1 + [0.0, d, 0.0]
    return dict(
        wires=[w1, w2],
        n_per_edge_per_wire=[[n], [n]],
        feeds=[(0, 2.0, 1 + 0j), (1, 2.0, 1 + 0j)],
        wavelength=299792458.0 / 7.0e6,
        wire_radius=0.0005,
        ground_z=0.0,
        ground_eps=eps,
        ground_model="sommerfeld",
    )


def buried():
    for m in (1, 2, 4, 8):
        kw = buried_deck(m)
        for on in (False, True):
            t0 = time.perf_counter()
            Z = zmat(kw, on)
            ok = np.all(np.linalg.eigvalsh(0.5 * (Z + Z.conj().T)) > -1e-9)
            print(
                f"m={m} rule={'on ' if on else 'off'} Z11 {Z[0, 0]:.4f} Z12 {Z[0, 1]:.4f}"
                f"  |Z12|<|Z11| {abs(Z[0, 1]) < abs(Z[0, 0])} passive {ok}"
                f" ({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
    kw = buried_deck(1)
    ladder("buried m=1 Z11", lambda on, q: zmat(kw, on, n_qp_pair=q)[0, 0], 32, 128)


def tilted():
    """One 2 m wire from (0, 0, 0.02) rising at 2 degrees, 20 segments,
    centre fed, 1 mm radius, 14 MHz: every segment is near its own image."""
    t = np.deg2rad(2.0)
    w = np.array([(0.0, 0.0, 0.02), (2.0 * np.cos(t), 0.0, 0.02 + 2.0 * np.sin(t))])
    base = dict(
        wires=[w],
        n_per_edge_per_wire=[[20]],
        feeds=[(0, 1.0, 1 + 0j)],
        wavelength=299792458.0 / 14.0e6,
        wire_radius=0.001,
        ground_z=0.0,
    )
    for gm in ("sommerfeld", "refl-coef"):
        kw = dict(base, ground_eps=(13.0, 0.005), ground_model=gm)
        ladder(f"tilted {gm}", lambda on, q, kw=kw: zin(kw, on, n_qp_pair=q), 8, 64)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {
        "collapse": collapse,
        "screen": lambda: screen(int(sys.argv[2])),
        "buried": buried,
        "tilted": tilted,
    }[sys.argv[1]]()
