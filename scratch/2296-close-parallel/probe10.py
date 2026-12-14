"""momwire#2296 round 2: the 15 m quad's feed X moved AWAY from its
quadrature limit with the touching pairs on the graded rule (golden 0063:
on 5.078, off 5.158, limit 5.195). Which geometry does it: a square loop
(four wires, 90 degree corners), a V at 90 degrees, the quad itself."""

import warnings

import numpy as np

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver

warnings.simplefilter("ignore")
WL = 299.792458 / 21.2
s, s2 = 1.854098, 1.803501


def square(h, x=0.0):
    c = [(-h, -h), (h, -h), (h, h), (-h, h)]
    return [np.array([[x, *c[i]], [x, *c[(i + 1) % 4]]]) for i in range(4)]


def kw_loop():
    return dict(
        wires=square(s),
        nsegs=7,
        feeds=[(0, None, 1.0)],
        wavelength=WL,
        wire_radius=0.0010262,
    )


def kw_quad():
    return dict(
        wires=square(s) + square(s2, 3.048),
        nsegs=7,
        feeds=[(4, None, 1.0)],
        wavelength=WL,
        wire_radius=0.0010262,
    )


def kw_v90():
    h = 2.5
    c, si = np.cos(np.pi / 4), np.sin(np.pi / 4)
    return dict(
        wires=[np.array([[-h * c, 0, h * si], [0, 0, 0], [h * c, 0, h * si]])],
        nsegs=14,
        wavelength=WL,
        wire_radius=0.0010262,
    )


def kw_loop1():
    """the same square as ONE closed polyline wire (kinks, not junctions)"""
    c = [(-s, -s), (s, -s), (s, s), (-s, s), (-s, -s)]
    return dict(
        wires=[np.array([[0.0, *p] for p in c])],
        nsegs=28,
        feeds=[(0, 0.5 * 2 * s, 1.0)],
        wavelength=WL,
        wire_radius=0.0010262,
    )


def z(kw, on, **more):
    cp.ENABLED = on
    try:
        return complex(
            np.ravel(BSplineSolver(**kw(), **more).compute_impedance()[0])[0]
        )
    finally:
        cp.ENABLED = True


for name, kw in (
    ("V 90", kw_v90),
    ("square, 1 wire", kw_loop1),
    ("square, 4 wires", kw_loop),
    ("quad", kw_quad),
):
    ref = z(kw, False, n_qp_pair=128, pair_order_ladder=())
    on = z(kw, True)
    off = z(kw, False)
    on128 = z(kw, True, n_qp_pair=128, pair_order_ladder=())
    r = abs(ref)
    print(
        f"{name}: ref {ref:.6f}  on {on:.6f} ({abs(on - ref) / r:.2e})  "
        f"off {off:.6f} ({abs(off - ref) / r:.2e})  on128 ({abs(on128 - ref) / r:.2e})",
        flush=True,
    )
