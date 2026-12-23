"""momwire#2407: sector vs dense with the exact ring kernel. Invented decks.

A: 16 buried radials (6 m, 0.15 m deep) on a buried riser fed at its centre
   (the break is buried, so "auto" asks it), a 10 m mast above; soil 13, 5 mS/m.
B: an elevated 8-radial ground plane (5 m mast, 5 m radials at 1 m), a = 5 mm,
   mast at 40 segments, fed at a segment centre: the break halves are 12.5
   radii (< 20); Sommerfeld ground.
C: an elevated 8-radial ground plane with a fat mast (a = 50 mm at 0.125 m
   segments: 2.5 radii), feed_break off: the short segments engage "auto".
"""

import math
import sys
import warnings

import numpy as np

from momwire import BSplineSolver

C0 = 299792458.0


def _eps(er, sigma, f):
    return complex(er, -sigma / (2 * math.pi * f * 8.854187817e-12))


def deck_a(n_rad=16, n_rad_seg=12):
    f = 14e6
    depth, radial, mast = 0.15, 6.0, 10.0
    wires = []
    for i in range(n_rad):
        th = 2 * math.pi * i / n_rad
        c, s = math.cos(th), math.sin(th)
        wires.append(np.array([(0, 0, -depth), (radial * c, radial * s, -depth)]))
    wires.append(np.array([(0.0, 0.0, -depth), (0.0, 0.0, 0.0)]))
    wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 0.0, mast)]))
    r = n_rad
    junc = [
        [(i, "start") for i in range(n_rad)] + [(r, "start")],
        [(r, "end"), (r + 1, "start")],
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[n_rad_seg]] * n_rad + [[3], [20]],
        wavelength=C0 / f,
        wire_radius=0.006,
        junctions=junc,
        feeds=[(r, depth / 2, 1 + 0j)],  # centre of the riser's middle segment
        ground_z=0.0,
        ground_eps=_eps(13.0, 0.005, f),
        ground_model="sommerfeld",
    )


def _gp(a, n_mast, feed_arc, ground):
    f = 14e6
    h0 = 1.0
    wires = [np.array([[0, 0, h0], [0, 0, h0 + 5.0]])]
    for i in range(8):
        t = 2 * math.pi * i / 8
        wires.append(np.array([[0, 0, h0], [5 * math.cos(t), 5 * math.sin(t), h0]]))
    junc = [[(0, "start")] + [(i + 1, "start") for i in range(8)]]
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=[[n_mast]] + [[20]] * 8,
        wire_radius=a,
        wavelength=C0 / f,
        junctions=junc,
        feeds=[(0, feed_arc, 1 + 0j)],
    )
    if ground:
        kw.update(
            ground_z=0.0, ground_eps=_eps(13.0, 0.005, f), ground_model="sommerfeld"
        )
    return kw


def deck_b():
    return _gp(0.005, 40, 0.125 * 2.5, True)  # centre of mast segment 2


def deck_c():
    return _gp(0.05, 40, 0.125 * 2.0, False)  # a knot; feed_break off


DECKS = {"A": (deck_a, True), "B": (deck_b, True), "C": (deck_c, False)}


def build(name, ek, rot, **kw):
    make, fb = DECKS[name]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        s = BSplineSolver(
            **make(), feed_break=fb, exact_kernel=ek, rotational_symmetry=rot, **kw
        )
    dec = [
        str(w.message)[:140]
        for w in wl
        if type(w.message).__name__ == "RotationalSymmetryDeclined"
    ]
    return s, dec


def z_of(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return complex(np.atleast_1d(s.compute_impedance()[0])[0])


def run(name, ek):
    fb = DECKS[name][1]
    sd, _ = build(name, ek, False)
    zd = z_of(sd)
    sr, dec = build(name, ek, True)
    zr = z_of(sr)
    rel = abs(zr - zd) / abs(zd)
    print(
        f"{name} fb={fb} ek={ek!s:5}: dense ek={sd.exact_kernel!s:5} "
        f"Z={zd.real:.10f}{zd.imag:+.10f}j | sector rot="
        f"{sr._rotational_map is not None!s:5} ek={sr.exact_kernel!s:5} "
        f"Z={zr.real:.10f}{zr.imag:+.10f}j | rel={rel:.2e}"
        + (f" | declined: {dec[0]}" if dec else ""),
        flush=True,
    )
    return rel


if __name__ == "__main__":
    names = sys.argv[1:] or list(DECKS)
    for name in names:
        for ek in ("auto", True, False):
            try:
                run(name, ek)
            except Exception as exc:  # noqa: BLE001 -- a refusal is a row
                print(f"{name} ek={ek}: {type(exc).__name__}: {str(exc)[:200]}")
