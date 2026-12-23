"""momwire#2407, rotated images broken alike: the lone break on a radial
screen, sector route against dense, images-broken against the one break, and
both against a fine mesh. Invented decks only.

Run: python scratch/2407-rotated-siblings/measure.py [--json out.jsonl]
"""

import json
import math
import sys
import warnings

import numpy as np

from momwire import BSplineSolver
from momwire._rotational_symmetry import RotationalSymmetryDeclined

WL = 40.0
ZL = 100 + 200j  # the lone radial's load
SOIL = (13.0, 0.005)


def elevated(kind, mult=1, n_rad=8, all_ports=False):
    """A 10 m vertical, 3 m up, over `n_rad` 10 m radials in free space, fed
    at the centre of the mast's segment 2 (of 11); a second port at the
    centre of radial 0's segment 3 (of 7), a load or a 1 V feed. `mult`
    multiplies every count (odd, so the ports stay on centres).
    `all_ports`: a 0 V port at the same site on every radial, the dense
    spelling of every image broken."""
    wires = [np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 13.0)])]
    for i in range(n_rad):
        p = 2 * math.pi * i / n_rad
        wires.append(
            np.array([(0.0, 0.0, 3.0), (10 * math.cos(p), 10 * math.sin(p), 3.0)])
        )
    nm, nr = 11 * mult, 7 * mult
    v = 0j if kind == "load" else 1 + 0j
    feeds = [(0, 2.5 * 10.0 / 11, 1 + 0j), (1, 3.5 * 10.0 / 7, v)]
    if all_ports:
        feeds += [(1 + i, 3.5 * 10.0 / 7, 0j) for i in range(1, n_rad)]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nm]] + [[nr]] * n_rad,
        wire_radius=5e-4,
        wavelength=WL,
        degree=2,
        feeds=feeds,
        junctions=[((0, "start"), *((1 + i, "start") for i in range(n_rad)))],
    )


def buried(mult=1, n_rad=16, all_ports=False, **_):
    """16 buried radials (6.334 m, 0.15 m down, 6 segments) to a hub, a rise
    to z = 0 (3), a mast (8) fed at its segment 0's centre, Sommerfeld soil
    (13, 5 mS/m); a 0 V port at the centre of radial 0's segment 2."""
    R, D, M = 6.334, 0.15, 10.556
    wires = []
    for i in range(n_rad):
        p = 2 * math.pi * i / n_rad
        c, s = math.cos(p), math.sin(p)
        c = 0.0 if abs(c) < 1e-15 else c
        s = 0.0 if abs(s) < 1e-15 else s
        wires.append(np.array([(0.0, 0.0, -D), (R * c, R * s, -D)]))
    wires.append(np.array([(0.0, 0.0, -D), (0.0, 0.0, 0.0)]))
    wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 0.0, M)]))
    n_w = len(wires)
    npe = [[6 * mult]] * n_rad + [[3 * mult], [8 * mult]]
    # mast seg 0 centre at mult 1 = 0.5*M/8; keep the arc and use odd mult
    feeds = [(n_w - 1, 0.5 * M / 8, 1 + 0j), (0, 2.5 * R / 6, 0j)]
    if all_ports:
        feeds += [(i, 2.5 * R / 6, 0j) for i in range(1, n_rad)]
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        degree=2,
        wavelength=42.2,
        wire_radius=0.001,
        feeds=feeds,
        ground_z=0.0,
        ground_eps=SOIL,
        ground_model="sommerfeld",
    )


def zin(Y, kind):
    Y = np.asarray(Y)[:2, :2]
    if kind == "feed":
        return 1.0 / (Y[0, 0] + Y[0, 1])
    yl = 1.0 / ZL
    return 1.0 / (Y[0, 0] - Y[0, 1] * Y[1, 0] / (Y[1, 1] + yl))


def build(d, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s = BSplineSolver(**d, feed_break=True, **kw)
    dec = [
        str(w.message)
        for w in rec
        if issubclass(w.category, RotationalSymmetryDeclined)
    ]
    return s, dec


def rel(a, b):
    return abs(a - b) / abs(b)


def row(name, make, kind, ref_mult, ek=False):
    route, dec = build(
        make(kind=kind), partial_rotational_symmetry=True, exact_kernel=ek
    )
    y_route = np.asarray(route.compute_y_matrix())
    smap = route._rotational_map
    reading = (
        None
        if smap is None
        else (
            "split"
            if smap.split is not None
            else "mirror"
            if smap.group is not None
            else "harmonic"
        )
    )
    one, _ = build(make(kind=kind), exact_kernel=ek)
    y_one = np.asarray(one.compute_y_matrix())
    allp, _ = build(make(kind=kind, all_ports=True), exact_kernel=ek)
    y_all = np.asarray(allp.compute_y_matrix())[:2, :2]
    fine, _ = build(make(kind=kind, mult=ref_mult), exact_kernel=ek)
    y_fine = np.asarray(fine.compute_y_matrix())
    z_route, z_one, z_all, z_fine = (
        zin(y, kind) for y in (y_route, y_one, y_all, y_fine)
    )
    out = dict(
        deck=name,
        kind=kind,
        exact_kernel=ek,
        rot=smap is not None,
        reading=reading,
        declined=dec[0] if dec else None,
        exact_kernel_route=bool(route.exact_kernel),
        exact_kernel_dense=bool(one.exact_kernel),
        z_route=[z_route.real, z_route.imag],
        z_one=[z_one.real, z_one.imag],
        z_images=[z_all.real, z_all.imag],
        z_fine=[z_fine.real, z_fine.imag],
        ref_mult=ref_mult,
        route_vs_images_Y=float(
            np.max(np.abs(y_route - y_all)) / np.max(np.abs(y_all))
        ),
        route_vs_one_Y=float(np.max(np.abs(y_route - y_one)) / np.max(np.abs(y_one))),
        images_vs_one_Z=rel(z_all, z_one),
        one_vs_fine_Z=rel(z_one, z_fine),
        images_vs_fine_Z=rel(z_all, z_fine),
        route_vs_fine_Z=rel(z_route, z_fine),
    )
    return out


if __name__ == "__main__":
    rows = [
        row("8-radial elevated, load on radial 0", elevated, "load", 9),
        row("8-radial elevated, feed on radial 0", elevated, "feed", 9),
        row("16-radial buried, load on radial 0", buried, "load", 3),
        row("16-radial buried, load on radial 0", buried, "load", 3, ek="auto"),
        row("8-radial elevated, load on radial 0", elevated, "load", 9, ek="auto"),
    ]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    for r in rows:
        print(json.dumps(r))
    if out:
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
