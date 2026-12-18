"""Q4: a bend away from the feed, as a C0 node or inside a C1 spline.

bs2 puts a C0 node wherever two WIRES meet (each end keeps its value-1
boundary basis and a KCL row ties them), but a bend INSIDE one polyline is a
simple knot of one spline: C1 in arclength across the corner. Which one a
deck gets depends on the front end: `momwire.deck._polylines` (the nec2 and
nec4 dialects, transcribed from antennaknobs) chains every degree-2 node
into one polyline, so two GW cards meeting at a bend are C1 there; the NEC-5
seam keeps one polyline per GW, so they are C0.

Two invented shapes, 14 MHz, a = 0.5 mm, 10 m up, free space, fed at the
centre by a node gap (C0 at the feed in every bs2 spelling, so the feed's
own fault, momwire#2407, is out of the comparison):

- bent: a 5 m centre run along y, each end bent 90 deg straight down for
  2.5 m (10 m of wire);
- vee:  the same, each end bent 45 deg down instead (a shallow bend).

n is segments per 2.5 m piece (the wire has 4n).

Spellings:
  junc      bs2, four wires, a junction at each bend (C0)
  poly      bs2, two polylines meeting at the feed, each bending once (C1
            at the bend)
  bs1       degree 1, the poly spelling (C0 everywhere)
  razor2p   the poly spelling, a knot feed on one polyline
  sin       sinusoidal, one polyline with 2n+1 on the centre run (the feed
            at a segment centre)

    python bends.py OUT.json
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from common import y_of

from momwire import BSplineSolver
from momwire.razor import RazorSolver
from momwire.sinusoidal import SinusoidalSolver

F = 14e6
WL = 299.792458e6 / F
A = 5e-4
# Both deck seams solve with the extended thin-wire kernel; so does this.
EK = True
H = 10.0
NS = (3, 6, 12, 24, 48, 96, 192)


def shape(kind):
    """(B0, K0, C, K1, B1): the ends, the bends and the feed."""
    drop = math.radians(90.0 if kind == "bent" else 45.0)
    dy, dz = 2.5 * math.cos(drop), 2.5 * math.sin(drop)
    k0, k1 = np.array([0.0, -2.5, H]), np.array([0.0, 2.5, H])
    return (
        k0 + np.array([0.0, -dy, -dz]),
        k0,
        np.array([0.0, 0.0, H]),
        k1,
        k1 + np.array([0.0, dy, -dz]),
    )


def _bs(**kw):
    return BSplineSolver(wavelength=WL, wire_radius=A, extended_kernel=EK, **kw)


def junc(kind, n):
    b0, k0, c, k1, b1 = shape(kind)
    s = _bs(
        wires=[np.array(p) for p in ([b0, k0], [k0, c], [c, k1], [k1, b1])],
        n_per_edge_per_wire=[[n], [n], [n], [n]],
        feeds=[],
        junctions=[
            [(0, "end"), (1, "start")],
            [(1, "end"), (2, "start")],
            [(2, "end"), (3, "start")],
        ],
        node_gaps=[(1, "end", 1.0 + 0j)],
    )
    return y_of(s)


def poly(kind, n, degree=2):
    b0, k0, c, k1, b1 = shape(kind)
    s = _bs(
        wires=[np.array([b0, k0, c]), np.array([c, k1, b1])],
        n_per_edge_per_wire=[[n, n], [n, n]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        degree=degree,
    )
    return y_of(s)


def razor(kind, n):
    b0, k0, c, k1, b1 = shape(kind)
    s = RazorSolver(
        wires=[np.array([b0, k0, k1, b1])],
        n_per_edge_per_wire=[[n, 2 * n, n]],
        feeds=[(0, 5.0, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        extended_kernel=EK,
        nec5_quadrature=True,
    )
    return y_of(s)


def sin(kind, n):
    b0, k0, c, k1, b1 = shape(kind)
    s = SinusoidalSolver(
        wires=[np.array([b0, k0, k1, b1])],
        n_per_edge_per_wire=[[n, 2 * n + 1, n]],
        feeds=[(0, 5.0, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        extended_kernel=EK,
    )
    return y_of(s)


SPELLINGS = {
    "junc": junc,
    "poly": poly,
    "bs1": lambda k, n: poly(k, n, degree=1),
    "razor2p": razor,
    "sin": sin,
}


def main(argv):
    out_path = argv[1]
    warnings.simplefilter("ignore")
    res = {}
    for kind in ("bent", "vee"):
        for name, fn in SPELLINGS.items():
            for n in NS:
                t = time.perf_counter()
                z = 1.0 / complex(fn(kind, n)[0, 0])
                res.setdefault(kind, {}).setdefault(name, {})[str(n)] = [z.real, z.imag]
                print(kind, name, n, z, f"{time.perf_counter() - t:.1f}s", flush=True)
                with open(out_path, "w") as fh:
                    json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv)
