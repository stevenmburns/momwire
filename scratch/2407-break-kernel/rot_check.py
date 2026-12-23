"""Does the rotational sector route survive feed_break on? Invented ground-plane
vertical (5 m mast, 8 x 5 m radials at 1 m, mast fed 0.5 m up), 14 MHz."""

import math
import time
import warnings
import numpy as np
from momwire import BSplineSolver

C0 = 299792458.0
f = 14e6


def deck(gnd):
    h0 = 1.0
    wires = [np.array([[0, 0, h0], [0, 0, h0 + 5.0]])]
    for i in range(8):
        a = 2 * math.pi * i / 8
        wires.append(np.array([[0, 0, h0], [5 * math.cos(a), 5 * math.sin(a), h0]]))
    junc = [[(0, "start")] + [(i + 1, "start") for i in range(8)]]
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=[[20]] * 9,
        wire_radius=1e-3,
        wavelength=C0 / f,
        junctions=junc,
        feeds=[(0, 0.125 * 5 / 5 * 1.0 + 0.0, 1 + 0j)],
    )
    kw["feeds"] = [(0, 0.375, 1 + 0j)]  # centre of mast segment 2 (h = 0.25 m)
    if gnd:
        kw.update(
            ground_z=0.0,
            ground_eps=complex(13, -0.005 / (2 * math.pi * f * 8.854e-12)),
            ground_model="sommerfeld",
        )
    return kw


for gnd in (False, True):
    for fb, ek in ((False, "auto"), (True, "auto"), (True, False)):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            t = time.time()
            s = BSplineSolver(
                **deck(gnd), feed_break=fb, exact_kernel=ek, rotational_symmetry=True
            )
            z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
        print(
            f"ground={gnd} fb={fb} ek={ek}: rot={s.rotational_symmetry!r} ek_resolved={s.exact_kernel} Z={z:.4f} t={time.time() - t:.2f}s"
        )
        for w in wl:
            m = str(w.message)
            if "rotational" in m.lower() or "feed_break" in m.lower():
                print("    warn:", type(w.message).__name__, m[:230])
