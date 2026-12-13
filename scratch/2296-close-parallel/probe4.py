"""momwire#2296 probe 4: the two slow-lane pins the close-pair rule moves.

sym4: the elt_whip sym4 deck's dense solve with the rule on and off, against
the sector route (the pin SYM4_DENSE is momwire 0.89.1's dense answer).

screen: the 12- and 48-radial surface screens (h = 2a over Sommerfeld soil):
the rule corrects the DIRECT term of the hub's close radial pairs but not
their images, which sit 4a below and are as close. Whether the direct-only
correction moves Z toward the quadrature-converged answer is measured
against n_qp_pair = 16 / 32 with the rule off (which refines direct and
image alike).

    python probe4.py sym4
    python probe4.py screen N
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "tests")
import test_rotational_off_axis_1897 as t1897  # noqa: E402
from test_remainder_pair_order_1189 import surface_screen_deck  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402


def sym4(rot, on):
    cp.ENABLED = on
    doc = json.load(gzip.open(t1897.SYM4, "rt"))
    s = BSplineSolver(
        wires=[np.array(w) for w in doc["wires"]],
        n_per_edge_per_wire=doc["n_per_edge_per_wire"],
        wire_radius=doc["wire_radius"],
        feeds=[(w, a, complex(*v)) for w, a, v in doc["feeds"]],
        junctions=[[(w, e) for w, e in j] for j in doc["junctions"]],
        wavelength=doc["wavelength"],
        ground_z=None,
        exact_kernel="auto",
        rotational_symmetry=rot,
    )
    Y = s.compute_y_matrix()
    omega = 2 * math.pi * 299792458.0 / doc["wavelength"]
    return t1897.loaded_zin(Y, 1 / (1j * omega * doc["post_c_farad"]))


def screen(n, on, q):
    cp.ENABLED = on
    s = BSplineSolver(**surface_screen_deck(n), n_qp_pair=q)
    return complex(np.ravel(s.compute_impedance()[0])[0])


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1] == "sym4":
        ref = t1897.SYM4_DENSE
        for rot, on in ((True, False), (True, True), (False, False), (False, True)):
            t0 = time.perf_counter()
            z = sym4(rot, on)
            print(
                f"route={'sector' if rot else 'dense'} rule={'on' if on else 'off'}: "
                f"{z:.10f}  vs pin {abs(z - ref) / abs(ref):.2e}  "
                f"({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
    else:
        n = int(sys.argv[2])
        rows = [(8, False), (8, True), (16, False), (16, True), (32, False), (32, True)]
        zs = {}
        for q, on in rows:
            t0 = time.perf_counter()
            zs[q, on] = screen(n, on, q)
            print(
                f"{n} radials n_qp_pair={q} rule={'on' if on else 'off'}: "
                f"{zs[q, on]:.10f} ({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
        top = zs[32, False]
        for k, z in zs.items():
            print(f"  {k}: |dZ|/|Z| vs (32, off) {abs(z - top) / abs(top):.2e}")
