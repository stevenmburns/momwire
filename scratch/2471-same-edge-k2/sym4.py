"""momwire#2471: SYM4_DENSE (`tests/test_rotational_off_axis_1897.py`) with the
same-edge k^2 term in closed form, on the dense and the sector route, and on
the old grid at orders 4 and 32.

    python sym4.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import gzip  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import test_rotational_off_axis_1897 as t  # noqa: E402

from momwire import _bspline_kernels as kernels  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402

doc = json.load(gzip.open(t.SYM4, "rt"))
omega = 2 * math.pi * 299792458.0 / doc["wavelength"]


def z(closed, order, rotational):
    kernels._SAME_EDGE_K2 = closed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=[np.array(w) for w in doc["wires"]],
            n_per_edge_per_wire=doc["n_per_edge_per_wire"],
            wire_radius=doc["wire_radius"],
            feeds=[(w, a, complex(*v)) for w, a, v in doc["feeds"]],
            junctions=[[(w, e) for w, e in j] for j in doc["junctions"]],
            wavelength=doc["wavelength"],
            ground_z=None,
            exact_kernel="auto",
            rotational_symmetry=rotational,
            feed_break=False,
            n_qp_pair_same_edge=order,
        )
        y = s.compute_y_matrix()
    return complex(t.loaded_zin(y, 1 / (1j * omega * doc["post_c_farad"])))


for closed, order, rotational in (
    (True, 4, True),
    (True, 4, False),
    (True, 16, True),
    (False, 4, True),
    (False, 32, True),
):
    t0 = time.perf_counter()
    v = z(closed, order, rotational)
    print(
        f"closed form {'on ' if closed else 'off'} order {order:2d} "
        f"{'sector' if rotational else 'dense '} {v!r} "
        f"{abs(v - t.SYM4_DENSE) / abs(t.SYM4_DENSE):.1e} from the test's value "
        f"({time.perf_counter() - t0:.0f} s)",
        flush=True,
    )
