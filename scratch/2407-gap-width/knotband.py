# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The knot port between h/a 1 and 12 on #2410's lossy dipole (1e5 ohm/m):
offset left after feed_gap, knot on one wire / two wires with a node gap,
exact_kernel auto and True, feed exactly in the middle."""

import numpy as np
import lossy as Q
from momwire.bspline import BSplineSolver
from momwire._wire_loading import DistributedRLC

R = Q.drawn(1e5, 1e-3, 0.5 / 240, k=15, per=12, hend=Q.A / 8)
par = np.array([(0.2, -0.26, 0), (0.2, 0.26, 0)])
z = DistributedRLC("parallel", r=1e5)


def one(n, ek):
    return BSplineSolver(
        wires=[np.array([(0, -0.25, 0), (0, 0.25, 0)]), par],
        n_per_edge_per_wire=[[n], [n]],
        feeds=[(0, 0.25, 1.0)],
        wavelength=Q.C0 / Q.F,
        wire_radius=Q.A,
        exact_kernel=ek,
        distributed_rlc=[z, None],
        feed_gap=True,
    )


def two(n, ek):
    return BSplineSolver(
        wires=[
            np.array([(0, -0.25, 0), (0, 0, 0)]),
            np.array([(0, 0, 0), (0, 0.25, 0)]),
            par,
        ],
        n_per_edge_per_wire=[[n // 2], [n // 2], [n]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(1, "start", 1.0)],
        wavelength=Q.C0 / Q.F,
        wire_radius=Q.A,
        exact_kernel=ek,
        distributed_rlc=[z, z, None],
        feed_gap=True,
    )


def cen(n, ek):
    return Q.build([(Q.L, n + 1)], n, [(0, Q.L / 2, 1.0)], 1e5, feed_gap=True)


for n in (84, 126, 168, 200, 240, 250, 260, 296, 332, 400, 500, 700, 900):
    print(
        f"n {n} h/a {1000 / n:5.2f} "
        + "  ".join(
            f"{f.__name__} {ek} {(complex(f(n, ek).compute_y_matrix()[0, 0]) - R) / Q.U:.3f}"
            for f in (one, two, cen)
            for ek in (("auto", True) if f is not cen else ("auto",))
        ),
        flush=True,
    )
