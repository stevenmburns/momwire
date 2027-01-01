# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""#2410's lossy dipole (1e5 ohm/m) with the EXTENDED kernel asked for, as an EK
deck and the NEC-5 dialect do: offset left after feed_gap under exact_kernel
"auto" (and what ran), and the error it leaves in Z."""

import numpy as np
import lossy as Q
from momwire.bspline import BSplineSolver
from momwire._wire_loading import DistributedRLC

R = Q.drawn(1e5, 1e-3, 0.5 / 240, k=15, per=12, hend=Q.A / 8)
par = np.array([(0.2, -0.26, 0), (0.2, 0.26, 0)])
z = DistributedRLC("parallel", r=1e5)


def S(n, kind):
    k = dict(
        wavelength=Q.C0 / Q.F,
        wire_radius=Q.A,
        exact_kernel="auto",
        extended_kernel=True,
        feed_gap=True,
    )
    if kind == "two":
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
            distributed_rlc=[z, z, None],
            **k,
        )
    n += kind == "centre"
    return BSplineSolver(
        wires=[np.array([(0, -0.25, 0), (0, 0.25, 0)]), par],
        n_per_edge_per_wire=[[n], [n]],
        feeds=[(0, 0.25, 1.0)],
        distributed_rlc=[z, None],
        **k,
    )


for n in (40, 84, 126, 168, 240, 296, 332, 500, 900):
    o = []
    for kind in ("centre", "knot", "two"):
        s = S(n, kind)
        y = complex(s.compute_y_matrix()[0, 0])
        o.append(
            f"{kind} {(y - R) / Q.U:.3f} {100 * abs(R / y - 1):5.2f}% exact {int(s.exact_kernel)}"
        )
    print(f"n {n} h/a {1000 / n:5.2f}  " + "   ".join(o), flush=True)
