"""momwire#2296: the values the round-3 pins move to (Haswell)."""

import sys
import warnings

import numpy as np

sys.path.insert(0, "tests")
warnings.simplefilter("ignore")

from momwire.bspline import BSplineSolver  # noqa: E402

import test_eznec_gyrator_1134 as G  # noqa: E402
import test_bspline_junction_ports_crossing_1487 as P  # noqa: E402

rows = G.run("Cardioidmodnec2.nec").sources
print("gyrator", repr(rows[0].impedance), repr(rows[1].impedance), flush=True)

wavelength, half = 299.792458 / 30.0, 2.5
common = dict(wire_radius=0.001, wavelength=wavelength, degree=2)
cut = BSplineSolver(
    wires=[
        np.array([[0.0, -half, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, half, 0.0]]),
    ],
    n_per_edge_per_wire=[[5], [5]],
    feeds=[],
    junctions=[[(0, "end"), (1, "start")]],
    node_gaps=[(1, "start", 1.0 + 0j)],
    **common,
)
whole = BSplineSolver(
    wires=[np.array([[0.0, -half, 0.0], [0.0, half, 0.0]])],
    n_per_edge_per_wire=[[10]],
    feeds=[(0, half, 1.0 + 0j)],
    **common,
)
zc = 1.0 / cut.compute_port_solution().y[0, 0]
zw = 1.0 / whole.compute_port_solution().y[0, 0]
print(
    "drive cut",
    repr(complex(zc)),
    "whole",
    repr(complex(zw)),
    "ratio",
    abs(zc - zw) / abs(zw),
    flush=True,
)
for c, f in P._UNCHANGED:
    print("1487", c, f, repr(complex(P._z(c, f, "end"))), flush=True)
