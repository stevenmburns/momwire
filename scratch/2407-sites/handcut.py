"""Reference spelling: the R deck (10 m, 11 segments, 50 ohm at segment 3)
with the wire split by hand at the load into two wires meeting there, the
load a node-gap port, against feed_break on the one wire."""

import numpy as np
from momwire.bspline import BSplineSolver
from sites_ladder import WL, A, zin, z_series

for m in (1, 3, 9):
    n = 11 * m
    h = 10.0 / n
    k = m * 2 + (m + 1) // 2  # the load's segment, 1-based
    ys = -5.0 + (k - 0.5) * h
    one = BSplineSolver(
        wires=[np.array([(0, -5.0, 0), (0, 5.0, 0)])],
        n_per_edge_per_wire=[[n]],
        feeds=[(0, 5.0, 1 + 0j), (0, (k - 0.5) * h, 0j)],
        wavelength=WL,
        wire_radius=A,
        feed_break=True,
    )
    w0 = np.array([(0, -5.0, 0), (0, ys - h / 2, 0), (0, ys, 0)])
    w1 = np.array([(0, ys, 0), (0, ys + h / 2, 0), (0, 5.0, 0)])
    cut = BSplineSolver(
        wires=[w0, w1],
        n_per_edge_per_wire=[[k - 1, 1], [1, n - k]],
        feeds=[(1, -ys, 1 + 0j)],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 0j)],
        wavelength=WL,
        wire_radius=A,
        feed_break=True,
    )
    Y1 = np.asarray(one.compute_port_solution().y)
    Y2 = np.asarray(cut.compute_port_solution().y)

    def net(Y):
        Yn = np.zeros_like(Y)
        Yn[1, 1] = 1 / z_series(r=50.0)
        return Yn

    z1, z2 = zin(Y1, net(Y1)), zin(Y2, net(Y2))
    print(
        f"x{m}: one wire + feed_break {z1:.9f}  hand cut {z2:.9f}  rel {abs(z1 - z2) / abs(z2):.1e}"
    )
