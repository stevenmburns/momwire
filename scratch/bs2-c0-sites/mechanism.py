"""Q1's mechanism: dI/ds just either side of a loaded point gap, one wire,
feed_break off (the C1 spline) and on (a C0 break at both gaps).

The dipole and load of `ladder.py` (the 50 ohm or the 2 uH, at 5/3 m), at
M = 48. The loaded solution is the port solution driven by the gap
voltages the port algebra leaves: V = Vs - Vn, Vn = Z_L I at the load.

    python mechanism.py
"""

from __future__ import annotations

import warnings

import numpy as np

import ladder
from common import series_rlc
from momwire import BSplineSolver

M = 48


def slopes(feed_break, z_load):
    s = BSplineSolver(
        wires=[np.array([ladder.P0, ladder._pt(ladder.LEN)])],
        n_per_edge_per_wire=[[M]],
        feeds=[(0, 5.0, 1.0 + 0j), (0, ladder.LEN / 6.0, 1.0 + 0j)],
        wavelength=ladder.WL,
        wire_radius=ladder.A,
        extended_kernel=True,
        feed_break=feed_break,
    )
    y = np.atleast_2d(np.asarray(s.compute_y_matrix(), dtype=complex))
    # Vs = (1, 0); I = Y (Vs - Vn), Vn = (0, Z_L I_2)
    v_load = -z_load * y[1, 0] / (1.0 + z_load * y[1, 1])
    v = np.array([1.0, v_load])
    c = np.asarray(s.compute_port_solution().coeffs) @ v
    h = ladder.LEN / M
    out = {}
    for name, s0 in (("load", ladder.LEN / 6.0), ("feed", 5.0)):
        d = s.current_slopes(c, [np.array([s0 - 1e-6 * h, s0 + 1e-6 * h])])[0]
        out[name] = d
    return out


def main():
    warnings.simplefilter("ignore")
    for label, zl in (("R50", 50.0), ("L2u", series_rlc(14e6, l=2e-6))):
        for fb in (False, True):
            r = slopes(fb, zl)
            for site, d in r.items():
                print(
                    f"{label} feed_break={fb!s:5} {site}: left {d[0]:.4e}  "
                    f"right {d[1]:.4e}  jump {d[1] - d[0]:.3e}"
                )


if __name__ == "__main__":
    main()
