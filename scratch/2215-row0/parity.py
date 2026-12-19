"""momwire#2215: the executables' TransmittedGrid (C++ `make_grid`) against
Python's, on refined and unrefined cells: same subdivision, same lattice,
same bytes."""

import math
import numpy as np
from momwire._accel import acc
from momwire import _sommerfeld_transmitted as t

C0 = 299792458.0
E0 = 8.8541878128e-12
for er, sg, f, zp, rt in [
    (5, 1e-3, 28.4, 0.3, 2.0),
    (13, 5e-3, 7.1, 0.15, 2.0),
    (3, 1e-4, 14, 0.05, 2.0),
    (13, 5e-3, 28.4, 0.05, 3.0),
    (80, 0.01, 7.0, 0.1, 1.0),
    (13, 5e-3, 28.4, 0.3, 0.6),
]:
    om = 2 * math.pi * f * 1e6
    kp = om / C0
    et = complex(er, -sg / (om * E0))
    lam = 2 * math.pi / kp
    g = t.TransmittedGrid(et, kp, rt * lam, zp, zp, rtol=1e-9, omega=om)
    c = acc.transmitted_grid_core(et, kp, rt * lam, zp, zp, om, t._MU0, None)
    same = (
        c["n_r"] == g.n_r
        and c["dlnr"] == g.dlnr
        and c["lnr0"] == g.lnr0
        and c["n_th"] == g.n_th
        and c["dth"] == g.dth
    )
    bits = np.array_equal(
        np.asarray(c["vals"]).view(np.uint64), g._vals.view(np.uint64)
    )
    d = float(np.max(np.abs(np.asarray(c["vals"]) - g._vals)) / np.max(np.abs(g._vals)))
    print(f"maxdiff {d:.2e} ", end="")
    print(
        f"{er},{sg},{f}MHz zp {zp} {rt}wl: n_sub {g.r_subdiv} m {g.th_subdiv} n_th {g.n_th} n_r {g.n_r} lattice-equal {same} bytes-equal {bits}"
    )
