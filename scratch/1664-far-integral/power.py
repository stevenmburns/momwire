import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import test_far_segment_integral_1664 as T
from momwire._far_readout import pattern_fields


def avg_gain(s, c, p_in, on):
    x, w = np.polynomial.legendre.leggauss(48)
    th = np.degrees(np.arccos(x))
    ph = np.linspace(0, 360, 49)[:-1]
    if on:
        mid, mom = s.far_elements(c)
    else:
        mid, mom, _n, _d = s.element_currents(c)
    _, _, gv, gh = pattern_fields(mid, mom, T.K, th, ph, T.FREE, 0.0, 7e6, p_in)
    return float(np.sum((gv + gh) * w[:, None]) / (2 * len(ph)))


for cls in (T.BSplineSolver, T.SinusoidalSolver):
    for n in (11, 21, 41):
        for kw, name in ((T.dipole(n), "dipole"), (T.bent(n), "bent")):
            s, c, p = T.solve(
                cls, dict(kw, wire_radius=1e-3), far_segment_integral=True
            )
            print(
                cls.__name__,
                name,
                n,
                "off",
                avg_gain(s, c, p, False) - 1,
                "on",
                avg_gain(s, c, p, True) - 1,
            )
