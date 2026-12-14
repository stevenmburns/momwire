"""momwire#2296: the 1368 radius-step continuity deck, Z with the close-pair
rule on and off, EK and reduced, at ratio 1.0 and 1.0001; and the census."""

import sys

import numpy as np

sys.path.insert(0, "tests")
from test_ek_continuous_1368 import _step  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402

for on in (False, True):
    cp.ENABLED = on
    for r in (1.0, 1.0001):
        z = {}
        for ek in (True, False):
            s = BSplineSolver(**_step(r), extended_kernel=ek)
            z[ek] = complex(np.ravel(s.compute_impedance()[0])[0])
            geom = s._build_geometry()
            I, J = s._close_pair_census(geom)
            a = s._seg_radius(geom)
            n_across = int(np.sum(a[I] != a[J])) if r != 1.0 else -1
            print(
                f"rule={on} r={r} ek={ek} Z={z[ek]:.10f} census={I.size} across={n_across} exact={s._exact_kernel_resolved()[0]}"
            )
        print(f"   E = {z[True] - z[False]:.10f}")
