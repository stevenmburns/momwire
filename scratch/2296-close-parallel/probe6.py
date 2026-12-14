"""momwire#2296 round 2: do the touching (bend / junction) pairs move a pin
toward the quadrature limit? Rule off at q = 8..128 (ladder off) against the
rule on at the default order, on the moved pins' decks (V dipole d=1, d=2)."""

import sys
import warnings

import numpy as np

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver

warnings.simplefilter("ignore")
HD = 0.962 * 22 / 4
c30, s30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
V = [np.array([[-HD * c30, 0.0, HD * s30], [0.0, 0.0, 0.0], [HD * c30, 0.0, HD * s30]])]


def z(deg, nsegs, on, **kw):
    cp.ENABLED = on
    try:
        return BSplineSolver(
            wires=V, nsegs=nsegs, degree=deg, **kw
        ).compute_impedance()[0]
    finally:
        cp.ENABLED = True


for deg, nsegs in ((1, 10), (2, 10)):
    ref = z(deg, nsegs, False, n_qp_pair=128, pair_order_ladder=())
    print(f"d={deg} n={nsegs} ref(off,q128)={ref:.10f}", flush=True)
    for q in (8, 16, 32, 64):
        zz = z(deg, nsegs, False, n_qp_pair=q, pair_order_ladder=())
        print(
            f"  off q={q:3d} {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True
        )
    for q in (8, 128):
        zz = z(deg, nsegs, True, n_qp_pair=q, pair_order_ladder=())
        print(
            f"  on  q={q:3d} {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True
        )
    zz = z(deg, nsegs, True)
    print(f"  on  default {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True)
    zz = z(deg, nsegs, False)
    print(f"  off default {zz:.10f} rel {abs(zz - ref) / abs(ref):.3e}", flush=True)
sys.exit(0)
