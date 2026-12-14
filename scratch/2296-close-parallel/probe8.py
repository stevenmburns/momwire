"""momwire#2296 round 2: the #1971 hairpin (tests/test_bs2_census_same_edge_
2063.py::hairpin) under refinement: legs at 21 m segments (m = 1, 4, 16),
the 2 mm bridge kept at its 21, bs2 with the close-pair rule on and off.
Which way does the default-order answer converge?"""

import sys
import warnings

sys.path.insert(0, "tests")
from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from test_bs2_census_same_edge_2063 import hairpin  # noqa: E402

warnings.simplefilter("ignore")


def z(m, on, **kw):
    deck = hairpin()
    deck["n_per_edge_per_wire"] = [[21 * m], [21], [21 * m]]
    cp.ENABLED = on
    try:
        return complex(BSplineSolver(**deck, **kw).compute_impedance()[0])
    finally:
        cp.ENABLED = True


for m in (1, 4, 16):
    on = z(m, True)
    off = z(m, False)
    line = f"m={m:2d} on {on:.8f}  off {off:.8f}  |on-off|/|on| {abs(on - off) / abs(on):.2e}"
    if m < 16:
        ref = z(m, False, n_qp_pair=64, pair_order_ladder=())
        line += f"  q64-off {ref:.8f}  on vs q64 {abs(on - ref) / abs(ref):.2e}"
        line += f"  off vs q64 {abs(off - ref) / abs(ref):.2e}"
    print(line, flush=True)
