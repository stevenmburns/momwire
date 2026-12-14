"""momwire#2296: re-derive the #1201 screen references with the close-pair
rule on, by their own recipe (`tests/test_remainder_graded_1201.py`): the
keyed Gauss rule (`_REMAINDER_GRADED = False`) at listing c with no cap,
pairs listed with the graded route's TOLERANT broadside guard.

    python refs1201.py N C on|off
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "tests")
from test_remainder_pair_order_1189 import surface_screen_deck  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import _quadrature, _remainder_graded  # noqa: E402
from momwire import bspline as bs  # noqa: E402

n, c, on = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3] == "on"
real = _quadrature.remainder_qp_pairs


def tolerant(*a, **kw):
    kw["edge_tol"] = _remainder_graded.EDGE_TOL
    return real(*a, **kw)


bs._quadrature.remainder_qp_pairs = tolerant
bs._REMAINDER_GRADED = False
bs._REMAINDER_QP_C = c
bs._REMAINDER_QP_CAP = 1 << 20
cp.ENABLED = on
warnings.simplefilter("ignore")
t0 = time.perf_counter()
z, _ = bs.BSplineSolver(**surface_screen_deck(n)).compute_impedance()
z = complex(np.ravel(z)[0])
print(
    f"{n} radials c={c:g} rule={'on' if on else 'off'}: complex({z.real!r}, {z.imag!r}) ({time.perf_counter() - t0:.0f} s)"
)
