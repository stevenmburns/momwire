"""momwire#2471: re-derive the #1201 references with the same-edge k^2 term in
closed form, by their own recipe (`scratch/2296-close-parallel/refs1201.py`):
the keyed Gauss rule at listing c with no cap. `off` is the old grid, and must
reproduce the value it replaces.

    python refs1201.py graze|12|48 C on|off
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_remainder_graded_1201 as t  # noqa: E402

from momwire import _bspline_kernels as kernels  # noqa: E402
from momwire import _quadrature, _remainder_graded  # noqa: E402
from momwire import bspline as bs  # noqa: E402

name, c, on = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "on"
real = _quadrature.remainder_qp_pairs


def tolerant(*a, **kw):
    kw["edge_tol"] = _remainder_graded.EDGE_TOL
    return real(*a, **kw)


if name == "graze":
    kw = t._grazing_wire(
        1.09e-4 * t._GRAZE_WL, ground_eps=(13.0, 0.005), ground_model="sommerfeld"
    )
else:
    kw = t.surface_screen_deck(int(name))
    bs._quadrature.remainder_qp_pairs = tolerant
bs._REMAINDER_GRADED = False
bs._REMAINDER_QP_C = c
bs._REMAINDER_QP_CAP = 1 << 20
kernels._SAME_EDGE_K2 = on
warnings.simplefilter("ignore")
t0 = time.perf_counter()
z = complex(
    np.ravel(bs.BSplineSolver(**kw, feed_break=False).compute_impedance()[0])[0]
)
ref = {"graze": t.REF_GRAZE, "12": t.REF_12, "48": t.REF_48}[name]
print(
    f"{name} c={c:g} closed form {'on' if on else 'off'}: complex({z.real!r}, {z.imag!r})"
    f"  {abs(z - ref) / abs(ref):.1e} from the test's value ({time.perf_counter() - t0:.0f} s)",
    flush=True,
)
