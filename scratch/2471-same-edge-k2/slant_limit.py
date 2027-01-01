"""momwire#2471: fx_slant_base_source's Z_in on the cross-edge order that
`tests/test_touching_image_pairs_2367.py`'s SLANT_LIMIT names, with the
same-edge k^2 term in closed form and (off) on the old grid."""

from __future__ import annotations

import sys
from pathlib import Path

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_touching_image_pairs_2367 as t  # noqa: E402

from momwire import _bspline_kernels as kernels  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402

real = BSplineSolver.__init__
Q = 0


def init(self, *a, **kw):
    if Q:
        kw.update(n_qp_pair=Q, pair_order_ladder=())
    real(self, *a, **kw)


BSplineSolver.__init__ = init
for on in (False, True):
    kernels._SAME_EDGE_K2 = on
    for Q in (0, 64, 128):
        q, lad, y = t._render_slant()[-1]
        z = complex(1.0 / np.ravel(np.asarray(y))[0])
        print(
            f"closed form {'on' if on else 'off'} q={Q or 'default'} n_qp_pair={q}"
            f" ladder={lad} Z={z.real:.9f}{z.imag:+.9f}j",
            flush=True,
        )
