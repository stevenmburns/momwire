"""momwire#2418 fix: fx_slant_base_source quadrature limit, re-measured.

tests/test_touching_image_pairs_2367.py pins the slant deck (whose bs2 auto
decision this fix turns on: a buried node gap, estimate 3.2e-3) at its base-8
answer against the base-384, no-ladder answer. That limit was measured with
the exact kernel off; this re-measures it on this branch, by forcing every
BSplineSolver the NEC-5 seam builds to n_qp_pair = Q, pair_order_ladder = ().
Usage: slant_limit.py Q [Q ...]
"""

import sys
import warnings
from pathlib import Path

from momwire import BSplineSolver
from momwire import _bspline_close_pairs as cp
from momwire.dropin.nec5 import _serve, _shell

ROOT = Path(__file__).resolve().parents[2]
SLANT = ROOT / "tests/fixtures/razor_printout_crossing/slant_base_source.nec"
ACC = (cp._HAVE_ACCEL, cp._HAVE_ACCEL_IMAGE)
orig_init = BSplineSolver.__init__
seen = []
real = _serve._port_solution


def spy(solver, shared):
    sol = real(solver, shared)
    seen.append(
        (solver.n_qp_pair, solver.pair_order_ladder, solver.exact_kernel, sol.y)
    )
    return sol


_serve._port_solution = spy
for q in (int(x) for x in sys.argv[1:]):

    def init(self, *a, _q=q, **kw):
        if _q:
            kw.update(n_qp_pair=_q, pair_order_ladder=())
        orig_init(self, *a, **kw)

    BSplineSolver.__init__ = init
    cp._HAVE_ACCEL = ACC[0] and q <= 128
    cp._HAVE_ACCEL_IMAGE = ACC[1] and q <= 128
    seen.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _shell.render(_shell.read_deck(SLANT), basis="bs2", dialect="nec5")
    for nq, lad, ek, y in seen:
        import numpy as np

        z = complex(1.0 / np.ravel(np.asarray(y))[0])
        print(
            f"q={q} n_qp_pair={nq} ladder={lad} exact={ek} Z={z.real:.9f}{z.imag:+.9f}j",
            flush=True,
        )
