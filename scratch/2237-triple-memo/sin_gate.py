"""In-process byte gate for SinusoidalSolver's crossing (point-observer)
route: memo on vs off, raw bits of coeffs and y."""

import sys
import warnings

sys.path.insert(0, "tests")
import numpy as np
from test_sin_crossing_serve_1223 import SOIL_A, _make  # noqa: E402
from momwire import _crossing_fill as cf
from momwire.sinusoidal import SinusoidalSolver

warnings.simplefilter("ignore")
bad = 0
for deck in ("rod", "lean"):
    for n in (9, 15):
        out = []
        for memo in (True, False):
            cf._ROW_WEIGHTS_MEMO = memo
            cf._ROW_WEIGHTS_STATS.update(hits=0, misses=0)
            ps = _make(SinusoidalSolver, deck, SOIL_A, n).compute_port_solution()
            out.append(
                (
                    np.asarray(ps.coeffs).tobytes() + np.asarray(ps.y).tobytes(),
                    dict(cf._ROW_WEIGHTS_STATS),
                )
            )
        same = out[0][0] == out[1][0]
        bad += not same
        print(
            deck,
            n,
            "SAME" if same else "DIFF",
            "memo stats",
            out[0][1],
            "off stats",
            out[1][1],
        )
print("BAD", bad)
