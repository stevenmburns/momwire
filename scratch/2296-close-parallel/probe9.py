"""momwire#2296 round 2: the moved goldens' feed lines, rule on at the default
order against the rule off at q = 32 / 64 (ladder off), through the golden
renderer (`scripts/golden_printouts.render`). Whether the printed feed Z moved
toward the quadrature limit."""

import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "tests")
import golden_printouts as G  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import bspline as B  # noqa: E402


def feed(text):
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            return lines[i + 4]
    return None


def render(deck, on, q=None):
    cp.ENABLED = on
    saved = B.DEFAULT_N_QP_PAIR, B.BSplineSolver.pair_order_ladder
    try:
        if q is not None:
            B.DEFAULT_N_QP_PAIR = q
            B.BSplineSolver.pair_order_ladder = property(lambda self: ())
        return feed(G.render(deck, "bs2"))
    finally:
        cp.ENABLED = True
        B.DEFAULT_N_QP_PAIR, B.BSplineSolver.pair_order_ladder = saved


for deck in [a for a in sys.argv[1:] if not a.startswith("--")]:
    print(deck, flush=True)
    print("  on  default", render(deck, True), flush=True)
    print("  off default", render(deck, False), flush=True)
    for q in (32, 64):
        print(f"  off q={q:3d}  ", render(deck, False, q), flush=True)
    if "--on64" in sys.argv:
        print("  on  q= 64  ", render(deck, True, 64), flush=True)
