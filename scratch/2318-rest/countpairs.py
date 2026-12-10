"""Count the B1 raised pairs a route lists and evaluates (momwire#2318).

Usage: python countpairs.py DECK rotational_symmetry|partial_rotational_symmetry
"""

import os
import sys
import warnings

os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
os.environ["MOMWIRE_X_" + sys.argv[2].upper()] = "1"

from momwire import bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
seen, listed = [], []
B = bspline.BSplineSolver
correction, rule = B._remainder_pair_correction, B._crossing_above_remainder_rule


def counted_correction(self, Q, geom, supp_seg, polys, grid, pairs, *a, **k):
    seen.append(int(pairs[0].size))
    return correction(self, Q, geom, supp_seg, polys, grid, pairs, *a, **k)


def counted_rule(self, geom, a_idx):
    out = rule(self, geom, a_idx)
    listed.append(None if out[3] is None else int(out[3][0].size))
    return out


B._remainder_pair_correction = counted_correction
B._crossing_above_remainder_rule = counted_rule
build_solver(
    parse(open(sys.argv[1]).read()), basis="bs2"
).solver.compute_port_solution()
print(sys.argv[1], sys.argv[2], "listed", listed, "evaluated", seen)
