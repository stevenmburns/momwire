"""The cross-block node pairs a route's rows need, against the square's (momwire#2318 Part 3).

Usage: python pairfrac.py DECK rotational_symmetry|partial_rotational_symmetry
A cross block is above x below; the route reads t[R, :] and t[:, R], i.e. every
(above, below) segment pair with the above segment in R or the below segment in
R. Counted in segment pairs (each segment carries the same quadrature nodes on
one axis, so node pairs scale the same way)."""

import os
import sys
import warnings

import numpy as np

os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
os.environ["MOMWIRE_X_" + sys.argv[2].upper()] = "1"
from momwire import _below_interface, bspline  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
got = {}
pb = _below_interface.plan_buried


def w(*a, **k):
    out = pb(*a, **k)
    got["a"], got["b"] = np.asarray(out[1]), np.asarray(out[2])
    return out


_below_interface.plan_buried = w
cz = bspline.BSplineSolver._compute_Z_operator_buried


def w2(self, geom, supp_seg, polys, rows=None, compact=False):
    got["rows"] = None if rows is None else np.asarray(rows)
    return cz(self, geom, supp_seg, polys, rows=rows, compact=compact)


bspline.BSplineSolver._compute_Z_operator_buried = w2
build_solver(
    parse(open(sys.argv[1]).read()), basis="bs2"
).solver.compute_port_solution()
a, b, r = got["a"], got["b"], got["rows"]
aR, bR = np.intersect1d(a, r).size, np.intersect1d(b, r).size
need = aR * b.size + a.size * bR - aR * bR
print(
    f"{os.path.basename(sys.argv[1])} {sys.argv[2]}: above {a.size} below {b.size} "
    f"rows {r.size} (above {aR}, below {bR}); pairs {need}/{a.size * b.size} "
    f"= {need / (a.size * b.size):.3f}"
)
