"""momwire#2407: candidate rules for which point ports `feed_break` breaks.

`solve(rule, ...)` solves with a BSplineSolver whose `_feed_spread_loads`, the
one place a port is left smooth, is the candidate's:

  off      feed_break off
  shipped  a port within one segment of another on its wire is not broken
           (main at a24db1b2)
  chain3   ports are chained while within one segment of the next; a chain of
           three or more is not broken, a pair is
  all      every port is broken
  tagged   the rule taken: every port is broken but one that is only a load
           and has an equal load within one segment
  driven   a port is broken where its voltage is not zero
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from momwire import bspline  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402

warnings.simplefilter("ignore")
C0 = 299792458.0
RULES = ("off", "shipped", "all", "chain3", "tagged", "driven")


def _near(p, q):
    return q is not None and q[0] == p[0] and abs(q[1] - p[1]) <= 2


def unbroken(self, i, placed):
    """Whether port i is left smooth under `self.rule`."""
    p = placed[i]
    nb = [j for j, q in enumerate(placed) if j != i and _near(p, q)]
    if self.rule == "shipped":
        return bool(nb)
    if self.rule == "all":
        return False
    if self.rule == "driven":
        return self.feeds[i][2] == 0
    if self.rule == "chain3":
        seen, todo = {i}, [i]
        while todo:
            k = todo.pop()
            for j, q in enumerate(placed):
                if j not in seen and _near(placed[k], q):
                    seen.add(j)
                    todo.append(j)
        return len(seen) >= 3
    raise ValueError(self.rule)


class Ruled(BSplineSolver):
    def _feed_spread_loads(self, placed):
        if self.rule == "tagged":
            return super()._feed_spread_loads(placed)
        return frozenset(
            i
            for i, p in enumerate(placed)
            if p is not None and unbroken(self, i, placed)
        )


_conds = []
_real = bspline._lapack.factor_and_solve


def _spy(Z, rhs, **kw):
    if _spy.on:
        _conds.append(float(np.linalg.cond(np.asarray(Z))))
    return _real(Z, rhs, **kw)


_spy.on = False
bspline._lapack.factor_and_solve = _spy


def solve(rule, wires, npe, feeds, f, a, loads=(), sources=(0,), cond=False, **kw):
    """`loads` is {port: its impedance}, `sources` the ports driven as well.
    (Y, breaks, unknowns, condition number or nan)."""
    s = Ruled.__new__(Ruled)
    s.rule = rule
    loads = dict(loads)
    tags = [(loads[i], i not in sources) if i in loads else None for i in range(len(feeds))]  # fmt: skip
    s.__init__(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=C0 / f,
        wire_radius=a,
        feed_break=rule != "off",
        feed_loads=tags,
        **{"exact_kernel": "auto", **kw},
    )
    _conds.clear()
    _spy.on = cond
    sol = s.compute_port_solution()
    _spy.on = False
    g = s._build_geometry()
    nb = sum(len(v) for v in s._feed_break_sites(g).values())
    nu = int(np.asarray(sol.coeffs).shape[0]) if hasattr(sol, "coeffs") else -1
    return np.asarray(sol.y, complex), nb, nu, max(_conds, default=float("nan"))


def zin(Y, zl, drive=(0,)):
    """Impedance at port 0: port k loaded by zl[k] (0: a 0 V source / short),
    the driven set at 1 V each."""
    n = Y.shape[0]
    zl = np.asarray(zl, complex)
    e = np.zeros(n, complex)
    e[list(drive)] = 1.0
    i = np.linalg.solve(np.eye(n) + Y @ np.diag(zl), Y @ e)
    return 1.0 / i[0]
