"""momwire#2298 B1 default: one deck, one mode, full-precision Zin.

mode: off (B1 off: the pre-promotion default), on (B1 on), ref (B1 on,
_REMAINDER_GRADED_C x4), and with --force the B1 declines lifted
(_B1_MIN_ABOVE_SEGS = 0, the whole grid), for a reference on a deck that
declines. Prints one JSON line: deck, mode, Zin, the route counts."""

import json
import os
import sys
import time

import momwire.bspline as bs
from momwire import _below_interface as bi
from momwire.dropin.nec5 import _shell

path, mode = sys.argv[1], sys.argv[2]
force = "--force" in sys.argv
cscale = 4.0
for a in sys.argv:
    if a.startswith("--c="):
        cscale = float(a[4:])
dialect = "nec4" if "--nec4" in sys.argv else "nec5"
seen = {"b1": 0, "lazy": 0, "b1_grid_none": 0}
real_b1, real_lazy, real_grid = (
    bi._crossing_above_remainder,
    bi.lazy_above_grid,
    bi.crossing_above_grid,
)


def b1(*a, **k):
    seen["b1"] += 1
    return real_b1(*a, **k)


def lazy(*a, **k):
    seen["lazy"] += 1
    return real_lazy(*a, **k)


def grid(somm_grid_fn, eps_t, r1_max, *a, **k):
    if force:
        return somm_grid_fn(eps_t, r1_max)
    g = real_grid(somm_grid_fn, eps_t, r1_max, *a, **k)
    if g is None:
        seen["b1_grid_none"] += 1
    return g


bi._crossing_above_remainder, bi.lazy_above_grid, bi.crossing_above_grid = (
    b1,
    lazy,
    grid,
)
if force:
    bi._B1_MIN_ABOVE_SEGS = 0
if mode == "ref":
    bs._REMAINDER_GRADED_C = cscale * bs._REMAINDER_GRADED_C
zs = []
ys = []
real_ps = bs.BSplineSolver.compute_port_solution


def ps(self, *a, **k):
    out = real_ps(self, *a, **k)
    y = out.y
    ys.append([[v.real, v.imag] for v in y.ravel()])
    zs.append(complex(1.0 / y[0, 0]))
    return out


bs.BSplineSolver.compute_port_solution = ps
kw = {}
if mode == "off":
    kw = False
elif mode in ("on", "ref"):
    kw = True
else:
    kw = None  # the default

if kw is not None:
    os.environ["MOMWIRE_X_CROSSING_ABOVE_RULE"] = "1" if kw else "0"
t0 = time.perf_counter()
text = _shell.render.__wrapped__(open(path).read(), basis="bs2", dialect=dialect)
dt = time.perf_counter() - t0
print(
    json.dumps(
        {
            "deck": path.split("/")[-1],
            "mode": mode + ("+force" if force else ""),
            "z": [[z.real, z.imag] for z in zs],
            "routes": seen,
            "y": ys,
            "s": round(dt, 2),
            "line2": text.splitlines()[1] if len(text.splitlines()) > 1 else "",
        }
    )
)
