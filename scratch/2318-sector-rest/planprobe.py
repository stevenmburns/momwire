"""plan_buried's serve_plan calls, each split (momwire#2318). Usage: planprobe.py DECK"""

import sys
import time
import warnings

from momwire import _below_interface as bi
from momwire import bspline
from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
log = []
for name in ("_pair_extents_below_all", "_pair_extents_below_numpy"):
    f = getattr(bspline, name)

    def w(*a, _f=f, _n=name, **k):
        t = time.perf_counter()
        r = _f(*a, **k)
        log.append((_n, len(a[0]), time.perf_counter() - t, r))
        return r

    setattr(bspline, name, w)
osp = bi.serve_plan


def sp(*a, **k):
    t = time.perf_counter()
    try:
        r = osp(*a, **k)
        log.append(
            (
                "serve_plan ok",
                len(a[5]),
                time.perf_counter() - t,
                k.get("clamp_grazing"),
            )
        )
        return r
    except ValueError as e:
        log.append(
            ("serve_plan refused", len(a[5]), time.perf_counter() - t, str(e)[:60])
        )
        raise


bi.serve_plan = sp
render(open(sys.argv[1]).read(), basis="bs2")
log.clear()
render(open(sys.argv[1]).read(), basis="bs2")
for entry in log:
    print(entry)
