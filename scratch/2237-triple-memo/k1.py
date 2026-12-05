"""Target 2: wall of the keyed classification (`_TripleKeys.classify`) and
its neighbours in the switched-on fill. usage: k1.py N  (env S6_KNOBS as run.py)"""

import os
import sys
import time
import warnings

sys.path.insert(0, "scratch/2237-triple-memo")
import run as R  # noqa: E402

from momwire import _below_interface as bi  # noqa: E402
from momwire import _crossing_fill as cf  # noqa: E402
from momwire import _near_interface as ni  # noqa: E402
from momwire.deck._nec5 import parse_nec5  # noqa: E402
from momwire.dropin.nec5._serve import serve  # noqa: E402

warnings.simplefilter("ignore")
for kv in filter(None, os.environ.get("S6_KNOBS", "").split(",")):
    name, val = kv.split("=")
    setattr(cf, name, val == "1")
T = {}


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t

    return w


cf._TripleKeys.classify = timed("classify", cf._TripleKeys.classify)
cf._TripleKeys.classify_asked = timed("classify_asked", cf._TripleKeys.classify_asked)
ni.radius_fold = timed("radius_fold", ni.radius_fold)
cf._tables_keyed = timed("tables_keyed", cf._tables_keyed)
ni._unique_rows = timed("_unique_rows", ni._unique_rows)
ni.designed_rows = timed("designed_rows", ni.designed_rows)
bi.compute_Z_operator_buried = timed("FILL", bi.compute_Z_operator_buried)
serve(parse_nec5(R.make("radial", int(sys.argv[1]), 0.001)), basis="bspline")
print(" ".join(f"{k}={v:.3f}" for k, v in sorted(T.items())))
