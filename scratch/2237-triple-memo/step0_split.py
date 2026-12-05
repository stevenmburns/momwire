"""Unprofiled split of the switched-on buried fill: wall per stage."""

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
T = {}


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t

    return w


cf._TripleKeys.representatives = timed(
    "representatives", cf._TripleKeys.representatives
)
cf._tables_keyed = timed("tables_keyed(all main)", cf._tables_keyed)
ni.designed_rows = timed("designed_rows", ni.designed_rows)
ni._evaluate_fresh = timed("evaluate_fresh", ni._evaluate_fresh)
ni._unique_rows = timed("_unique_rows", ni._unique_rows)
ni._unique_tri = timed("_unique_tri", ni._unique_tri)
cf._sandwich_dense = timed("sandwich_dense", cf._sandwich_dense)
cf._row_weights = timed("row_weights", cf._row_weights)
cf._direct_group = timed("direct_group", cf._direct_group)
cf._main_split = timed("main_split", cf._main_split)
cf._ends_and_corner_rc = timed("ends+corner", cf._ends_and_corner_rc)
cf._keyed_pays = timed("keyed_pays", cf._keyed_pays)
cf._dense_beats_aca = timed("dense_beats_aca", cf._dense_beats_aca)
ni.radius_tables = timed("radius_tables(exact: ends)", ni.radius_tables)
bi.compute_Z_operator_buried = timed("FILL", bi.compute_Z_operator_buried)
serve(parse_nec5(R.make("radial", int(sys.argv[1]), 0.001)), basis="bspline")
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print(f"{k:32s} {v:7.3f}")
