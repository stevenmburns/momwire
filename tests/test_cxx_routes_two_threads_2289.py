"""momwire#2289: the C++ routes a Python fill calls leave the process-wide
feature sets alone, beside a C++ fill on another thread.

The crossing fill's C++ routes (`aca_far_designed`, `designed_tables_on_memo`,
`sheet_plan_designed`) evaluate under the Python fill's own levers. Had they
written those into the process-wide active set, a C++ fill on another thread
(`ni_eval::FeatureFill`, the bs2 buried fill behind the stages hook) would
read them while the route ran, and the two save / restore pairs need not
nest: the route saves S, the fill saves the route's set, the route restores
S under the fill, the fill restores the route's set, and that set stays on
for the rest of the process. The route's levers are its thread's alone
(`ni_eval::ActiveFeatures`).

One thread fills an invented buried deck in Python with `factored_columns`
OFF (so its far-block ACA and direct groups run the C++ routes with a lever
the C++ fill has on), the other runs the C++ bs2 buried fill of a fixture
deck with the requested defaults, at once, round after round. Every Z is its
own serial run's to the bit, and afterwards both feature sets are what they
were before.
"""

from __future__ import annotations

import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from test_crossing_live_support_cxx_1941 import _blas
from test_sheet_plan_cxx_2289 import DECKS

from momwire import BSplineSolver, _accel
from momwire import _crossing_fill as cf

acc = _accel.acc
ROOT = Path(__file__).resolve().parents[1]
CXX_DECK = ROOT / "tests" / "fixtures" / "eznec_split_1281" / "thr_n21.nec"

pytestmark = [
    pytest.mark.skipif(
        acc is None
        or not hasattr(acc, "aca_far_designed")
        or not hasattr(acc, "bspline_buried_stages"),
        reason="needs the extension's C++ crossing routes and the stages hook",
    ),
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
]


def _python_z():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(**DECKS["radials"](), factored_columns=False)
        g = s._build_geometry()
        supp, polys, *_ = s._build_basis_polynomials(g)
        return np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))


def _cxx_z(raw, blas):
    stages = acc.bspline_buried_stages(raw, blas, True)
    got = [st for st in stages if st]
    assert len(got) == 1
    return np.asarray(got[0]["Z"], dtype=np.complex128)


def _same(a, b):
    return np.array_equal(
        np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64)
    )


def test_a_python_fill_and_a_cxx_fill_at_once_neither_leak_nor_cross():
    blas = _blas()
    raw = CXX_DECK.read_bytes()
    before = acc.near_interface_feature_sets()
    acc.aca_far_designed_reset()
    want_py = _python_z()
    assert acc.aca_far_designed_counts()["calls"] > 0, (
        "the deck reached no C++ ACA route"
    )
    want_cxx = _cxx_z(raw, blas)
    assert acc.near_interface_feature_sets() == before

    # The Python thread runs at least `seconds` and at least `runs` fills (a
    # slow runner finished only two Python fills in a fixed 8 s); the C++
    # thread runs until the Python thread is done, so the two always overlap.
    seconds, runs = 8.0, 3
    start = threading.Barrier(2)
    py_done = threading.Event()
    got = {"py": [], "cxx": []}
    errors = []

    def run(key):
        try:
            start.wait()
            if key == "py":
                t_end = time.monotonic() + seconds
                while time.monotonic() < t_end or len(got["py"]) < runs:
                    got["py"].append(_python_z())
            else:
                while not py_done.is_set() or len(got["cxx"]) < runs:
                    got["cxx"].append(_cxx_z(raw, blas))
        except BaseException as exc:  # noqa: BLE001 — re-raised on the main thread below
            errors.append(exc)
        finally:
            if key == "py":
                py_done.set()

    threads = [threading.Thread(target=run, args=(k,)) for k in ("py", "cxx")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    assert len(got["py"]) >= runs and len(got["cxx"]) >= runs, {
        k: len(v) for k, v in got.items()
    }
    for i, z in enumerate(got["py"]):
        assert _same(z, want_py), ("python fill", i)
    for i, z in enumerate(got["cxx"]):
        assert _same(z, want_cxx), ("C++ fill", i)
    assert acc.near_interface_feature_sets() == before
    assert cf._ACA_CXX and cf._DIRECT_CXX


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
