"""momwire#2237 step 1b: the C++ crossing serve (the bs2 executable's route)
evaluates the two-radius pair's main sandwich once at one radius.

The twin of `tests/test_two_radius_shared_main_2237.py`. At `a_above ==
a_below`, with every below wire at that radius, the below block's
`main_split` and the above block's were the same call; the above block now
takes the below block's main, and its source ends the below memo as the main
left it, restricted to the points those ends ask (`memo_restricted`).

Pinned here, through the extension's buried stages hook: the route counters
say which branch ran (shared on the one-radius deck, never on the two-radius
one), and the whole buried Z is the two evaluations' to the bit and Python's
`compute_Z_operator_buried`'s to the bit. Every check is against the same
build with the sharing switched off (`bspline_share_two_radius_main`), so
turning the sharing off fails the counter checks.
"""

from __future__ import annotations

import ctypes
import glob
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel
from momwire.bspline import BSplineSolver

from test_two_radius_shared_main_2237 import _deck

acc = _accel.acc
pytestmark = pytest.mark.skipif(
    acc is None or not hasattr(acc, "bspline_two_radius_routes"),
    reason="needs the extension's two-radius routes hook",
)


def _blas():
    import numpy

    found = sorted(
        glob.glob(
            str(Path(numpy.__file__).parent.parent / "numpy.libs" / "*openblas64*")
        )
    )
    if not found:
        pytest.skip("no bundled OpenBLAS beside numpy (not a wheel install)")
    lib = ctypes.CDLL(found[0])

    def sym(name):
        for n in (f"scipy_cblas_{name}64_", f"cblas_{name}64_"):
            if hasattr(lib, n):
                return ctypes.cast(getattr(lib, n), ctypes.c_void_p).value
        pytest.skip(f"no {name} in numpy's OpenBLAS")

    return [
        sym(n)
        for n in ("dgemm", "dgemv", "ddot", "zgemm", "zgemv", "zdotu_sub", "zdotc_sub")
    ]


def _cxx(raw, share):
    """The C++ buried Z (the crossing serve included) with the sharing on or
    off, and the routes it took: (entry, Z bytes, routes)."""
    prev = acc.bspline_share_two_radius_main(share)
    try:
        acc.bspline_two_radius_routes(reset=True)
        stages = acc.bspline_buried_stages(raw, _blas(), True)
        routes = acc.bspline_two_radius_routes(reset=True)
    finally:
        acc.bspline_share_two_radius_main(prev)
    entries = acc.bspline_front_geometry(raw)
    got = [(e, st) for e, st in zip(entries, stages, strict=False) if st]
    assert len(got) == 1, len(got)
    entry, st = got[0]
    assert "stopped" not in st, st.get("stopped")
    Z = np.ascontiguousarray(np.asarray(st["Z"], dtype=np.complex128))
    return entry, Z, routes


def _python(entry, n):
    """`compute_Z_operator_buried` with the loading off, as the stages hook
    answers."""
    with warnings.catch_warnings():
        # The deck's advisories (near-surface wire, coarse crossing node) are
        # not this test's subject.
        warnings.simplefilter("ignore")
        s = BSplineSolver(**entry["kwargs"])
        s._apply_loading = lambda Z, **_k: Z
        g = s._build_geometry()
        supp, polys, *_ = s._build_basis_polynomials(g)
        Zp = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    assert Zp.shape == (n, n)
    return Zp.reshape(-1)


def _routes(r):
    return r["two_radius_main_shared"], r["two_radius_main_twice"]


def test_one_radius_evaluates_the_main_once_to_the_bit():
    raw = _deck().encode("latin-1")
    entry, z_on, r_on = _cxx(raw, True)
    _entry, z_off, r_off = _cxx(raw, False)
    assert _routes(r_on) == (1, 0)
    assert _routes(r_off) == (0, 1)
    assert r_off["rows_held"] == 0
    assert np.array_equal(z_on.view(np.uint64), z_off.view(np.uint64))
    n = int(round(np.sqrt(z_on.size)))
    zp = _python(entry, n)
    assert np.array_equal(z_on.view(np.uint64), zp.view(np.uint64))


def test_two_radii_evaluate_twice_as_before():
    raw = _deck(r_soil=0.002).encode("latin-1")
    entry, z_on, r_on = _cxx(raw, True)
    _entry, z_off, r_off = _cxx(raw, False)
    assert _routes(r_on) == _routes(r_off) == (0, 1)
    assert np.array_equal(z_on.view(np.uint64), z_off.view(np.uint64))
    n = int(round(np.sqrt(z_on.size)))
    zp = _python(entry, n)
    assert np.array_equal(z_on.view(np.uint64), zp.view(np.uint64))
