"""momwire#2289: a fixture deck whose bs2 fill really factors far blocks by
ACA, so the route is held on a deck read the way users' decks are, not only
on the unit tests' Python-built decks.

Since #1595's cost rule no other fixture deck routes a far block through the
ACA (`aca_vertical_screen`'s go dense), which left both the Python fill's
C++ ACA route and the executables' own `aca_factors` without a deck.
`aca_far_2289/radial_field_n8.nec` is an invented radial field (the 2238
measuring deck at N = 8): a mast over 8 radials that slope from the hub to
the surface and run on buried, under a zig-zag head.

* its fill factors far blocks by ACA, through the C++ route;
* Z with every C++ route (ACA, census, direct tables) is Z with none, bit
  for bit;
* the bs2 executables' C++ crossing serve (the stages hook) folds the same
  buried Z, bit for bit.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from test_crossing_live_support_cxx_1941 import _blas

from momwire import BSplineSolver, _accel, _aca
from momwire import _crossing_fill as cf
from momwire import _near_interface as ni

acc = _accel.acc
DECK = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "aca_far_2289"
    / "radial_field_n8.nec"
)
pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "aca_far_designed"),
        reason="needs the extension's C++ crossing routes",
    ),
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
]


def _kwargs():
    entries = acc.bspline_front_geometry(DECK.read_bytes())
    assert len(entries) == 1
    return entries[0]["kwargs"]


def _z(monkeypatch, cxx, loading=True):
    for mod, name in ((cf, "_ACA_CXX"), (cf, "_DIRECT_CXX"), (ni, "_PLAN_CXX")):
        monkeypatch.setattr(mod, name, cxx)
    r0 = dict(cf._ROUTES)
    s = BSplineSolver(**_kwargs())
    if not loading:
        s._apply_loading = lambda Z, **_k: Z
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    return Z, {
        k: cf._ROUTES[k] - r0[k]
        for k in ("far_aca_blocks", "far_aca_cxx", "far_aca_py")
    }


def _same(a, b):
    return np.array_equal(
        np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64)
    )


@pytest.mark.slow  # median 11.3 s on the PR lane at 0.111.0
@pytest.mark.skipif(
    acc is not None and _aca.numpy_blas() is None,
    reason="numpy's BLAS not found beside numpy (macOS wheels): the C++ ACA declines",
)
def test_the_deck_takes_the_cxx_aca_and_its_z_is_the_python_fills(monkeypatch):
    acc.aca_far_designed_reset()
    Zc, rc = _z(monkeypatch, True)
    assert (
        rc["far_aca_blocks"] > 0 and rc["far_aca_cxx"] >= 1 and rc["far_aca_py"] == 0
    ), rc
    assert acc.aca_far_designed_counts()["blocks"] == rc["far_aca_blocks"]
    Zp, rp = _z(monkeypatch, False)
    assert rp["far_aca_py"] == rc["far_aca_cxx"] and rp["far_aca_cxx"] == 0, rp
    assert _same(Zc, Zp)


def test_the_executables_crossing_serve_folds_the_same_z(monkeypatch):
    if not hasattr(acc, "bspline_buried_stages"):
        pytest.skip("needs the extension's buried stages hook")
    # the shipped crossing serve: crossing_cheb, on by default, withdrawn
    # for the hook's call as `_shipped_crossing_route` holds it off in Python
    stages = [
        st
        for st in acc.bspline_buried_stages(
            DECK.read_bytes(), _blas(), True, ["-crossing_cheb"]
        )
        if st
    ]
    assert len(stages) == 1 and "stopped" not in stages[0], stages
    Zp, rp = _z(monkeypatch, False, loading=False)
    assert rp["far_aca_blocks"] > 0, rp
    n = Zp.shape[0]
    Zx = np.asarray(stages[0]["Z"], dtype=np.complex128).reshape(n, n)
    assert _same(Zx, Zp)


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
