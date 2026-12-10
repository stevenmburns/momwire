"""momwire#2289 stage 1: the buried cross family's far-block ACA in C++.

`_crossing_fill._aca_far_cxx` hands a sandwich's far blocks to
`aca_far_designed`, which runs `_main_split`'s per-block ACA loop with each
sample's designed tables evaluated in C++ through the fill's own memo. A
designed value depends on which call first asks its triple and on the other
fresh rows of its rho in that call, so the C++ route must ask the same
samples in the same order as the Python loop and fill the memo the same way.

Held here on an invented buried deck (a mast over a radial field that
slopes from the hub to the surface and runs on buried, under a flat head):

* Z through the C++ route against Z through the Python loop
  (`_ACA_CXX = False`), bit for bit;
* the memo each route leaves behind, keys and values in insertion order,
  bit for bit -- the stronger statement, since a later call of the fill
  reads it;
* the C++ route ran: its own counters moved (blocks factored, samples,
  fresh rows), and they do not move with the switch off, so the comparison
  is between two routes and cannot pass with the C++ route disabled;
* a keyed fill (`pair_reuse`) declines it, as documented.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, _accel, _aca
from momwire import _crossing_fill as cf
from momwire import _near_interface as ni

acc = _accel.acc
pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "aca_far_designed"),
        reason="needs the extension's aca_far_designed",
    ),
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
]


# The C++ ACA's stopping test calls numpy's own BLAS (`_aca.numpy_blas`),
# found only where the wheel keeps it in `numpy.libs` (Linux, Windows). A
# macOS wheel keeps it in `.dylibs`, so there the route declines and the
# Python loop runs: these tests, whose premise is that the C++ route ran,
# skip, and `test_linux_finds_numpys_blas` holds the lookup on Linux.
_needs_blas = pytest.mark.skipif(
    acc is not None and _aca.numpy_blas() is None,
    reason="numpy's BLAS not found beside numpy (macOS wheels): the C++ ACA declines",
)


def test_linux_finds_numpys_blas():
    if not sys.platform.startswith("linux"):
        pytest.skip("the lookup is held on Linux")
    assert _aca.numpy_blas() is not None


_PREAMBLE = cf._block_preamble


def _ray(th, r, z):
    c, s = math.cos(th), math.sin(th)
    return (0.0 if abs(c) < 1e-15 else r * c, 0.0 if abs(s) < 1e-15 else r * s, z)


def _deck(n=6):
    """A mast on the z axis fed near its base over `n` radials, each sloping
    from the hub to the surface (its own wire, split at the interface) and
    running on 0.12 m down, under a zig-zag head in the x-z plane."""
    hub, mast = 0.4, 9.0
    wires = [np.array([(0.0, 0.0, hub), (0.0, 0.0, hub + mast)])]
    npe = [[12]]
    buried = []
    for i in range(n):
        th = 2 * math.pi * i / n
        wires.append(np.array([(0.0, 0.0, hub), _ray(th, 1.8, 0.0)]))
        npe.append([6])
        buried.append(
            np.array([_ray(th, 1.8, 0.0), _ray(th, 2.1, -0.12), _ray(th, 9.0, -0.12)])
        )
    for pts in buried:
        wires.append(pts)
        npe.append([2, 15])
    z = hub + mast
    right = np.array(
        [(0.0, 0.0, z), (2.8, 0.0, z + 0.9), (0.9, 0.0, z + 1.8), (2.8, 0.0, z + 2.7)]
    )
    left = right.copy()
    left[:, 0] = -left[:, 0]
    wires += [right, left, np.array([left[-1], right[-1]])]
    npe += [[8] * 3, [8] * 3, [15]]
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=[(0, 0.2, 1 + 0j)],
        wavelength=37.0,
        wire_radius=0.0016,
        degree=2,
        ground_z=0.0,
        ground_eps=(11.0, 0.004),
        ground_model="sommerfeld",
    )


def _fill(monkeypatch, cxx, **extra):
    """(Z, the crossing memos in creation order, route counts, C++ counts)."""
    monkeypatch.setattr(cf, "_ACA_CXX", cxx)
    memos = []

    def spy(ctx):
        out = _PREAMBLE(ctx)
        memos.append(out[-1])
        return out

    monkeypatch.setattr(cf, "_block_preamble", spy)
    r0 = dict(cf._ROUTES)
    acc.aca_far_designed_reset()
    s = BSplineSolver(**_deck(), **extra)
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    routes = {
        k: cf._ROUTES[k] - r0[k]
        for k in ("far_aca_cxx", "far_aca_py", "far_aca_blocks")
    }
    return Z, memos, routes, acc.aca_far_designed_counts()


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


@pytest.fixture(scope="module")
def _have_table():
    if not isinstance(ni.ProductMemo()._table, type(acc.TripleTable(6))):
        pytest.skip("the memo is not held in a TripleTable here")


@_needs_blas
def test_cxx_route_is_the_python_loop_bit_for_bit(monkeypatch, _have_table):
    Zc, mc, rc, cc = _fill(monkeypatch, True)
    Zp, mp, rp, cp = _fill(monkeypatch, False)

    # the deck reaches the ACA, and each fill took the route it was asked to
    assert rc["far_aca_blocks"] > 0, rc
    assert rc["far_aca_cxx"] >= 1 and rc["far_aca_py"] == 0, rc
    assert rp["far_aca_py"] == rc["far_aca_cxx"] and rp["far_aca_cxx"] == 0, rp
    # the C++ route's own counters: it factored every far block, asked samples
    # and evaluated fresh rows; with the switch off it did nothing
    assert cc["calls"] == rc["far_aca_cxx"], cc
    assert cc["blocks"] == rc["far_aca_blocks"], (cc, rc)
    assert cc["samples"] > 0 and cc["fresh"] > 0, cc
    assert cp["calls"] == cp["blocks"] == cp["samples"] == 0, cp

    assert np.array_equal(_bits(Zc), _bits(Zp))

    # the memos: the same rows in the same insertion order, the same values
    assert len(mc) == len(mp) and mc
    for a, b in zip(mc, mp, strict=True):
        assert len(a) == len(b)
        assert np.array_equal(_bits(a._table.keys()), _bits(b._table.keys()))
        assert np.array_equal(_bits(a._table.values()), _bits(b._table.values()))
        for k in ("lookups", "hits", "inserts"):
            assert a.stats[k] == b.stats[k], (k, a.stats, b.stats)


def test_a_keyed_fill_declines_the_cxx_route(monkeypatch, _have_table):
    _Z, _m, r, c = _fill(monkeypatch, True, pair_reuse=True)
    if r["far_aca_blocks"] == 0:
        pytest.skip("the keyed fill routed no far block through the ACA")
    assert r["far_aca_cxx"] == 0 and r["far_aca_py"] >= 1, r
    assert c["calls"] == 0, c


@_needs_blas
def test_a_cancel_inside_the_cxx_route_is_a_solve_aborted(monkeypatch, _have_table):
    """The route's samples run the column twin with the fill's cancel flag;
    a flag raised while it runs surfaces as `SolveAborted` (the kernel is in
    `_accel._CANCELLABLE_KERNELS`), not as the extension's own exception."""
    import ctypes

    from momwire import SolveAborted

    raised = ctypes.c_int32(1)
    real = cf._ACA_FAR_DESIGNED
    calls = []

    def flagged(*a):
        calls.append(1)
        a = list(a)
        a[3] = ctypes.addressof(raised)  # cancel_flag
        return real(*a)

    monkeypatch.setattr(cf, "_ACA_FAR_DESIGNED", flagged)
    with pytest.raises(SolveAborted):
        _fill(monkeypatch, True)
    assert calls, "the fill never reached the C++ route"


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
