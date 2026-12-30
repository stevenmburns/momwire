"""momwire#2289 stage 3: a direct group's designed tables in C++.

`_crossing_fill._direct_group` asks one `_tables` call over a group of
direct blocks; `_direct_tables_cxx` hands it to `designed_tables_on_memo`,
the same dedup, memo lookup, fresh evaluation (the executables'
`_evaluate_fresh`) and keep-filtered insert with no Python in them. Held
against `_tables` (`_DIRECT_CXX = False`) on invented buried decks whose
plans take planes (a radial field under a head, which also reaches the
far-block ACA), a height (a horizontal wire over two buried rods) and a cone
(radials sloping down into the soil):

* Z bit for bit;
* each crossing memo's keys, values (insertion order) and stats bit for bit,
  so the last group's `keep` retained the same rows;
* `_SHEET_STATS`' serve counters moved by the same amounts;
* the C++ route ran (its counter moved), and not with the switch off; and
  the decks reach it with a `keep` and without one;
* a raised cancel flag inside it surfaces as SolveAborted.
"""

from __future__ import annotations

import ctypes
import warnings

import numpy as np
import pytest
from test_sheet_plan_cxx_2289 import DECKS

from momwire import BSplineSolver, SolveAborted, _accel
from momwire import _crossing_fill as cf
from momwire import _near_interface as ni

acc = _accel.acc
pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "designed_tables_on_memo"),
        reason="needs the extension's designed_tables_on_memo",
    ),
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
]

_PREAMBLE = cf._block_preamble
_DIRECT = cf._direct_tables_cxx
_SERVE = ("exact_rows", "sheet_rows", "height_rows", "sheet_planes", "cone_rows")


def _fill(monkeypatch, cxx, deck):
    monkeypatch.setattr(cf, "_DIRECT_CXX", cxx)
    memos, keeps = [], []

    def spy(ctx):
        out = _PREAMBLE(ctx)
        memos.append(out[-1])
        return out

    def seen(ctx, eps_t, k_p, memo, keep, keys, rho, z, zp):
        keeps.append(keep is not None)
        return _DIRECT(ctx, eps_t, k_p, memo, keep, keys, rho, z, zp)

    monkeypatch.setattr(cf, "_block_preamble", spy)
    monkeypatch.setattr(cf, "_direct_tables_cxx", seen)
    r0 = dict(cf._ROUTES)
    s0 = dict(ni._SHEET_STATS)
    acc.aca_far_designed_reset()
    s = BSplineSolver(**DECKS[deck]())
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    routes = {k: cf._ROUTES[k] - r0[k] for k in ("direct_cxx", "direct_py")}
    served = {k: ni._SHEET_STATS[k] - s0[k] for k in _SERVE}
    return Z, memos, routes, served, acc.aca_far_designed_counts(), keeps


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


@pytest.mark.parametrize(
    "deck",
    # radials: median 8.6 s on the PR lane at 0.111.0
    [pytest.param(d, marks=pytest.mark.slow) if d == "radials" else d for d in DECKS],
)
def test_the_cxx_direct_tables_are_the_python_ones(monkeypatch, deck):
    Zc, mc, rc, sc, cc, kc = _fill(monkeypatch, True, deck)
    Zp, mp, rp, sp, cp, kp = _fill(monkeypatch, False, deck)

    assert rc["direct_cxx"] > 0 and rc["direct_py"] == 0, rc
    assert rp["direct_py"] == rc["direct_cxx"] and rp["direct_cxx"] == 0, rp
    assert cc["direct_calls"] == rc["direct_cxx"], cc
    assert cp["direct_calls"] == 0, cp
    assert kc == kp

    assert np.array_equal(_bits(Zc), _bits(Zp))
    assert len(mc) == len(mp) and mc
    for a, b in zip(mc, mp, strict=True):
        assert np.array_equal(_bits(a._table.keys()), _bits(b._table.keys()))
        assert np.array_equal(_bits(a._table.values()), _bits(b._table.values()))
        for k in ("lookups", "hits", "inserts"):
            assert a.stats[k] == b.stats[k], (k, a.stats, b.stats)
    assert sc == sp, (sc, sp)


def test_the_decks_reach_both_keep_shapes(monkeypatch):
    """Not vacuous: the last direct group of a fill with no far ACA block
    retains only the rows its ends ask (`keep`), the others everything."""
    shapes = set()
    for deck in DECKS:
        *_, keeps = _fill(monkeypatch, True, deck)
        shapes.update(keeps)
    assert shapes == {True, False}, shapes


def test_a_cancel_inside_the_cxx_direct_tables_is_a_solve_aborted(monkeypatch):
    raised = ctypes.c_int32(1)
    real = cf._DESIGNED_ON_MEMO
    calls = []

    def flagged(*a):
        calls.append(1)
        a = list(a)
        a[4] = ctypes.addressof(raised)  # cancel_flag
        return real(*a)

    monkeypatch.setattr(cf, "_DESIGNED_ON_MEMO", flagged)
    with pytest.raises(SolveAborted):
        _fill(monkeypatch, True, "radials")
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
