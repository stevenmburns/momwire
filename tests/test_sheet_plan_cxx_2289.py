"""momwire#2289 stage 2: the cross family's sheet census in C++.

`_near_interface._sheet_plan_made` hands its census to `sheet_plan_designed`
(the bs2 executables' `ni_eval::sheet_plan`) when the extension has it. Held
here against the Python census (`_PLAN_CXX = False`), on the census inputs
three invented buried decks' fills ask for (a mast over a radial field that
slopes to the surface and runs on buried, under a zig-zag head, whose plan
takes planes; a horizontal wire over two buried rods, a height; a mast over
radials sloping down into the soil, a cone), with each lever the census
reads on and off:

* the plan bit for bit: planes, heights, depths, windows, cones, fold;
* `_SHEET_STATS`' planning counters moved by the same amounts;
* the C++ route ran (its counter moved), and not with the switch off;
* Z through the whole fill, C++ plan against Python plan, bit for bit;
* a moved census constant sends the plan back to Python.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, _accel
from momwire import _near_interface as ni

acc = _accel.acc
pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "sheet_plan_designed"),
        reason="needs the extension's sheet_plan_designed",
    ),
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
]

_SHEET_PLAN = ni.sheet_plan


def _ray(th, r, z):
    c, s = math.cos(th), math.sin(th)
    return (0.0 if abs(c) < 1e-15 else r * c, 0.0 if abs(s) < 1e-15 else r * s, z)


def _deck(n=6):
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


def _beverage():
    """A horizontal wire 1 m up between two vertical drops into buried rods:
    the plan's height sheet (one height over rods whose nodes are each their
    own depth)."""
    x1 = 40.0
    wires = [
        np.array([(0.0, 0.0, 1.0), (x1, 0.0, 1.0)]),
        np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 0.0)]),
        np.array([(0.0, 0.0, 0.0), (0.0, 0.0, -1.2)]),
        np.array([(x1, 0.0, 1.0), (x1, 0.0, 0.0)]),
        np.array([(x1, 0.0, 0.0), (x1, 0.0, -1.2)]),
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[60], [4], [6], [4], [6]],
        feeds=[(1, 0.5, 1 + 0j)],
        wavelength=160.0,
        wire_radius=0.001,
        degree=2,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )


def _sloped(n=6):
    """A mast over `n` radials sloping down from its base into the soil: the
    plan's cone sheet (sloped below wires seen from the axis)."""
    wires = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 8.0)])]
    npe = [[16]]
    for i in range(n):
        th = 2 * math.pi * i / n
        wires.append(
            np.array([(0.0, 0.0, 0.0), (6.0 * math.cos(th), 6.0 * math.sin(th), -0.5)])
        )
        npe.append([20])
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=[(0, 0.1, 1 + 0j)],
        wavelength=40.0,
        wire_radius=0.001,
        degree=2,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )


DECKS = {"radials": _deck, "beverage": _beverage, "sloped": _sloped}


def _z(monkeypatch, cxx, deck="radials"):
    """Z of the deck's fill, and the census inputs it asked."""
    monkeypatch.setattr(ni, "_PLAN_CXX", cxx)
    asked = []

    def spy(eps_t, k2, specs, wire_radius):
        specs = [(np.array(a), np.array(b)) for a, b in specs]
        asked.append((eps_t, k2, specs, wire_radius))
        return _SHEET_PLAN(eps_t, k2, specs, wire_radius)

    monkeypatch.setattr(ni, "sheet_plan", spy)
    s = BSplineSolver(**DECKS[deck]())
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    return Z, asked


@pytest.fixture(scope="module")
def census_inputs():
    asked = []
    for deck in DECKS:
        mp = pytest.MonkeyPatch()
        try:
            _Z, got = _z(mp, True, deck)
        finally:
            mp.undo()
        assert got, f"the {deck} deck's fill planned no sheets"
        asked += got
    return asked


def _plan(monkeypatch, cxx, inp):
    monkeypatch.setattr(ni, "_PLAN_CXX", cxx)
    before = dict(ni._SHEET_STATS)
    n0 = acc.sheet_plan_designed_counts()
    eps_t, k2, specs, a = inp
    plan = ni._sheet_plan_made(eps_t, k2, specs, a)
    moved = {k: v - before[k] for k, v in ni._SHEET_STATS.items() if v != before[k]}
    return plan, moved, acc.sheet_plan_designed_counts() - n0


def _bits(x):
    return np.ascontiguousarray(np.asarray(x, dtype=float)).view(np.uint64)


def _same_plan(p, q):
    for f in ("planes", "heights", "depths"):
        assert np.array_equal(_bits(getattr(p, f)), _bits(getattr(q, f))), f
    for f in ("lo", "hi"):
        a, b = getattr(p, f), getattr(q, f)
        assert (a is None) == (b is None), f
        if a is not None:
            assert np.array_equal(_bits(a), _bits(b)), f
    assert np.array_equal(_bits([p.fold]), _bits([q.fold]))
    assert len(p.cones) == len(q.cones)
    for c, d in zip(p.cones, q.cones, strict=True):
        assert np.array_equal(_bits(c[:4]), _bits(d[:4]))
        assert np.array_equal(_bits(c[4]), _bits(d[4]))
        assert c[5] == d[5]


@pytest.mark.parametrize(
    "levers",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["levers_off", "height_sheet_recal", "crossing_sheet_retune", "both"],
)
def test_the_cxx_census_is_the_python_census(monkeypatch, census_inputs, levers):
    recal, retune = levers
    with ni.height_sheet_recal_scope(recal), ni.crossing_sheet_retune_scope(retune):
        took = {"planes": 0, "heights": 0, "cones": 0}
        for inp in census_inputs:
            pc, mc, nc = _plan(monkeypatch, True, inp)
            pp, mpy, npy = _plan(monkeypatch, False, inp)
            assert nc == 1 and npy == 0, (nc, npy)
            _same_plan(pc, pp)
            assert mc == mpy, (mc, mpy)
            took["planes"] += pc.planes.size
            took["heights"] += pc.heights.size
            took["cones"] += len(pc.cones)
    # not vacuous: under bs2's default levers (height_sheet_recal on) the
    # three decks' plans take every kind of sheet
    if levers == (True, False):
        assert all(took.values()), took


@pytest.mark.parametrize(
    "deck",
    # radials: median 6.5 s on the PR lane at 0.111.0
    [pytest.param(d, marks=pytest.mark.slow) if d == "radials" else d for d in DECKS],
)
def test_the_fill_through_the_cxx_plan_is_the_python_fill(monkeypatch, deck):
    Zc, _ = _z(monkeypatch, True, deck)
    Zp, _ = _z(monkeypatch, False, deck)
    assert np.array_equal(Zc.view(np.uint64), Zp.view(np.uint64))


def test_a_moved_census_constant_takes_the_python_census(monkeypatch, census_inputs):
    monkeypatch.setattr(ni, "_SHEET_MIN_ROWS", ni._SHEET_MIN_ROWS * 2)
    _p, _m, n = _plan(monkeypatch, True, census_inputs[0])
    assert n == 0


def test_a_cancel_inside_the_cxx_census_is_a_solve_aborted(monkeypatch, census_inputs):
    """The C++ census polls the fill's cancel flag where the Python census
    polls `_cancel`; a raised flag surfaces as `SolveAborted`."""
    import ctypes

    from momwire import SolveAborted

    raised = ctypes.c_int32(1)
    real = ni._SHEET_PLAN_DESIGNED

    def flagged(*a):
        a = list(a)
        a[5] = ctypes.addressof(raised)  # cancel_flag
        return real(*a)

    monkeypatch.setattr(ni, "_SHEET_PLAN_DESIGNED", flagged)
    eps_t, k2, specs, a = census_inputs[0]
    with pytest.raises(SolveAborted):
        ni._sheet_plan_made(eps_t, k2, specs, a)


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
