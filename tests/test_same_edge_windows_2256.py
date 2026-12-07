"""The premise of running bs2's same-edge class values side by side
(momwire#2256): every apart class is written by exactly one same-edge
window, so the windows' writes are disjoint and the order they finish in
cannot reach a value.

`same_edge_class_values` (`_bspline_fill_core.cpp`) forms each edge's static
table and nodes, then runs the windows `same_edge_windows` lists in one
`schedule(dynamic, 1)` loop, each writing the values of the apart classes
at its positions `at`. That is byte-identical to the serial loop only while
the windows partition the plan's apart positions (each in one window, none
left out) and each window's representatives lie inside its own rows and
columns of its own edge. This pins that on the windows themselves, and
checks the routine's values are the same bytes at one thread and at several,
on invented decks: tapered elements (radius steps) in free space and over a
PEC plane.
"""

from __future__ import annotations

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from momwire import bspline as bs
from momwire.bspline import BSplineSolver

pytestmark = pytest.mark.skipif(
    bs._acc is None or not hasattr(bs._acc, "bspline_reuse_plan"),
    reason="bs2's pair-reuse census is not built",
)

LAM = 21.0
# Each element: three collinear wires, thin-thick-thin, one segment length
# throughout (so congruent pairs repeat), 0.2 lambda apart. The thick middle
# wire's 96 segments make more than one 64-row window on that edge.
SECTIONS = ((1.6, 24, 0.0060), (6.4, 96, 0.0090), (1.6, 24, 0.0060))


@pytest.fixture(autouse=True)
def _fresh_plans():
    bs._acc.bspline_reuse_cache_clear()
    yield
    bs._acc.bspline_reuse_cache_clear()


def tapered_row(n_el=3, height=None):
    wires, n_seg, radii = [], [], []
    z = 0.0 if height is None else height
    total = sum(L for L, _n, _a in SECTIONS)
    for i in range(n_el):
        x = 0.2 * LAM * i
        y = -total / 2
        for L, n, a in SECTIONS:
            wires.append(np.array([[x, y, z], [x, y + L, z]]))
            n_seg.append([n])
            radii.append(a)
            y += L
    kw = {} if height is None else {"ground_z": 0.0}
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=n_seg,
        feeds=[(1, None, 1.0 + 0j)],
        wavelength=LAM,
        wire_radius=radii,
        pair_reuse=True,
        **kw,
    )


def _plan(height):
    s = tapered_row(height=height)
    geom = s._build_geometry()
    plan = s._reuse_plan(geom)
    assert plan is not None, s.pair_reuse_declined
    return s, geom, plan


def _edge_args(s, geom):
    ing = s._edge_ingredients(geom)
    return (
        np.array([sl.start for _w, sl, _a, _r in ing], dtype=np.int64),
        np.array([sl.stop for _w, sl, _a, _r in ing], dtype=np.int64),
        [np.ascontiguousarray(arc, dtype=np.float64) for _w, _sl, arc, _r in ing],
        np.array([a_w for _w, _sl, _a, a_w in ing], dtype=np.float64),
    )


@pytest.mark.parametrize("height", [None, 6.0], ids=["free-space", "pec-image"])
def test_each_apart_class_is_written_by_one_same_edge_window(height):
    s, geom, plan = _plan(height)
    starts, stops, arcs, radii = _edge_args(s, geom)
    apart_cls, apart_rep = plan.apart()
    assert apart_cls.size > 0
    # the classes are distinct, so distinct positions are distinct writes
    assert np.unique(apart_cls).size == apart_cls.size
    windows = plan.same_edge_windows(starts, stops, arcs, radii)
    # more than one window, or the loop would not run side by side at all;
    # and more than one on some edge, so windows of one edge share its table
    assert len(windows) > 1
    per_edge = np.bincount([w[0] for w in windows])
    assert per_edge.max() > 1
    n = int(stops[-1])
    written = np.zeros(apart_cls.size, dtype=np.int64)
    for edge, lo, hi, c0, c1, at in windows:
        assert at.size > 0
        np.add.at(written, at, 1)
        # each representative is a pair of the window's own edge, inside
        # the window's rows and columns
        row, col = apart_rep[at] // n, apart_rep[at] % n
        assert np.all((row >= starts[edge]) & (row < stops[edge]))
        assert np.all((col >= starts[edge]) & (col < stops[edge]))
        i, j = row - starts[edge], col - starts[edge]
        assert np.all((i >= lo) & (i < hi) & (j >= c0) & (j < c1))
    assert np.all(written == 1), np.flatnonzero(written != 1)[:10]


def _openmp_controlled():
    return any(i["user_api"] == "openmp" for i in threadpool_info())


@pytest.mark.parametrize("height", [None, 6.0], ids=["free-space", "pec-image"])
def test_same_edge_values_are_the_same_bytes_at_any_team_size(height):
    if not _openmp_controlled():
        pytest.skip("no OpenMP runtime for threadpoolctl to limit")
    s, geom, plan = _plan(height)
    apart_cls, _rep = plan.apart()
    k = 2 * np.pi / LAM
    d1 = s.degree + 1
    out = {}
    for t in (1, 2, 4):
        values = np.full((plan.classes, d1, d1), np.nan + 1j * np.nan)
        with threadpool_limits(limits=t, user_api="openmp"):
            s._same_edge_class_values(plan, geom, k, values)
        written = ~np.isnan(values.real).all(axis=(1, 2))
        # exactly the apart classes, every one of their moments
        assert np.array_equal(np.flatnonzero(written), np.sort(apart_cls))
        assert not np.isnan(values[apart_cls]).any()
        out[t] = values.tobytes()
    assert out[2] == out[1]
    assert out[4] == out[1]
