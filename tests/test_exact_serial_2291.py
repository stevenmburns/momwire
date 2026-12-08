"""The bs2 exact-kernel correction's two serial stretches (momwire#2291).

1. The coaxial cross rows' key plan: which key each cross pair carries, the
   order keys are first met in and each key's representative pair depend on
   the line's geometry alone, so `CrossPlan` (`_exact_kernel_coaxial_cross_
   inline.h`) holds them once per line and the frequencies read them on every
   thread. The plan route must give the per-window route's bits, window for
   window, whatever the windows, the cap or the thread count, and fall back to
   the per-window route where its conditions fail.
2. `BaseRows::subtract_from` in the C++ fill (`_bspline_fill_core.cpp`) on
   every thread: the off-edge runs' Toeplitz blocks as tasks, each run's rows
   its own, and every `out -= block` split by rows, each entry one writer's
   in the serial order.

Both are held to the bits of the serial routes kept behind TEST HOOKS, and
each test counts which route ran: a hook that stopped reaching the code would
otherwise compare the serial route with itself.

The decks are invented (`fixtures/exact_serial_2291/gen_decks.py`): Yagi
elements of tubes stepping 1.25, 1.0, 0.875 and 0.75 in toward the tips,
about 1 in segments, so every section is shorter than 3a and each element is
one coaxial line with radius steps; each tip's length is not a whole number
of inches. `stepped_yagi.nec` is the issue's timing deck (four elements, 15
frequencies, about 400 segments a line); `stepped_yagi_small.nec` the same
shape at 1/8 scale; `stepped_element.nec` one element whose sections are long
enough for the base's Toeplitz blocks.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from momwire import _exact_kernel as EK
from momwire import bspline as _bspline
from momwire._accel import acc

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "exact_serial_2291"
SMALL = FIX / "stepped_yagi_small.nec"
ELEMENT = FIX / "stepped_element.nec"

pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "exact_kernel_cross_plans"),
        reason="the C++ accelerators (momwire#2291 hooks) are not built",
    ),
    pytest.mark.skipif(
        sys.version_info < (3, 12),
        reason="the C++ route's reader copies CPython 3.12's float rules",
    ),
]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SPLIT = ROOT / "scripts" / "core_split"
rc = _load("exact_serial_2291_rc", SPLIT / "nec4_run_compare.py")


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64).tobytes()


def _same(a, b):
    return a.shape == b.shape and _bits(a) == _bits(b)


@pytest.fixture
def hooks():
    """Every switch on (the shipped routes), the plan caches emptied (a
    switch turned off empties its cache), counters zeroed; restored after."""
    py_plan = acc.exact_kernel_cross_plan(False)
    cxx_plan = acc.bspline_exact_cross_plan(False)
    acc.exact_kernel_cross_plan(True)
    acc.bspline_exact_cross_plan(True)
    acc.exact_kernel_cross_plans(True)
    acc.bspline_exact_cross_plans(True)
    yield
    acc.exact_kernel_cross_plan(py_plan)
    acc.bspline_exact_cross_plan(cxx_plan)


# ---- the plan against the per-window route, on one line ----------------------


def _line(n_per=(7, 9, 11, 9, 7), dias=(0.75, 1.0, 1.25, 1.0, 0.75), tip=(1.07, 1.03)):
    """A stepped coaxial line in metres: sections of n_per segments at the
    given diameters (inches), 1 in segments, the two tip sections uneven."""
    inch = 0.0254
    h, a, lab = [], [], []
    for s, (m, d) in enumerate(zip(n_per, dias, strict=True)):
        seg = tip[0] if s == 0 else tip[1] if s == len(n_per) - 1 else 1.0
        h += [seg * inch] * m
        a += [d / 2 * inch] * m
        lab += [dias.index(d)] * m
    h = np.array(h)
    x0 = np.concatenate([[0.0], np.cumsum(h)[:-1]])
    return x0, np.ones_like(h), h, np.array(a), np.array(lab, dtype=np.int64)


K = 2 * np.pi / 21.4


def _rows(windows, max_cached=None, plan=True, line=None):
    x0, sgn, h, a, lab = line or _line()
    was = acc.exact_kernel_cross_plan(plan)
    try:
        acc.exact_kernel_cross_plans(True)
        c = EK.CoaxialCrossRowsAccel(x0, sgn, h, a, lab, K, 3, max_cached=max_cached)
        out = [c.rows(r0, r1) for r0, r1 in windows]
        return out, c.evaluated, c._impl.cached, acc.exact_kernel_cross_plans(True)
    finally:
        acc.exact_kernel_cross_plan(was)


def _windows(n, size):
    return [(r0, min(n, r0 + size)) for r0 in range(0, n, size)]


@pytest.mark.parametrize("size", [43, 10, 1])
def test_the_plan_route_is_the_window_routes_bits(size, hooks):
    n = _line()[0].size
    ws = _windows(n, size)
    on, ev_on, ca_on, c_on = _rows(ws)
    off, ev_off, ca_off, c_off = _rows(ws, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off)
    # the plan served every window; off, none
    assert c_on["plan_windows"] == len(ws) and c_on["legacy_windows"] == 0, c_on
    assert c_off["plan_windows"] == 0 and c_off["legacy_windows"] == len(ws), c_off


def test_a_second_frequency_finds_the_plan(hooks):
    x0, sgn, h, a, lab = _line()
    acc.exact_kernel_cross_plans(True)
    for k in (K, 1.01 * K, 1.02 * K):
        EK.CoaxialCrossRowsAccel(x0, sgn, h, a, lab, k, 3).rows(0, x0.size)
    c = acc.exact_kernel_cross_plans(True)
    assert (c["built"], c["found"], c["plan_windows"]) == (1, 2, 3), c
    # another geometry is never served the first one's plan
    EK.CoaxialCrossRowsAccel(x0, sgn, h * (1 + 1e-9), a, lab, K, 3).rows(0, x0.size)
    assert acc.exact_kernel_cross_plans(True)["built"] == 1


@pytest.mark.parametrize(
    "windows",
    [
        # out of order: the window route from (30, 43) on
        [(0, 20), (30, 43), (20, 30)],
        [(10, 43), (0, 10)],  # not from row 0
        [(0, 43), (0, 43)],  # the same rows twice
    ],
    ids=["out_of_order", "late_start", "repeat"],
)
def test_windows_out_of_order_fall_back_with_the_same_bits(windows, hooks):
    on, ev_on, ca_on, c_on = _rows(windows)
    off, ev_off, ca_off, _ = _rows(windows, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off)
    assert c_on["legacy_windows"] >= 1, c_on


@pytest.mark.parametrize("cap", [0, 1, 50, 200])
def test_a_cap_the_line_reaches_declines_the_plan(cap, hooks):
    n = _line()[0].size
    ws = _windows(n, 10)
    on, ev_on, ca_on, c_on = _rows(ws, max_cached=cap)
    off, ev_off, ca_off, _ = _rows(ws, max_cached=cap, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off)
    assert ca_on <= cap
    # the line meets more keys than any of these caps: declined (built, or
    # found declined at a larger cap), every window the per-window route's
    assert c_on["plan_windows"] == 0 and c_on["legacy_windows"] == len(ws), c_on
    assert c_on["declined"] + c_on["found"] == 1, c_on


def test_a_cap_the_line_stays_under_keeps_the_plan(hooks):
    n = _line()[0].size
    ws = _windows(n, 10)
    _o, _e, keys, _c = _rows(ws, plan=False)
    on, ev_on, ca_on, c_on = _rows(ws, max_cached=keys)
    off, ev_off, ca_off, _ = _rows(ws, max_cached=keys, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off) == (keys, keys)
    assert c_on["declined"] == 0 and c_on["plan_windows"] == len(ws), c_on


def test_the_plan_route_does_not_depend_on_the_thread_count(hooks):
    from threadpoolctl import threadpool_limits

    n = _line()[0].size
    got = []
    for t in (1, 2, 4, 8):
        with threadpool_limits(limits=t, user_api="openmp"):
            got.append(_rows(_windows(n, 7))[0])
    for g in got[1:]:
        assert all(_same(x, y) for x, y in zip(got[0], g, strict=True))


# ---- the decks, through both bs2 routes ---------------------------------------


def _py_Z(text):
    return [s[0] for s in rc.py_arrays(text)[1]]


def _cxx_Z(text):
    try:
        rc.blas_addresses("bs2")
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")
    ok, why, solves = rc.cxx_arrays(text)
    assert ok, why
    return [s[0] for s in solves]


def test_the_decks_run_the_coaxial_cross_kernel(hooks):
    """Every section is shorter than 3a: the exact kernel engages by itself,
    and each element is a line with radius steps (a cross job)."""
    for deck in (SMALL, ELEMENT, FIX / "stepped_yagi.nec"):
        for card in deck.read_text().splitlines():
            if card.startswith("GW"):
                f = card.split()
                ns, (x0, y0, z0, x1, y1, z1, a) = int(f[2]), map(float, f[3:10])
                seg = np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]) / ns
                assert seg < 3 * a, (deck.name, card)
    text = SMALL.read_text()
    _py_Z(text)
    c = acc.exact_kernel_cross_plans(True)
    # four lines, three frequencies: each line's plan built once, found twice
    want = {
        "built": 4,
        "found": 8,
        "declined": 0,
        "plan_windows": 12,
        "legacy_windows": 0,
    }
    assert c == want, c
    made = []
    orig = EK.coaxial_cross_rows

    def spy(*a, **kw):
        made.append(orig(*a, **kw))
        return made[-1]

    try:
        EK.coaxial_cross_rows = spy
        _py_Z(text)
    finally:
        EK.coaxial_cross_rows = orig
    assert len(made) == 12
    assert all(isinstance(m, EK.CoaxialCrossRowsAccel) for m in made)
    assert all(m.evaluated > 0 for m in made)


@pytest.mark.parametrize("rows", [None, 5])
def test_the_python_route_is_the_window_routes_bits(rows, hooks, monkeypatch):
    monkeypatch.setattr(_bspline, "_EXACT_KERNEL_ROWS_OVERRIDE", rows)
    text = SMALL.read_text()
    on = _py_Z(text)
    c_on = acc.exact_kernel_cross_plans(True)
    acc.exact_kernel_cross_plan(False)
    off = _py_Z(text)
    c_off = acc.exact_kernel_cross_plans(True)
    assert len(on) == len(off) == 3
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    windows = c_on["plan_windows"]
    assert c_on["legacy_windows"] == 0 and windows >= (12 if rows is None else 24), c_on
    assert c_off["plan_windows"] == 0 and c_off["legacy_windows"] == windows, c_off


@pytest.mark.parametrize("deck", [SMALL, ELEMENT], ids=lambda p: p.stem)
def test_the_cxx_route_is_the_serial_routes_bits(deck, hooks):
    """The C++ fill's correction with the plans and the parallel base, against
    both off; and both against the Python route (one text, one answer)."""
    text = deck.read_text()
    was = acc.bspline_base_rows_parallel(True, 0)  # split every subtraction
    try:
        acc.bspline_base_rows_routes(True)
        on = _cxx_Z(text)
        plans = acc.bspline_exact_cross_plans(True)
        base = acc.bspline_base_rows_routes(True)
        acc.bspline_exact_cross_plan(False)
        acc.bspline_base_rows_parallel(False)
        off = _cxx_Z(text)
        plans_off = acc.bspline_exact_cross_plans(True)
        base_off = acc.bspline_base_rows_routes(True)
    finally:
        acc.bspline_base_rows_parallel(was)
    assert len(on) == len(off) >= 1
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert plans["plan_windows"] >= 1 and plans["legacy_windows"] == 0, plans
    assert plans_off["plan_windows"] == 0, plans_off
    assert plans_off["legacy_windows"] == plans["plan_windows"], plans_off
    assert base["row_splits"] >= 1, base
    if deck.stem == "stepped_element":
        # long sections: the off-edge runs take Toeplitz blocks, as tasks
        assert base["task_phases"] >= 1 and base["tasks"] >= 2, base
    assert base_off == {"task_phases": 0, "tasks": 0, "row_splits": 0}, base_off
    py = _py_Z(text)
    assert all(_same(x, y) for x, y in zip(on, py, strict=True))


def test_the_cxx_route_does_not_depend_on_the_thread_count(hooks):
    from threadpoolctl import threadpool_limits

    text = ELEMENT.read_text()
    was = acc.bspline_base_rows_parallel(True, 0)
    try:
        got = []
        for t in (1, 2, 4, 8):
            with threadpool_limits(limits=t, user_api="openmp"):
                got.append(_cxx_Z(text))
    finally:
        acc.bspline_base_rows_parallel(was)
    for g in got[1:]:
        assert all(_same(x, y) for x, y in zip(got[0], g, strict=True))
    assert acc.bspline_base_rows_routes(True)["tasks"] >= 4
