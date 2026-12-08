"""razor2p's exact-kernel cross rows: the line key plan (momwire#2291).

`PointCrossRowsCore` (`_exact_kernel_cross_inline.h`) keyed every cross pair
of a window, looked it up in its cache and numbered the window's new keys one
pair at a time on the calling thread, at every frequency. Which key each pair
carries, the order the keys are first met in and each key's first pair depend
on the line and its observers alone, so `PointCrossPlan` (the shared
`LinePlan`, `_exact_kernel_line_plan_inline.h`, bs2's too) holds them once per
geometry and every frequency reads them on every thread.

razor2p's cap (4 n + 1024 keys) is far under a stepped line's key count, so
unlike bs2's this plan is not declined at the cap: a window replays it, each
key met in an earlier window and never kept evaluated again from its first
pair in this window. The plan route must give the per-window route's bits
window for window, whatever the windows, the cap or the thread count, and
fall back to the per-window route where its conditions fail.

The mask and subtraction after the base moments in the C++ correction
(`add_exact_correction`, `_razor_exact_core.cpp`) split over observer rows;
elementwise, so the thread-count tests hold them.

Each test counts which route ran: a hook that stopped reaching the code would
otherwise compare the per-window route with itself. The decks are #2291's
invented stepped-tube Yagis (`fixtures/exact_serial_2291/gen_decks.py`).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _exact_kernel as EK
from momwire import razor
from momwire._accel import acc

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "exact_serial_2291"
SMALL = FIX / "stepped_yagi_small.nec"
ELEMENT = FIX / "stepped_element.nec"

pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "exact_kernel_point_cross_plans"),
        reason="the C++ accelerators (momwire#2291 hooks) are not built",
    ),
    pytest.mark.skipif(
        sys.version_info < (3, 12),
        reason="the C++ route's reader copies CPython 3.12's float rules",
    ),
]

LINUX = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the two routes are held bit for bit on Linux, where the house gates are",
)
FRONT = pytest.mark.skipif(
    not getattr(razor, "_HAVE_RAZOR_FRONT_CXX", False),
    reason="accelerator without razor2p's C++ front route",
)


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64).tobytes()


def _same(a, b):
    return a.shape == b.shape and _bits(a) == _bits(b)


@pytest.fixture
def hooks():
    """Both plans on (the shipped routes), their caches emptied (a switch
    turned off empties its cache), counters zeroed, the key bound its
    default; restored after."""
    py_plan = acc.exact_kernel_point_cross_plan(False)
    cxx_plan = acc.razor_exact_cross_plan(False)
    acc.exact_kernel_point_cross_plan(True)
    acc.razor_exact_cross_plan(True)
    py_keys = acc.exact_kernel_point_cross_plan_keys(-1)
    cxx_keys = acc.razor_exact_cross_plan_keys(-1)
    acc.exact_kernel_point_cross_plans(True)
    acc.razor_exact_cross_plans(True)
    yield
    acc.exact_kernel_point_cross_plan(py_plan)
    acc.razor_exact_cross_plan(cxx_plan)
    acc.exact_kernel_point_cross_plan_keys(py_keys)
    acc.razor_exact_cross_plan_keys(cxx_keys)


# ---- the plan against the per-window route, on one line ----------------------


def _line(n_per=(7, 9, 11, 9, 7), dias=(0.75, 1.0, 1.25, 1.0, 0.75), tip=(1.07, 1.03)):
    """A stepped coaxial line in metres, sections of n_per segments at the
    given diameters (inches), 1 in segments with the two tips uneven; its
    observers are the segments' centres, as razor2p's are."""
    inch = 0.0254
    h, a, lab = [], [], []
    for s, (m, d) in enumerate(zip(n_per, dias, strict=True)):
        seg = tip[0] if s == 0 else tip[1] if s == len(n_per) - 1 else 1.0
        h += [seg * inch] * m
        a += [d / 2 * inch] * m
        lab += [dias.index(d)] * m
    h = np.array(h)
    x0 = np.concatenate([[0.0], np.cumsum(h)[:-1]])
    a, lab = np.array(a), np.array(lab, dtype=np.int64)
    return x0, np.ones_like(h), h, a, lab, (x0 + 0.5 * h, a.copy(), lab.copy())


K = 2 * np.pi / 21.4


def _rows(windows, max_cached=None, plan=True, line=None, observe=True, k=K):
    x0, sgn, h, a, lab, (X, A, L) = line or _line()
    was = acc.exact_kernel_point_cross_plan(plan)
    try:
        acc.exact_kernel_point_cross_plans(True)
        c = EK.PointCrossRowsAccel(x0, sgn, h, a, lab, k, 2, max_cached=max_cached)
        if observe:
            c.observe(X, A, L)
        out = [c.rows(X[r0:r1], A[r0:r1], L[r0:r1]) for r0, r1 in windows]
        return (
            out,
            c.evaluated,
            c._impl.cached,
            acc.exact_kernel_point_cross_plans(True),
        )
    finally:
        acc.exact_kernel_point_cross_plan(was)


def _windows(n, size):
    return [(r0, min(n, r0 + size)) for r0 in range(0, n, size)]


N = _line()[0].size


def _keys():
    """The line's key count: one window, nothing capped, so each key is
    evaluated once."""
    return _rows([(0, N)], plan=False)[1]


def test_an_element_meets_more_keys_than_razors_cap():
    """The premise of replaying the cap rather than declining at it: one
    element of `stepped_yagi.nec` (411 segments) meets far more keys than
    razor2p's 4 n + 1024 (`add_exact_correction`)."""
    line = _line(
        n_per=(70, 45, 54, 73, 54, 45, 70),
        dias=(0.75, 0.875, 1.0, 1.25, 1.0, 0.875, 0.75),
        tip=(1.0028, 1.0028),
    )
    n = line[0].size
    keys = _rows([(0, n)], plan=False, line=line)[1]
    assert keys > 20 * (4 * n + 1024), keys


@pytest.mark.parametrize("size", [43, 10, 1])
def test_the_plan_route_is_the_window_routes_bits(size, hooks):
    ws = _windows(N, size)
    on, ev_on, ca_on, c_on = _rows(ws)
    off, ev_off, ca_off, c_off = _rows(ws, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off) == (_keys(), _keys())
    # the plan served every window; off, none
    assert c_on["plan_windows"] == len(ws) and c_on["legacy_windows"] == 0, c_on
    assert c_off["plan_windows"] == 0 and c_off["legacy_windows"] == len(ws), c_off


@pytest.mark.parametrize("cap", [0, 1, 50, 200, 100_000])
@pytest.mark.parametrize("size", [10, 3])
def test_a_cap_the_line_passes_is_replayed_by_the_plan(cap, size, hooks):
    """Past the cap a key met again in a later window is evaluated again from
    its first pair in that window, on both routes: the same bits, the same
    evaluation count (more than the line's keys: the replay ran) and the same
    cache, and the plan serves every window."""
    ws = _windows(N, size)
    on, ev_on, ca_on, c_on = _rows(ws, max_cached=cap)
    off, ev_off, ca_off, _ = _rows(ws, max_cached=cap, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off)
    keys = _keys()
    assert ca_on == min(cap, keys)
    if cap < keys:
        assert ev_on > keys
    assert c_on["plan_windows"] == len(ws) and c_on["legacy_windows"] == 0, c_on
    assert c_on["declined"] == 0, c_on


def test_a_plan_past_its_key_bound_is_declined(hooks):
    """The plan's own bound (`point_cross_plan_keys`): a line meeting more
    keys is declined, built once and found declined after, and every window
    takes the per-window route with its bits; a bound the line stays within
    keeps the plan."""
    keys = _keys()
    ws = _windows(N, 10)
    off, ev_off, ca_off, _ = _rows(ws, max_cached=4 * N + 1024, plan=False)
    for bound, declined in ((keys - 1, True), (0, True), (keys, False)):
        acc.exact_kernel_point_cross_plan_keys(bound)
        on, ev_on, ca_on, c_on = _rows(ws, max_cached=4 * N + 1024)
        assert all(_same(x, y) for x, y in zip(on, off, strict=True))
        assert (ev_on, ca_on) == (ev_off, ca_off)
        if declined:
            assert c_on["declined"] == 1 and c_on["plan_windows"] == 0, c_on
            assert c_on["legacy_windows"] == len(ws), c_on
            # found declined at the next frequency, never rebuilt
            c = _rows(ws, max_cached=4 * N + 1024, k=1.01 * K)[3]
            assert (c["built"], c["found"], c["plan_windows"]) == (0, 1, 0), c
        else:
            assert c_on["declined"] == 0 and c_on["plan_windows"] == len(ws), c_on
        acc.exact_kernel_point_cross_plan(False)  # empties the cache
        acc.exact_kernel_point_cross_plan(True)


def test_a_second_frequency_finds_the_plan(hooks):
    x0, sgn, h, a, lab, (X, A, L) = _line()
    acc.exact_kernel_point_cross_plans(True)
    for k in (K, 1.01 * K, 1.02 * K):
        c = EK.PointCrossRowsAccel(x0, sgn, h, a, lab, k, 2)
        c.observe(X, A, L)
        c.rows(X, A, L)
    c = acc.exact_kernel_point_cross_plans(True)
    assert (c["built"], c["found"], c["plan_windows"]) == (1, 2, 3), c
    # another line, or other observers on this one, never get its plan
    for other in (
        (x0, sgn, h * (1 + 1e-9), a, lab, X),
        (x0, sgn, h, a, lab, X + 1e-12),
    ):
        c = EK.PointCrossRowsAccel(*other[:5], K, 2)
        c.observe(other[5], A, L)
        c.rows(other[5], A, L)
    c = acc.exact_kernel_point_cross_plans(True)
    assert (c["built"], c["found"]) == (2, 0), c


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
@pytest.mark.parametrize("cap", [None, 50])
def test_windows_out_of_order_fall_back_with_the_same_bits(windows, cap, hooks):
    on, ev_on, ca_on, c_on = _rows(windows, max_cached=cap)
    off, ev_off, ca_off, _ = _rows(windows, max_cached=cap, plan=False)
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
    assert (ev_on, ca_on) == (ev_off, ca_off)
    assert c_on["legacy_windows"] >= 1, c_on


def test_observers_other_than_the_planned_ones_fall_back(hooks):
    """A window whose observers are not the plan's next rows (here one
    observer moved by an ulp) takes the per-window route, from there on."""
    x0, sgn, h, a, lab, (X, A, L) = _line()
    moved = X.copy()
    moved[25] = np.nextafter(moved[25], np.inf)
    ws = _windows(N, 10)
    got = {}
    for plan in (True, False):
        was = acc.exact_kernel_point_cross_plan(plan)
        try:
            acc.exact_kernel_point_cross_plans(True)
            c = EK.PointCrossRowsAccel(x0, sgn, h, a, lab, K, 2, max_cached=30)
            c.observe(X, A, L)
            got[plan] = [c.rows(moved[r0:r1], A[r0:r1], L[r0:r1]) for r0, r1 in ws]
            counts = acc.exact_kernel_point_cross_plans(True)
        finally:
            acc.exact_kernel_point_cross_plan(was)
        if plan:
            assert counts["plan_windows"] == 2, counts
            assert counts["legacy_windows"] == len(ws) - 2, counts
    assert all(_same(x, y) for x, y in zip(got[True], got[False], strict=True))


def test_observing_after_the_first_window_changes_nothing(hooks):
    x0, sgn, h, a, lab, (X, A, L) = _line()
    c = EK.PointCrossRowsAccel(x0, sgn, h, a, lab, K, 2)
    c.rows(X[:10], A[:10], L[:10])
    c.observe(X, A, L)
    c.rows(X[10:], A[10:], L[10:])
    counts = acc.exact_kernel_point_cross_plans(True)
    assert counts["built"] == 0 and counts["legacy_windows"] == 2, counts


def test_the_plan_route_does_not_depend_on_the_thread_count(hooks):
    from threadpoolctl import threadpool_limits

    got = []
    for t in (1, 2, 4, 8):
        with threadpool_limits(limits=t, user_api="openmp"):
            got.append(_rows(_windows(N, 7), max_cached=40)[0])
    for g in got[1:]:
        assert all(_same(x, y) for x, y in zip(got[0], g, strict=True))


def test_the_numpy_rows_take_the_observers_too():
    x0, sgn, h, a, lab, (X, A, L) = _line()
    c = EK.PointCrossRows(x0, sgn, h, a, lab, K, 2)
    c.observe(X, A, L)  # nothing to plan
    assert c.rows(X[:5], A[:5], L[:5]).shape == (2, 5, N)


# ---- the decks, through both razor2p routes -----------------------------------


def _kwargs(deck):
    """The seam's RazorSolver keywords for the deck's first preparation."""
    out = acc.nec5_razor_seam(deck.read_text().encode("latin-1"), solve=False)
    assert out["route"] == "served", out
    return out["prepared"][0]["kwargs"]


def _solve(kw, cxx, plan, monkeypatch):
    """compute_port_solution's X on one route (`_RAZOR_CXX`: the C++ front
    route, `_razor_exact_core.cpp` over the core TU's rows; else the Python
    route over the binding TU's), with that TU's plan switched, and the
    route's plan counters."""
    monkeypatch.setattr(razor, "_RAZOR_CXX", cxx)
    switch = acc.razor_exact_cross_plan if cxx else acc.exact_kernel_point_cross_plan
    counts = acc.razor_exact_cross_plans if cxx else acc.exact_kernel_point_cross_plans
    was = switch(plan)
    try:
        counts(True)
        front = razor._CXX_FRONT_ROUTE.get("front", 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x = np.array(
                razor.RazorSolver(**kw).compute_port_solution().coeffs, copy=True
            )
        assert razor._CXX_FRONT_ROUTE.get("front", 0) == front + (1 if cxx else 0)
        return x, counts(True)
    finally:
        switch(was)


@pytest.fixture
def one_blas_thread():
    """The routes' LU threads apart: a threaded OpenBLAS factor reorders its
    sums, so the routes agree bit for bit on one BLAS thread (the exact
    correction's own threads are free)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        yield


@pytest.mark.parametrize(
    "cxx",
    [False, pytest.param(True, marks=FRONT)],
    ids=["python", "cxx"],
)
@pytest.mark.parametrize("chunk", [None, 200_000], ids=["one_window", "windows"])
def test_each_route_is_the_window_routes_bits(
    cxx, chunk, hooks, monkeypatch, one_blas_thread
):
    """On the element deck (483 segments, one line with radius steps; its
    windows split the subtraction), plan on against plan off on each route;
    with a smaller chunk the line takes five windows and passes the cap, so
    the replay runs on a real line."""
    if chunk is not None:
        monkeypatch.setattr(razor, "_CHUNK_ELEMS", chunk)
    kw = _kwargs(ELEMENT)
    on, c_on = _solve(kw, cxx, True, monkeypatch)
    off, c_off = _solve(kw, cxx, False, monkeypatch)
    assert _same(on, off)
    windows = 1 if chunk is None else 5
    assert c_on == {
        "built": 1,
        "found": 0,
        "declined": 0,
        "plan_windows": windows,
        "legacy_windows": 0,
    }, c_on
    assert c_off["plan_windows"] == 0 and c_off["legacy_windows"] == windows, c_off


@LINUX
@FRONT
def test_the_cxx_route_is_the_python_routes_bits(hooks, monkeypatch, one_blas_thread):
    """One text, one answer: the C++ front route with its plans against the
    Python route with its, five windows past the cap."""
    monkeypatch.setattr(razor, "_CHUNK_ELEMS", 200_000)
    kw = _kwargs(ELEMENT)
    py, c_py = _solve(kw, False, True, monkeypatch)
    cx, c_cx = _solve(kw, True, True, monkeypatch)
    assert _same(py, cx)
    assert c_py["plan_windows"] == c_cx["plan_windows"] == 5, (c_py, c_cx)


@FRONT
def test_the_cxx_route_does_not_depend_on_the_thread_count(
    hooks, monkeypatch, one_blas_thread
):
    from threadpoolctl import threadpool_limits

    monkeypatch.setattr(razor, "_CHUNK_ELEMS", 200_000)
    kw = _kwargs(ELEMENT)
    got = []
    for t in (1, 2, 4, 8):
        with threadpool_limits(limits=t, user_api="openmp"):
            got.append(_solve(kw, True, True, monkeypatch))
    for x, c in got:
        assert _same(got[0][0], x)
        assert c["plan_windows"] == 5, c


def test_the_seam_finds_each_lines_plan(hooks):
    """The executables' deck-to-solve route in process (`nec5_razor_seam`):
    the small Yagi's four lines, three frequencies, each line's plan built
    once and found twice, every window a plan's, and X the plan-off route's."""
    text = SMALL.read_text().encode("latin-1")

    def seam_x():
        out = acc.nec5_razor_seam(text, solve=True)
        assert out["route"] == "served" and len(out["prepared"]) == 3, out["route"]
        return [
            np.asarray(p["X"]) for p in out["prepared"]
        ], acc.razor_exact_cross_plans(True)

    on, c_on = seam_x()
    want = {
        "built": 4,
        "found": 8,
        "declined": 0,
        "plan_windows": 12,
        "legacy_windows": 0,
    }
    assert c_on == want, c_on
    acc.razor_exact_cross_plan(False)
    off, c_off = seam_x()
    assert c_off["plan_windows"] == 0 and c_off["legacy_windows"] == 12, c_off
    assert all(_same(x, y) for x, y in zip(on, off, strict=True))
