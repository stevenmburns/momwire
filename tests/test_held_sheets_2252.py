"""A fill's sheets live as long as its plan (momwire#2252).

`_SHEET_CACHE` keeps the `_SHEET_CACHE_MAX` most recent sheets of the
process. A buried fill on 32 exactly rotated radials planned 17 planes and 26
heights, 43 sheets, and its calls serve them plane by plane, so the LRU evicted
each sheet before its next use: 1,118 sheets built where 43 serve, +27 % of
the fill (Haswell, the Python drop-in), which the issue read as sheets that
cost more than they save. The plan now holds every sheet its fill asks for
(`SheetPlan.sheets`). A sheet's node depends on its key and position alone,
never on when it was built, so this moves no value: the tests pin the build
count, the values, and the old behaviour as the negative control.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _near_interface as ni

from test_plane_sheet_1173 import EPS_T, K_M, K_P, _plane_rows

pytestmark = pytest.mark.skipif(
    not (ni._HAVE_PLANE_SHEET_ACCEL and ni._use_column_accel()),
    reason="the plane sheet needs the C++ near-interface extension",
)

PLANES = (-0.15, -0.3, -0.45)


@pytest.fixture(autouse=True)
def _fresh_sheets(monkeypatch):
    """Each test starts with no cached sheet and zero counters."""
    monkeypatch.setattr(ni, "_SHEET_CACHE", type(ni._SHEET_CACHE)())
    monkeypatch.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))


def _calls():
    """Three calls, each with rows on every plane, as a fill's tiles ask."""
    rows = [_plane_rows(v, n=40, seed=i) for i, v in enumerate(PLANES)]
    return [
        np.ascontiguousarray(np.concatenate([r[k::3] for r in rows])) for k in range(3)
    ]


def _fill(plan):
    return [
        ni._evaluate_fresh(EPS_T, K_P, sub, 1e-10, ni._LAM_MULT, plan=plan)
        for sub in _calls()
    ]


def test_a_plan_with_more_sheets_than_the_cache_builds_each_once(monkeypatch):
    """Three planes past a one-sheet cache: each sheet built once, and every
    call's values the same floats as the same fill under a cache that holds
    them all."""
    monkeypatch.setattr(ni, "_SHEET_CACHE_MAX", 100)
    ref = _fill(ni.SheetPlan(PLANES))
    assert ni._SHEET_STATS["sheets_built"] == len(PLANES)
    assert ni._SHEET_STATS["sheet_rows"] > 0

    monkeypatch.setattr(ni, "_SHEET_CACHE", type(ni._SHEET_CACHE)())
    monkeypatch.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))
    monkeypatch.setattr(ni, "_SHEET_CACHE_MAX", 1)
    plan = ni.SheetPlan(PLANES)
    got = _fill(plan)
    assert ni._SHEET_STATS["sheets_built"] == len(PLANES)
    assert len(plan.sheets) == len(PLANES)
    assert len(ni._SHEET_CACHE) == 1
    for a, b in zip(got, ref, strict=True):
        assert np.array_equal(a, b)


def test_another_fill_of_the_plan_shares_its_sheets(monkeypatch):
    """`for_another_fill` (`sheet_plan_shared`) hands the other fill the same
    sheets, so it builds none."""
    monkeypatch.setattr(ni, "_SHEET_CACHE_MAX", 1)
    plan = ni.SheetPlan(PLANES)
    first = _fill(plan)
    built = ni._SHEET_STATS["sheets_built"]
    other = plan.for_another_fill()
    assert other.sheets is plan.sheets
    again = _fill(other)
    assert ni._SHEET_STATS["sheets_built"] == built == len(PLANES)
    for a, b in zip(again, first, strict=True):
        assert np.array_equal(a, b)


def test_without_the_plan_the_cache_bound_rebuilds(monkeypatch):
    """The negative control: asked without a plan's hold (`held=None`, the
    route before momwire#2252), a one-sheet cache rebuilds a sheet each time
    another came between, and the rebuilt sheet's values are the first's."""
    monkeypatch.setattr(ni, "_SHEET_CACHE_MAX", 1)
    rows = _plane_rows(PLANES[0], n=20)
    idx = np.arange(rows.shape[0])
    outs = []
    for v in (PLANES[0], PLANES[1], PLANES[0]):
        sheet = ni._plane_sheet(K_P, K_M, v, ni._LAM_MULT, 12.5, 25.0)
        if v == PLANES[0]:
            out = np.empty((rows.shape[0], ni.N_KEYS), dtype=np.complex128)
            sheet.interpolate(rows, idx, out)
            outs.append(out)
    assert ni._SHEET_STATS["sheets_built"] == 3
    assert np.array_equal(outs[0], outs[1])

    monkeypatch.setattr(ni, "_SHEET_CACHE", type(ni._SHEET_CACHE)())
    monkeypatch.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))
    held = {}
    for v in (PLANES[0], PLANES[1], PLANES[0]):
        ni._plane_sheet(K_P, K_M, v, ni._LAM_MULT, 12.5, 25.0, held=held)
    assert ni._SHEET_STATS["sheets_built"] == 2
    assert len(held) == 2
