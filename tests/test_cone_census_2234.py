"""momwire#2234: the cone census through its pair index, and one plan per
two-radius crossing.

The census (`_cone_census`) costs every fan seed on the (above group, below
node) pairs whose slope is in the fan's window. It found them one group at a
time (`_ConeLoop`), fans x groups numpy calls over every below node: ~46 s a
call at 16 sloped radials, for no cone taken, and the two-radius crossing ran
it twice on the same node pairs. `_ConeIndex` finds the same pairs from a
sorted index, and `sheet_plan_shared` plans each distinct input once.

Neither may change a plan. The gates here: the index against the loop on
decks that take cones and on decks that decline every fan -- the plan to the
bit, every fan the census costed (`_CONE_TRACE`) and every counter; the same
check failing when the index's windows are narrowed; the C++ twin's census
against Python's; and the two-radius fill planning once with the impedance
unchanged to the bit.
"""

from __future__ import annotations

import contextlib
import math
import warnings

import numpy as np
import pytest

from momwire import _accel
from momwire import _near_interface as ni

from test_cone_sheet_1595 import A, EPS_T, K_M, K_P, _vertical_over_slant

pytestmark = pytest.mark.skipif(
    not (ni._use_cone() and ni._use_column_accel()),
    reason="the cone sheets need the C++ near-interface extension",
)

ACC = _accel.acc
HAVE_CXX = ACC is not None and hasattr(ACC, "near_interface_eval_designed")


@pytest.fixture(autouse=True)
def _fresh_sheets(monkeypatch):
    """Each test starts with no cached sheet, zero counters and no trace."""
    monkeypatch.setattr(ni, "_SHEET_CACHE", type(ni._SHEET_CACHE)())
    monkeypatch.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))
    monkeypatch.setattr(ni, "_CONE_TRACE", None)


# ----------------------------------------------------------------------
# invented node pairs
# ----------------------------------------------------------------------


def _gauss(nseg, k=2):
    gl = np.polynomial.legendre.leggauss(k)[0]
    return np.concatenate([(j + 0.5 + 0.5 * gl) / nseg for j in range(nseg)])


def _two_apexes():
    """Two radial sets under one vertical, apex at the interface and 1" below
    it: two fans, both taken."""
    (above, b0), _ = _vertical_over_slant(n_rad=8)
    (_above, b1), _ = _vertical_over_slant(n_rad=8, apex=-0.0254)
    return [(above, np.concatenate([b0, b1]))]


def _staggered(n_rad=8, step=0.7e-4, sets=3):
    """Radials from the axis whose slopes come in `sets` steps `step` apart
    (relative): within `_CONE_FAN_REL` of each other, so the second fan
    seed's window holds the first's pairs as well as its own."""
    t = _gauss(30, 4)
    above = np.stack([0 * t, 0 * t, 5.0 * t], axis=1)
    below = []
    for r in range(n_rad):
        th = 2.0 * np.pi * r / n_rad + 0.05 * r
        ex, ey = round(5.0 * np.cos(th), 6), round(5.0 * np.sin(th), 6)
        dz = -0.0508 * (1.0 + step * (r % sets))
        below.append(np.stack([t * ex, t * ey, t * dz], axis=1))
    return [(above, np.concatenate(below))]


def _sloped_field(n=8, seed=2234):
    """The issue's shape as one node pair: a vertical over N radials sloping
    from 0.25 m at the hub to the soil at 6 m and on to 0.2 m deep at 12 m.
    The below nodes are shuffled, as a fill's blocks list them out of wire
    order: consecutive nodes on different radials name hundreds of fan seeds,
    and the census declines every one."""
    ta, ts, tv = _gauss(6), _gauss(10), _gauss(10)
    above = [np.stack([0 * tv, 0 * tv, 0.25 + 9.75 * tv], axis=1)]
    below = []
    for i in range(n):
        c, s = (
            round(math.cos(2 * math.pi * i / n), 6),
            round(math.sin(2 * math.pi * i / n), 6),
        )
        above.append(np.stack([6.0 * c * ta, 6.0 * s * ta, 0.25 * (1 - ta)], axis=1))
        r = 6.0 + 6.0 * ts
        below.append(np.stack([r * c, r * s, -0.2 * ts], axis=1))
    below = np.concatenate(below)
    below = below[np.random.default_rng(seed).permutation(below.shape[0])]
    return [(np.concatenate(above), below)]


def _axes():
    """`test_the_census_declines_what_does_not_pay`'s four radials on the axes."""
    t = _gauss(30, 4)
    above = np.stack([0 * t, 0 * t, 5.0 * t], axis=1)
    below = np.concatenate(
        [
            np.stack([t * ex, t * ey, -0.0625 * t], axis=1)
            for ex, ey in ((4.0, 0.0), (0.0, 4.0), (-4.0, 0.0), (0.0, -4.0))
        ]
    )
    return [(above, below)]


DECKS = {
    "slant16": lambda: [_vertical_over_slant(n_rad=16)[0]],
    "slant8_apex": lambda: [_vertical_over_slant(n_rad=8, apex=-0.0254)[0]],
    "slant16_4dp": lambda: [_vertical_over_slant(n_rad=16, decimals=4)[0]],
    "two_apexes": _two_apexes,
    "sloped_field": _sloped_field,
    "axes": _axes,
}


def _plan(specs, index, monkeypatch):
    """`sheet_plan` through the index or the loop: (plan, trace, counters)."""
    monkeypatch.setattr(ni, "_CONE_INDEX", index)
    monkeypatch.setattr(ni, "_CONE_TRACE", [])
    monkeypatch.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))
    plan = ni.sheet_plan(EPS_T, K_P, specs, A)
    return plan, ni._CONE_TRACE, dict(ni._SHEET_STATS)


def _bits(plan):
    """Every field of a plan, as bytes and exact floats."""
    arrays = [plan.planes, plan.heights, plan.depths, plan.lo, plan.hi]
    return (
        [None if v is None else (v.dtype.str, v.tobytes()) for v in arrays],
        plan.fold,
        [(*c[:4], c[4].dtype.str, c[4].tobytes(), c[5]) for c in plan.cones],
    )


def _same(got, ref):
    return _bits(got[0]) == _bits(ref[0]) and got[1] == ref[1] and got[2] == ref[2]


# ----------------------------------------------------------------------
# the index against the loop
# ----------------------------------------------------------------------


@pytest.mark.parametrize("deck", sorted(DECKS))
def test_the_index_is_the_loop(deck, monkeypatch):
    """The plan to the bit, every fan costed with every quantity the trace
    records, and every counter: the index finds the loop's pairs."""
    specs = DECKS[deck]()
    loop = _plan(specs, False, monkeypatch)
    index = _plan(specs, True, monkeypatch)
    assert _same(index, loop)
    # The decks are what their names say: cones taken, or fans declined.
    if deck in ("sloped_field", "axes"):
        assert index[0].cones == () and index[1]
        assert index[2]["cone_declined_rows"] > 0
    else:
        assert index[0].cones
    if deck == "sloped_field":
        assert len(index[1]) > 100


def test_a_later_fan_holds_only_what_no_taken_fan_holds(monkeypatch):
    """`_cone_take` gives a row to the first cone holding it, so the census
    costs a later fan on what the taken fans left. The staggered radials name
    two seeds whose windows overlap; with the fan bound lifted the first is
    taken and the second holds nothing left (not costed). Index and loop
    agree on both sides of that."""
    specs = _staggered()
    loop = _plan(specs, False, monkeypatch)
    index = _plan(specs, True, monkeypatch)
    assert _same(index, loop)
    assert index[0].cones == () and len(index[1]) == 2
    monkeypatch.setattr(ni, "_CONE_FAN_ERR", 1.0)
    loop = _plan(specs, False, monkeypatch)
    index = _plan(specs, True, monkeypatch)
    assert _same(index, loop)
    assert len(index[0].cones) == 1 and len(index[1]) == 1


def test_a_narrowed_index_fails_the_same_check(monkeypatch):
    """The check can fail: windows narrowed below the fan's own (a negative
    slack) lose pairs the loop holds, and the plans differ."""
    specs = DECKS["slant16"]()
    loop = _plan(specs, False, monkeypatch)
    monkeypatch.setattr(ni, "_CONE_INDEX_SLACK", -1e-3)
    index = _plan(specs, True, monkeypatch)
    assert loop[0].cones
    assert not _same(index, loop)


def _edge_holds(zf):
    """Index and loop holding a window of ONE slope, a pair's own as the loop
    computes it (`(z' - zf) / u`), for a sample of the sloped radials'
    pairs: the case a window's edge decides."""
    (above, below), _rows = _vertical_over_slant(n_rad=8, apex=-0.0254)
    per, _cand = ni._cone_sides([(above, below)], [])
    rho = np.hypot(np.hypot(below[:, 0] - 0.0, below[:, 1] - 0.0), A)
    u = ni._cone_u(rho, A)
    sl = (below[:, 2] - zf) / u
    out = []
    for w in sl[(rho > A) & (u > 0.0)][::37].tolist():
        index = ni._ConeIndex(per, A, [(zf, w, w)]).hold(zf, w, w)
        loop = ni._ConeLoop(per, A, None).hold(zf, w, w)
        out.append((w, index, loop))
    return out


def _held_alike(index, loop):
    if index is None or loop is None:
        return index is loop
    *got, rl, ul = index[1:]
    *ref, rl_ref, ul_ref = loop[1:]
    return (
        all(np.array_equal(x, y) for x, y in zip(got, ref, strict=True))
        and np.array_equal(np.sort(rl), np.sort(rl_ref))
        and np.array_equal(np.sort(ul), np.sort(ul_ref))
    )


@pytest.mark.parametrize("zf", [0.0, -0.0254])
def test_a_pair_on_its_window_edge_is_held(zf):
    """A window of one slope holds the pair whose slope it is, through the
    index as through the loop: the query's ends are inclusive and its slack
    covers the key's rounding. At zf = 0 the key z' / u IS the slope, to the
    bit, so the window's edge is the pair's key."""
    held = _edge_holds(zf)
    assert len(held) > 10
    for _w, index, loop in held:
        assert loop is not None
        assert _held_alike(index, loop)


def test_a_window_narrowed_by_an_ulp_loses_its_edge(monkeypatch):
    """The edge check can fail: a slack of -1e-15 (a few ulp inward) drops
    every one-slope window's own pair at zf = 0."""
    monkeypatch.setattr(ni, "_CONE_INDEX_SLACK", -1e-15)
    held = _edge_holds(0.0)
    assert all(index is None and loop is not None for _w, index, loop in held)


@pytest.mark.skipif(not HAVE_CXX, reason="needs the extension's TEST-ONLY hooks")
@pytest.mark.parametrize("deck", ["two_apexes", "sloped_field"])
def test_the_cxx_census_is_pythons(deck, monkeypatch):
    """The C++ twin's census (its own index) takes Python's cones, edges,
    corner, heights and coarse pair, on a deck taking two and on one
    declining hundreds of fans."""
    specs = DECKS[deck]()
    plan = _plan(specs, True, monkeypatch)[0]
    e = np.empty(0)
    cx = ACC.near_interface_eval_designed(K_P, K_M, specs, A, e, e, e)
    assert len(cx["cones"]) == len(plan.cones)
    for (zf, blo, bhi, d, zs, p_fan), c in zip(plan.cones, cx["cones"], strict=True):
        assert (zf, blo, bhi, d, p_fan) == (*c[:4], c[5])
        assert np.array_equal(zs, np.asarray(c[4]))


# ----------------------------------------------------------------------
# one plan per two-radius crossing
# ----------------------------------------------------------------------


def _radial_field_deck(n=4):
    """An invented vertical over N radials sloping from 0.25 m into the soil
    (the issue's shape, coarse), nec5 dialect over Sommerfeld ground."""
    lines = ["CM invented: vertical over sloped radials entering soil", "CE"]
    lines.append("GW 1 10 0 0 0.25 0 0 10 0.02")
    tag = 2
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        lines.append(f"GW {tag} 6 0 0 0.25 {6 * c:.6f} {6 * s:.6f} 0 0.001")
        lines.append(
            f"GW {tag + 1} 10 {6 * c:.6f} {6 * s:.6f} 0 {12 * c:.6f} {12 * s:.6f} -0.2 0.001"
        )
        tag += 2
    lines += ["GE -1", "GN 2 0 0 0 13 0.005", "FR 0 1 0 0 7.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


def test_the_two_radius_crossing_plans_once(monkeypatch):
    """At one radius the two-radius crossing's above and below fills ask the
    same plan: the census runs once, the second fill takes the first's plan
    (`plans_shared`), both still count as planned, and the impedance is the
    one planning twice gives, to the bit."""
    from momwire import _crossing_fill
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    # Two fills to share a plan between: since momwire#2237 the one-radius
    # pair evaluates its main sandwich once, so one fill plans
    # (tests/test_two_radius_shared_main_2237.py). Off, the pair is the two
    # fills this plan sharing serves -- as it still is at two radii.
    monkeypatch.setattr(_crossing_fill, "_SHARE_TWO_RADIUS_MAIN", False)
    calls = {"plan": 0, "census": 0}
    plan, census = ni.sheet_plan, ni._cone_census

    def counted_plan(*args):
        calls["plan"] += 1
        return plan(*args)

    def counted_census(*args):
        calls["census"] += 1
        return census(*args)

    monkeypatch.setattr(ni, "sheet_plan", counted_plan)
    monkeypatch.setattr(ni, "_cone_census", counted_census)
    # The count is of the Python census's calls; the C++ census (momwire#2289)
    # is held to it in tests/test_sheet_plan_cxx_2289.py.
    monkeypatch.setattr(ni, "_PLAN_CXX", False)
    deck = _radial_field_deck()
    got = {}
    for shared in (True, False):
        with pytest.MonkeyPatch.context() as m:
            if not shared:
                m.setattr(ni, "sheet_plan_shared", contextlib.nullcontext)
            m.setattr(ni, "_SHEET_STATS", dict.fromkeys(ni._SHEET_STATS, 0))
            calls.update(plan=0, census=0)
            with warnings.catch_warnings():
                # The deck's advisories (extended kernel, coarse crossing
                # node) are not this test's subject.
                warnings.simplefilter("ignore")
                rd = serve(parse_nec5(deck), basis="bspline")
            got[shared] = (
                [repr(complex(s.impedance)) for s in rd.sources],
                dict(calls),
                dict(ni._SHEET_STATS),
            )
    (z1, c1, s1), (z2, c2, s2) = got[True], got[False]
    assert z1 == z2
    assert c1 == {"plan": 2, "census": 1}
    assert c2 == {"plan": 2, "census": 2}
    assert s1["plans_shared"] == 1 and s2["plans_shared"] == 0
    assert s1["fills_planned"] == s2["fills_planned"] == 2
    assert {k: v for k, v in s1.items() if k != "plans_shared"} == {
        k: v for k, v in s2.items() if k != "plans_shared"
    }


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
