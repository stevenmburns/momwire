"""momwire#2407: `feed_break`, a C0 break in bs2's basis at a point feed.

bs2's degree-2 spline is C1 along a wire, so a delta gap inside one wire
holds dI/ds continuous across the gap: on a symmetric dipole the charge at
the feed is zero, where a real gap carries a charge of each sign. The same
dipole spelled as two wires meeting at the feed, driven by a node gap (the
NEC-5 knot feed's spelling), has a C0 node and lets the charge jump; its R
lands on licensed NEC-5's Richardson limit by 10 segments a half, where the
one-wire spelling is still 0.5 ohm off and converging at order ~0.8
(docs/2026-12-17-bs2-feed-break-2407.md).

With `feed_break` on, a point feed on an interior knot gets that knot at
multiplicity d: the two-wire spelling's basis on the one wire. A point feed
at a segment centre, where bs2 (and every NEC-2/4 deck) feeds natively, has
that segment solved as two halves with the break between them. Off is the
flag-off route, bit for bit.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire.bspline import FeedBreakDeclined

L = 5.0
WL = 299.792458 / 14.0
A = 5e-4
P0, PC, P1 = (0.0, -L, 10.0), (0.0, 0.0, 10.0), (0.0, L, 10.0)
# The flag-off answer of the one-wire dipole at 10 segments a half, measured
# on main at 8ce19f7e before this feature (Rocketlake, avx2), and re-measured
# when momwire#2471 put the same-edge k^2 term in closed form: 1.0e-5 relative
# from 64.08780480110943 - 64.32553153543459j, and 1.9e-10 from its own
# same-edge order 16.
OFF_10 = 64.08784096910345 - 64.32461456102132j


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


def _z(s):
    return 1.0 / complex(np.asarray(s.compute_y_matrix()).ravel()[0])


def _one(nseg, arc=L, degree=2, **kw):
    return BSplineSolver(
        wires=[np.array([P0, P1])],
        n_per_edge_per_wire=[[nseg]],
        feeds=[(0, arc, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        degree=degree,
        **kw,
    )


def _split(n, degree=2, **kw):
    return BSplineSolver(
        wires=[np.array([P0, PC]), np.array([PC, P1])],
        n_per_edge_per_wire=[[n], [n]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        degree=degree,
        **kw,
    )


def _rel(a, b):
    return abs(a - b) / abs(b)


def test_the_issue_reproducer_off_differs_and_on_is_the_split():
    """The issue's dipole at 10 segments a half: off, the one wire and the
    split differ by 6e-3; on, they are one discretisation."""
    z_split = _z(_split(10))
    assert _rel(_z(_one(20)), z_split) > 1e-3
    assert _rel(_z(_one(20, feed_break=True)), z_split) <= 1e-9


@pytest.mark.parametrize("n", [5, 20])
def test_on_matches_the_split_at_other_meshes(n):
    assert _rel(_z(_one(2 * n, feed_break=True)), _z(_split(n))) <= 1e-9


def test_off_is_unchanged():
    z_default = _z(_one(20))
    assert z_default == _z(_one(20, feed_break=False))
    assert _rel(z_default, OFF_10) <= 1e-12


def test_the_variable_turns_it_on_and_the_keyword_wins(monkeypatch):
    z_on = _z(_one(20, feed_break=True))
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "1")
    assert _z(_one(20)) == z_on
    off_kw = _z(_one(20, feed_break=False))
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK")
    assert off_kw == _z(_one(20))


def test_impedance_and_y_agree_on():
    s = _one(20, feed_break=True)
    z, _ = s.compute_impedance()
    assert _rel(complex(np.atleast_1d(z)[0]), _z(_one(20, feed_break=True))) < 1e-12


def test_the_current_at_the_feed_is_the_splits_and_the_slope_jumps():
    s_on = _one(20, feed_break=True)
    c = np.asarray(s_on.compute_port_solution().coeffs)[:, 0]
    h = L / 10
    i_on = s_on.currents_at_knots(c)[0]
    dI = s_on.current_slopes(c, [np.array([L - 0.25 * h, L + 0.25 * h])])[0]
    sp = _split(10)
    cs = np.asarray(sp.compute_port_solution().coeffs)[:, 0]
    i_sp = sp.currents_at_knots(cs)
    # The split's current runs from the node into wire 0, against its
    # direction: its knot currents are the negated one-wire ones.
    i_split = -np.concatenate([i_sp[0], i_sp[1][1:]])
    assert np.max(np.abs(i_on - i_split)) <= 1e-9 * np.max(np.abs(i_split))
    # The charge jumps sign across the gap; off it would be held near zero.
    assert abs(dI[0] + dI[1]) < 1e-6 * abs(dI[0])
    assert abs(dI[0].imag) > 1e-4


def _half_split(n):
    """The fair two-wire spelling of an odd (2n+1) one-wire mesh fed at its
    middle segment's centre: n segments of h on each wire, then a half
    segment at the feed end, the two wires meeting at the feed."""
    h = 2 * L / (2 * n + 1)
    return BSplineSolver(
        wires=[
            np.array([P0, (0.0, -h / 2, 10.0), PC]),
            np.array([PC, (0.0, h / 2, 10.0), P1]),
        ],
        n_per_edge_per_wire=[[n, 1], [1, n]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )


@pytest.mark.parametrize("n", [5, 10])
def test_a_segment_centre_feed_is_halved_and_matches_the_half_segment_split(n):
    """An odd count puts the centre feed at a segment centre, where bs2
    feeds natively: on, that segment is solved as two halves with the break
    between them, which is the two-wire spelling with a half segment at each
    feed end."""
    z_on = _z(_one(2 * n + 1, feed_break=True))
    assert _rel(z_on, _z(_half_split(n))) <= 1e-9
    assert _rel(z_on, _z(_one(2 * n + 1))) > 1e-3


def test_a_halved_segment_reads_back_on_the_callers_mesh():
    """The readouts answer on the caller's 21 segments: 22 knots, the
    current at the feed equal to the input current (momwire#2240's rule for
    a fed row), and the slope there the mean of its two sides."""
    s = _one(21, feed_break=True)
    ps = s.compute_port_solution()
    c = np.asarray(ps.coeffs)[:, 0]
    y = complex(np.asarray(ps.y).ravel()[0])
    assert s.currents_at_knots(c)[0].shape == (22,)
    assert s.current_slopes(c)[0].shape == (22,)
    i_feed = complex(s.currents_at_knots(c, [np.array([L])])[0][0])
    assert abs(i_feed - y) <= 1e-12 * abs(y)
    slope = complex(s.current_slopes(c, [np.array([L])])[0][0])
    side = complex(s.current_slopes(c, [np.array([L + 1e-3])])[0][0])
    assert abs(slope) < 1e-9 * abs(side)
    pl = s.feed_placements()[0]
    assert pl.wire == 0 and abs(pl.placed - L) < 1e-12


def test_a_feed_neither_on_a_knot_nor_a_centre_declines_with_a_warning():
    with pytest.warns(FeedBreakDeclined):
        z_on = _z(_one(21, arc=L + 0.1, feed_break=True))
    assert z_on == _z(_one(21, arc=L + 0.1))


def test_degree_one_is_unchanged():
    assert _z(_one(20, degree=1, feed_break=True)) == _z(_one(20, degree=1))


@pytest.mark.parametrize("context", ["python", "dropin"])
def test_degree_one_does_not_stamp_line_2(monkeypatch, context):
    """bs1 honours the variable (its family is bspline's) and its answer is
    the off answer bit for bit, so line 2 names nothing tried there: the
    feature is inert on it (`Feature.inert`). bs2 still names it, and sg
    never did: `feed_break` is the bspline family's alone (`solvers`), and
    sg is the sinusoidal-Galerkin family."""
    from momwire import _features
    from momwire.dropin.nec5 import _printout

    with _features.context_scope(context):
        bare = {b: _printout.engine_stamp(b) for b in ("bs1", "bs2", "sg")}
        monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "1")
        assert _printout.engine_stamp("bs1") == bare["bs1"]
        assert _features.stamped(solver="bspline", basis="bs1") == []
        assert "+feed_break" in _printout.engine_stamp("bs2")
        assert _printout.engine_stamp("sg") == bare["sg"]
    assert _features.FEATURES["feed_break"].solvers == ("bspline",)
    assert _features.basis_solver("sg") == "sinusoidal_galerkin"
    assert _features.basis_solver("bs1") == "bspline"


def test_an_off_centre_knot_feed():
    """A feed at L/4 on a knot: the break follows the feed, not the middle."""
    arc = 2.0 * L / 4.0
    on = _z(_one(20, arc=arc, feed_break=True))
    split = BSplineSolver(
        wires=[
            np.array([P0, (0.0, -L / 2, 10.0)]),
            np.array([(0.0, -L / 2, 10.0), P1]),
        ],
        n_per_edge_per_wire=[[5], [15]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )
    assert _rel(on, _z(split)) <= 1e-9


def test_a_bent_wire_fed_at_its_corner():
    """An inverted V at 90 degrees as one polyline fed at the apex."""
    e0, ap, e1 = (0.0, -3.5, 6.5), (0.0, 0.0, 10.0), (0.0, 3.5, 6.5)
    arm = float(np.hypot(3.5, 3.5))
    one = BSplineSolver(
        wires=[np.array([e0, ap, e1])],
        n_per_edge_per_wire=[[10, 10]],
        feeds=[(0, arm, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        feed_break=True,
    )
    split = BSplineSolver(
        wires=[np.array([e0, ap]), np.array([ap, e1])],
        n_per_edge_per_wire=[[10], [10]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )
    assert _rel(_z(one), _z(split)) <= 1e-9


def test_over_a_perfect_ground():
    kw = dict(ground_z=0.0)
    assert _rel(_z(_one(20, feed_break=True, **kw)), _z(_split(10, **kw))) <= 1e-9


def test_with_pair_reuse():
    z_on = _z(_one(40, feed_break=True))
    assert _rel(_z(_one(40, feed_break=True, pair_reuse=True)), z_on) <= 1e-9


def test_port_sites_is_served_on_the_broken_basis_and_says_so():
    """momwire#2407 step 2: no longer refused; the moving port carries no
    break of its own (tests/test_feed_break_routes_2407.py holds the
    answers)."""
    with pytest.warns(FeedBreakDeclined, match="no break of its own"):
        _one(20, feed_break=True).port_sites(0)


def test_two_feeds_on_one_wire():
    """Two knot feeds on one wire each break; a two-port Y stays symmetric."""
    s = BSplineSolver(
        wires=[np.array([P0, P1])],
        n_per_edge_per_wire=[[20]],
        feeds=[(0, 3.0, 1.0 + 0j), (0, 7.0, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        feed_break=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", FeedBreakDeclined)
        y = np.asarray(s.compute_y_matrix())
    assert y.shape == (2, 2)
    assert abs(y[0, 1] - y[1, 0]) <= 1e-12 * abs(y[0, 1])


_ODD_DECK = (
    "CM momwire#2407 invented 10 m dipole, 21 segments, fed at the centre\n"
    "CE\nGW 1,21,0.,-5.,10.,0.,5.,10.,.0005\nGE 0,-1\nFR 0,1,0,0,14.\n"
    "GN -1\nEX 0,1,11,0,1.,0.\nXQ 0\nEN\n"
)
_FLOAT = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")


def _printout_rows(text):
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    f = next(
        _FLOAT.findall(lines[j])
        for j in range(i + 1, i + 8)
        if len(_FLOAT.findall(lines[j])) >= 6
    )
    k = next(k for k, ln in enumerate(lines) if "CURRENTS AND LOCATION" in ln)
    rows = [
        ln.split()
        for ln in lines[k + 1 : k + 60]
        if len(ln.split()) >= 9 and ln.split()[0].isdigit() and ln.split()[1].isdigit()
    ]
    return (f[2], f[3]), rows


def test_a_nec4_printout_keeps_the_decks_segments_and_its_fed_row(monkeypatch):
    """A NEC-4.2-dialect deck feeds segment 11's centre: on, the printout
    still has 21 current rows, and the fed row is the input current
    (momwire#2240's rule), while the solve under it halved segment 11."""
    from momwire.dropin.nec5 import _shell

    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)
    off = _shell.render(_ODD_DECK, basis="bs2", dialect="nec4")
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "1")
    on = _shell.render(_ODD_DECK, basis="bs2", dialect="nec4")
    assert "+feed_break" in on.splitlines()[1]
    i_off, rows_off = _printout_rows(off)
    i_on, rows_on = _printout_rows(on)
    assert len(rows_on) == len(rows_off) == 21
    fed = complex(float(rows_on[10][6]), float(rows_on[10][7]))
    i_in = complex(float(i_on[0]), float(i_on[1]))
    assert abs(fed - i_in) <= 1e-4 * abs(i_in)  # the row prints five figures
    assert abs(i_in - complex(float(i_off[0]), float(i_off[1]))) > 1e-3 * abs(i_in)


# ---- reach 9 (2026-12-21, Steve: promote everywhere) ---------------------------
#
# Line 2 names `+feed_break` with no "uncertified on this platform" at every
# level bs2 runs on: the Python routes and drop-ins (levels 1 to 5, each
# configuration below as `current_level` places it) and the nec5-bs2 and
# nec42-bs2 executables (6 to 9). The executables' own line 2 is held where
# the standalone jobs build them (tests/test_standalone_nopython.py,
# tests/test_standalone_nec42.py).

_PY_LEVELS = [
    ("python", "linux", "avx2", "ak-linux-avx2"),
    ("python", "linux", "sse2", "ak-linux-sse2"),
    ("python", "linux", None, "ak-linux-sse2"),
    ("python", "win32", "avx2", "ak-windows"),
    ("python", "win32", "sse2", "ak-windows"),
    ("dropin", "linux", "avx2", "dropin-linux-windows"),
    ("dropin", "win32", "sse2", "dropin-linux-windows"),
    ("python", "darwin", "neon", "macos"),
    ("dropin", "darwin", "neon", "macos"),
]


def _only_feed_break(monkeypatch):
    from momwire import _features as F

    for f in F.FEATURES.values():
        monkeypatch.delenv(f.env, raising=False)
        for alias in f.aliases:
            monkeypatch.delenv(alias, raising=False)
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "1")
    return F


@pytest.mark.parametrize(
    ("context", "platform", "variant", "level_id"),
    _PY_LEVELS,
    ids=[f"{c}-{p}-{v}" for c, p, v, _ in _PY_LEVELS],
)
def test_line_2_is_certified_on_every_python_and_dropin_level(
    context, platform, variant, level_id, monkeypatch
):
    F = _only_feed_break(monkeypatch)
    monkeypatch.setattr(F.sys, "platform", platform)
    monkeypatch.setattr(F, "_loaded_variant", lambda: variant)
    level = F.current_level(context)
    assert level == F._level(level_id) <= F.FEATURES["feed_break"].reach
    assert F.stamp(context, solver=F.basis_solver("bs2")) == "+feed_break"
    # razor2p does not honour it: line 2 names nothing there
    assert F.stamp(context, solver=F.basis_solver("razor2p")) == ""


_EXE_LEVELS = [
    ("nec5-bs2", "win32", None, "exe-nec5-bs2-razor2p-windows"),
    ("nec5-bs2", "win32", "mingw", "exe-nec5-bs2-razor2p-windows-mingw"),
    ("nec5-bs2", "linux", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec5-bs2", "darwin", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec42-bs2", "linux", None, "exe-nec42-bs2"),
]


@pytest.mark.parametrize(
    ("basis", "platform", "toolchain", "level_id"),
    _EXE_LEVELS,
    ids=[f"{b}-{p}-{t or 'default'}" for b, p, t, _ in _EXE_LEVELS],
)
def test_the_bs2_executables_levels_are_certified(basis, platform, toolchain, level_id):
    from momwire import _features as F

    kw = dict(basis=basis, platform=platform, toolchain=toolchain)
    assert F.current_level("exe", **kw) == F._level(level_id)
    assert F.certified("feed_break", "exe", **kw)


def test_the_reach_stops_short_of_the_sinusoidal_executables():
    from momwire import _features as F

    assert F.FEATURES["feed_break"].reach == F._level("exe-nec42-bs2")
    for basis in ("nec42-sinusoidal", "nec2c-sinusoidal"):
        assert not F.certified("feed_break", "exe", basis=basis, platform="linux")


def test_the_dropin_entry_names_it_certified(monkeypatch):
    """The real drop-in route (context "dropin", level 4 on Linux): on the
    NEC-4.2 slot, where the break acts, line 2 ends `+feed_break`, with no
    "uncertified" note. On the NEC-5 slot the seam already cuts the knot
    feed into a node gap, so the break acts nowhere and line 2 names
    nothing (momwire#2407: named only where it acts)."""
    from momwire.dropin.nec5 import _shell

    _only_feed_break(monkeypatch)
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    deck = (
        Path(__file__).resolve().parent
        / "data"
        / "feed_break_2407"
        / "dipole_odd21.nec"
    ).read_text(encoding="latin-1")
    line2 = _shell.render(deck, basis="bs2", dialect="nec4").split("\n")[1]
    assert line2.endswith(" +feed_break"), line2
    line2 = _shell.render(deck, basis="bs2").split("\n")[1]
    assert "feed_break" not in line2, line2
