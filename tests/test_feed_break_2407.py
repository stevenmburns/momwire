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
multiplicity d: the two-wire spelling's basis on the one wire. Off is the
flag-off route, bit for bit.
"""

import warnings

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire.bspline import FeedBreakDeclined

L = 5.0
WL = 299.792458 / 14.0
A = 5e-4
P0, PC, P1 = (0.0, -L, 10.0), (0.0, 0.0, 10.0), (0.0, L, 10.0)
# The flag-off answer of the one-wire dipole at 10 segments a half, measured
# on main at 8ce19f7e before this feature (Rocketlake, avx2).
OFF_10 = 64.08780480110943 - 64.32553153543459j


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


def test_a_feed_off_the_knots_declines_with_a_warning():
    """An odd count puts the centre feed mid-segment: solved as off."""
    with pytest.warns(FeedBreakDeclined):
        z_on = _z(_one(21, feed_break=True))
    assert z_on == _z(_one(21))


def test_degree_one_is_unchanged():
    assert _z(_one(20, degree=1, feed_break=True)) == _z(_one(20, degree=1))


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


def test_port_sites_refuses_by_name():
    with pytest.raises(ValueError, match="feed_break"):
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
