"""momwire#2407: `feed_break` at every point port, not only at a source.

On the centre-addressed paths (the NEC-2 portal, the NEC-4.2 slot, the
`BSplineSolver` API) a lumped load (LD 0, 1, 4), a TL end and an NT end are
point ports of the solve: 0 V entries of ``feeds``, delta gaps whose voltage
jump makes the charge jump as a source's does. `feed_break` breaks bs2's
spline at each of them (Steve, 2026-12-19: "extend it to loads, TLs, and
network ends").

What the measurement behind it found (scratch/2407-sites/PLAN.md):

- the break moves only each port's own gap susceptance, Im Y_ii of the
  short-circuit Y: Re Y and Y_ij (i != j) are the same with it on or off
  (to ~1e-4 at the coarsest rung, ~1e-8 in the limit). So it matters where
  the site's impedance is high (a trap, a TL or NT end at a current
  minimum, a full-wave or off-centre feed) and is negligible at a 50 ohm
  load or a TL end on a low-impedance point;
- the cut spelling is the hand cut: the wire split at the site into two
  wires with a node-gap port there, to 1e-13;
- a load SPREAD over segments (an LD over a range, one equal lumped load per
  segment) gains nothing and triples the unknowns, so it is not cut; the
  front end says which ports those are (`feed_loads`);
- a port's NEIGHBOURS do not decide its cut: a second port on the next
  segment, a 0 V one above all, leaves the first one's answer alone
  (`test_feed_break_neighbour_2407.py`);
- a distributed load (LD 2 / LD 3 / LD 5, `distributed_rlc`) is a material
  in the fill, never a port, so it is never cut.

The reference in the "closer" tests is the UNCUT spelling's own fine rung
(x27), which favours the uncut answer: the cut one beats it at x1 anyway.
Zin is compared, not G: G is the same either way, and Zin carries the gap
susceptance, which drifts as the mesh refines in both spellings.
"""

import math

import numpy as np
import pytest

from momwire import BSplineSolver

C0 = 299792458.0
A = 1e-3

pytestmark = pytest.mark.reach(9)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


def _y(wires, npe, feeds, f, on, **kw):
    s = BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=C0 / f,
        wire_radius=A,
        feed_break=on,
        **kw,
    )
    return np.asarray(s.compute_port_solution().y, dtype=complex)


def _zin(Y, Ynet):
    """Port 0 driven at 1 V, the rest closed by the passive network Ynet."""
    T = Y + Ynet
    V = np.zeros(T.shape[0], dtype=complex)
    V[0] = 1.0
    V[1:] = np.linalg.solve(T[1:, 1:], -T[1:, 0])
    return 1.0 / (T[0] @ V)


def _rel(a, b):
    return abs(a - b) / abs(b)


# A 10 m dipole at 14.2 MHz fed at its centre, a parallel trap (1 uH,
# resonant at 21.2 MHz, 20 kohm) at the centre of segment 3 of 11.
F14 = 14.2e6
W = 2 * math.pi * F14
_C_TRAP = 1.0 / ((2 * math.pi * 21.2e6) ** 2 * 1e-6)
Z_TRAP = 1.0 / (1 / 2e4 + 1 / (1j * W * 1e-6) + 1j * W * _C_TRAP)


def _trap(m, on):
    n = 11 * m
    Y = _y(
        [np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        [[n]],
        [(0, 5.0, 1.0 + 0j), (0, 2.5 * 10.0 / 11, 0j)],
        F14,
        on,
    )
    Yn = np.zeros_like(Y)
    Yn[1, 1] = 1 / Z_TRAP
    return _zin(Y, Yn)


# A 5.2 m half-wave (fed) beside a 10.4 m full-wave at 28 MHz, 2 m apart,
# the full-wave driven at its centre (~3 kohm) through a TL or an NT.
F28 = 28e6
_B28 = 2 * math.pi * F28 / C0 * 3.0
Y_TL = (1 / 450.0) * np.array(
    [
        [-1j / math.tan(_B28), 1j / math.sin(_B28)],
        [1j / math.sin(_B28), -1j / math.tan(_B28)],
    ]
)
_YS, _YH = 1 / (1j * 800.0), 1j * 5e-4
Y_NT = np.array([[_YS + _YH, -_YS], [-_YS, _YS + _YH]])


def _pair(m, on, ynet):
    n = 11 * m
    Y = _y(
        [
            np.array([(0.0, -2.6, 0.0), (0.0, 2.6, 0.0)]),
            np.array([(2.0, -5.2, 0.0), (2.0, 5.2, 0.0)]),
        ],
        [[n], [n]],
        [(0, 2.6, 1.0 + 0j), (1, 5.2, 0j)],
        F28,
        on,
    )
    return _zin(Y, ynet)


SITES = {
    "trap": _trap,
    "tl_end": lambda m, on: _pair(m, on, Y_TL),
    "nt_port": lambda m, on: _pair(m, on, Y_NT),
}


@pytest.mark.parametrize("kind", sorted(SITES))
def test_cut_is_nearer_the_fine_answer_than_uncut_at_x1(kind):
    """Measured (x1 error against the uncut x27): trap 2.4e-2 uncut, 1.2e-2
    cut; TL end 2.2e-1 and 1.3e-2; NT port 1.2e-1 and 1.7e-2."""
    z = SITES[kind]
    ref = z(27, False)
    assert _rel(z(1, True), ref) < 0.6 * _rel(z(1, False), ref)


def test_the_break_moves_only_the_ports_own_susceptance():
    """Re Y and the transfer admittance are the same either way; only
    Im Y_ii moves (the gap's charge)."""
    args = (
        [np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        [[33]],
        [(0, 5.0, 1.0 + 0j), (0, 2.5 * 10.0 / 11, 0j)],
        F14,
    )
    off, on = _y(*args, False), _y(*args, True)
    assert np.max(np.abs(on.real - off.real)) < 1e-3 * np.max(np.abs(off.real))
    assert _rel(on[0, 1], off[0, 1]) < 1e-3
    assert abs(on[1, 1].imag - off[1, 1].imag) > 1e-2 * abs(off[1, 1].imag)


def test_a_load_site_is_the_hand_cut():
    """The trap's site cut by hand (two wires meeting at it, the site a
    node-gap port) is the one wire with `feed_break`, to 1e-12."""
    n, h = 11, 10.0 / 11
    ys = -5.0 + 2.5 * h
    one = _y(
        [np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        [[n]],
        [(0, 5.0, 1.0 + 0j), (0, 2.5 * h, 0j)],
        F14,
        True,
    )
    cut = _y(
        [
            np.array([(0.0, -5.0, 0.0), (0.0, ys - h / 2, 0.0), (0.0, ys, 0.0)]),
            np.array([(0.0, ys, 0.0), (0.0, ys + h / 2, 0.0), (0.0, 5.0, 0.0)]),
        ],
        [[2, 1], [1, 8]],
        [(1, -ys, 1.0 + 0j)],
        F14,
        True,
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 0j)],
    )
    zo = _zin(one, np.diag([0, 1 / Z_TRAP]))
    zc = _zin(cut, np.diag([0, 1 / Z_TRAP]))
    assert _rel(zo, zc) <= 1e-12


def test_a_spread_load_is_not_cut_and_the_feed_inside_it_is():
    """An LD over every segment (one equal lumped load per segment), named by
    `feed_loads`: only the fed segment is cut."""
    n = 11
    feeds = [(0, 5.0, 1.0 + 0j)] + [
        (0, (k - 0.5) * 10.0 / n, 0j) for k in range(1, n + 1) if k != 6
    ]
    s = BSplineSolver(
        wires=[np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        n_per_edge_per_wire=[[n]],
        feeds=feeds,
        feed_loads=[(0, False)] + [(0, True)] * (n - 1),
        wavelength=C0 / F14,
        wire_radius=A,
        feed_break=True,
    )
    assert s._feed_refine_sites() == {0: (5,)}


def test_ports_are_cut_whatever_their_spacing():
    def solver(arcs):
        return BSplineSolver(
            wires=[np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
            n_per_edge_per_wire=[[11]],
            feeds=[(0, a, 1.0 + 0j) for a in arcs],
            wavelength=C0 / F14,
            wire_radius=A,
            feed_break=True,
        )

    h = 10.0 / 11
    assert solver([5.5 * h, 4.5 * h])._feed_refine_sites() == {0: (4, 5)}
    assert solver([5.5 * h, 3.5 * h])._feed_refine_sites() == {0: (3, 5)}


def test_an_off_centre_fed_dipole_takes_no_image():
    """An OCF dipole (fed at a third of its length) with an off-centre trap:
    one straight wire, C2v about its middle, but its half turn carries it
    only onto itself, so no image is broken (momwire#2407,
    `_congruent_elements.symmetry_actions`): the feed's and the trap's
    sites alone, no unfed break at their mirror sites."""
    h = 10.0 / 21
    s = BSplineSolver(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=[[21]],
        feeds=[(0, 6.5 * h, 1.0 + 0j), (0, 12.5 * h, 0j)],
        wavelength=C0 / F14,
        wire_radius=A,
        feed_break=True,
    )
    assert s._feed_refine_sites() == {0: (6, 12)}
    assert s._feed_break_siblings == ()


def test_a_distributed_load_is_not_cut():
    """LD 2's per-metre R is a material: only the source is a port."""
    from momwire._wire_loading import DistributedRLC

    s = BSplineSolver(
        wires=[np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        n_per_edge_per_wire=[[11]],
        feeds=[(0, 5.0, 1.0 + 0j)],
        wavelength=C0 / F14,
        wire_radius=A,
        feed_break=True,
        distributed_rlc=DistributedRLC("series", r=10.0, l=0.0, c=0.0),
    )
    assert s._feed_refine_sites() == {0: (5,)}


def test_no_interior_port_is_bit_identical_on_or_off():
    """Two wires driven by a node gap where they meet: no interior port, so
    the break has nowhere to act."""
    args = dict(
        wires=[
            np.array([(0.0, -5.0, 0.0), (0.0, 0.0, 0.0)]),
            np.array([(0.0, 0.0, 0.0), (0.0, 5.0, 0.0)]),
        ],
        n_per_edge_per_wire=[[5], [5]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1.0 + 0j)],
        wavelength=C0 / F14,
        wire_radius=A,
    )
    on = BSplineSolver(feed_break=True, **args).compute_y_matrix()
    off = BSplineSolver(feed_break=False, **args).compute_y_matrix()
    assert np.array_equal(np.asarray(on), np.asarray(off))


_LD_RANGE_DECK = (
    "CM momwire#2407 invented dipole, LD 0 over segments 3 to 9, the fed 6 in it\n"
    "CE\nGW 1,11,0.,-5.,10.,0.,5.,10.,.001\nGE 0,-1\n"
    "LD 0,1,3,9,9.,0.,0.\nFR 0,1,0,0,14.2\nGN -1\nEX 0,1,6,0,1.,0.\nXQ 0\nEN\n"
)


def test_an_ld_range_in_a_deck_is_not_cut(monkeypatch):
    """The deck front end expands the range into seven equal point loads and
    says so: the fed segment alone is cut."""
    from momwire import deck

    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "1")
    b = deck.build_solver(deck.parse(_LD_RANGE_DECK), basis="bs2")
    assert b.solver._feed_loads.count((0, True)) == 6
    s = b.solver
    sites = s._feed_break_sites(s._build_geometry())
    assert sum(len(v) for v in sites.values()) == 1


# The coordinator's high-impedance feeds (0.108.0, Haswell): a 10.4 m dipole,
# a = 1 mm, free space; even counts, so both feeds sit on a knot.
@pytest.mark.parametrize(
    ("f", "frac"),
    [(28e6, 0.5), (14e6, 0.1)],
    ids=["full_wave_centre_28MHz", "ten_percent_14MHz"],
)
def test_a_high_impedance_feed_is_nearer_the_fine_answer_cut(f, frac):
    """28 MHz centre: uncut 3076+j1958 at 10 segments (X's sign wrong),
    4250-j547 at 30; cut 3165-j1912, 3085-j1952; the uncut ladder reaches
    3285-j1846 at 270 and the cut one 2968-j2005 (each still drifting with
    the gap susceptance, which has no limit). 14 MHz, 10 % from an end:
    uncut 597.6-j153.2, 591.1-j176.0; cut 578.8-j196.3, 578.8-j194.0;
    uncut at 270, 582.4-j188.4. G is the same either way (2e-7 from 90
    segments), so it cannot tell them apart."""

    def z(n, on):
        Y = _y(
            [np.array([(0.0, -5.2, 10.0), (0.0, 5.2, 10.0)])],
            [[n]],
            [(0, frac * 10.4, 1.0 + 0j)],
            f,
            on,
        )
        return 1.0 / Y[0, 0]

    ref = z(270, False)
    for n in (10, 30):
        assert _rel(z(n, True), ref) < 0.6 * _rel(z(n, False), ref), n


# ---- the guard (momwire#2407) ---------------------------------------------------


def _dipole(n, a, **kw):
    return BSplineSolver(
        wires=[np.array([(0.0, -0.25, 0.0), (0.0, 0.25, 0.0)])],
        n_per_edge_per_wire=[[n]],
        feeds=[(0, 0.25, 1.0 + 0j)],
        wavelength=1.0,
        wire_radius=a,
        **kw,
    )


def test_the_guard_declines_a_break_between_short_segments():
    """A 0.5 m dipole at 300 MHz, a = 0.5 mm: at 297 segments the halved
    segment would be 0.84 mm, 1.68 radii, under the threshold (4): solved
    as off. At 99 segments (5.05 radii) it breaks."""
    from momwire.bspline import FEED_BREAK_MIN_H_OVER_A, FeedBreakDeclined

    assert FEED_BREAK_MIN_H_OVER_A == 4.0
    with pytest.warns(FeedBreakDeclined, match="radii long"):
        z_asked = _dipole(297, 5e-4, feed_break=True).compute_y_matrix()
    off = _dipole(297, 5e-4, feed_break=False).compute_y_matrix()
    assert np.array_equal(np.asarray(z_asked), np.asarray(off))
    assert _dipole(99, 5e-4, feed_break=True)._feed_refine_sites() == {0: (49,)}


def test_on_by_default_a_decline_is_silent(recwarn, monkeypatch):
    """Were the feature on by default (its promotion, which waits on the
    routes that refuse it), a guarded or misplaced port would be the rule,
    not news: only an explicit request warns. The registry is patched here
    to hold that path before the promotion: default on AND reach at the
    deepest level, since a default-on feature is off outside its reach
    (macOS is level 5, Linux sse2 level 2, both past today's reach 1)."""
    import dataclasses

    from momwire import _features
    from momwire.bspline import FeedBreakDeclined

    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)
    fb = _features.FEATURES["feed_break"]
    monkeypatch.setitem(
        _features.FEATURES,
        "feed_break",
        dataclasses.replace(fb, default=True, reach=_features.DEEPEST),
    )
    assert _dipole(99, 5e-4)._feed_refine_sites() == {0: (49,)}, "default not on"
    _dipole(297, 5e-4).compute_y_matrix()
    s = BSplineSolver(
        wires=[np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
        n_per_edge_per_wire=[[21]],
        feeds=[(0, 5.1, 1.0 + 0j)],
        wavelength=C0 / F14,
        wire_radius=A,
    )
    s.compute_y_matrix()
    assert not [w for w in recwarn if issubclass(w.category, FeedBreakDeclined)]


def test_the_guard_reads_the_solved_segments_at_a_knot_port():
    """A knot port is not halved: its two neighbours must each be 4 radii."""
    from momwire.bspline import FeedBreakDeclined

    # 20 segments of 25 mm on a 0.5 m dipole: 5 radii at a = 5 mm keeps
    # it, 4.17 at 6 mm keeps it, 3.85 at 6.5 mm declines it.
    assert _dipole(20, 5e-3, feed_break=True)._feed_refine_sites() == {}
    s = _dipole(20, 6e-3, feed_break=True)
    s._feed_refine_sites()
    assert s._feed_break_ports == frozenset({0})
    with pytest.warns(FeedBreakDeclined, match="radii long"):
        s = _dipole(20, 6.5e-3, feed_break=True)
        s._feed_refine_sites()
    assert s._feed_break_ports == frozenset()
