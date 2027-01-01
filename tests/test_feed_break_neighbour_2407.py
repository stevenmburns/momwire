"""momwire#2407: a port's neighbours do not decide whether `feed_break` breaks
it.

Until 2027-01 a port within one segment of another on its wire was left
smooth, whatever either one was. So a second port on the next segment, even a
0 V source, which is electrically nothing, took the break from the first and
moved its answer: 4842 - 341j to 4430 + 1390j ohm on the full-wave dipole
here, where the broken answer is 1 to 4 % from a 27 times finer mesh (the
unbroken and the broken one) and the smooth one 36 to 40 %. The rule was there for one case, a load spread over a run of
segments, and it is now about that case alone: a port that is only a load,
with an equal load within one segment (`feed_loads`, which the deck front
ends pass), is left smooth, and every other port is broken.

Adding a port then never removes a break. It does add its own, which enlarges
the basis there and moves the feed by 2e-4 from the next segment and 1e-5 from
two away on this dipole, far inside the mesh's own error: a discretisation
change, not a zero. Two ports kept on ADJACENT segments as the mesh refines
keep about that move (1.4e-4 at 63 and at 189 segments), as everything about
the pair but the logarithm of the segment length scales with them. It cannot be zero while a port is broken by what it is and not by its
voltage, and the voltage cannot decide: a load is a 0 V port too, and the
short-circuit Y would depend on its own drive.

Alternatives and ladders: scratch/2407-neighbour/NOTES.md. Decks invented.
"""

import numpy as np
import pytest

from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire import deck

C0 = 299792458.0
ENV = "MOMWIRE_X_FEED_BREAK"
pytestmark = pytest.mark.reach(9)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _dipole(ports, n=21, f=28.2e6, cls=BSplineSolver, on=True, z=0.0, m=1, **kw):
    """A 10 m dipole of 0.5 mm wire, full wave at 28.2 MHz, with a port at
    the centre of each x1 segment in `ports` (the first at 1 V)."""
    return cls(
        wires=[np.array([(0.0, -5.0, z), (0.0, 5.0, z)])],
        n_per_edge_per_wire=[[n * m]],
        feeds=[(0, (s + 0.5) * 10.0 / n, 1.0 * (i == 0)) for i, s in enumerate(ports)],
        wavelength=C0 / f,
        wire_radius=5e-4,
        feed_break=on,
        **kw,
    )


def _y(s):
    return np.asarray(s.compute_y_matrix(), dtype=complex)


def _breaks(s):
    sites = s._feed_break_sites(s._build_geometry())
    return sum(len(v) for v in sites.values())


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize(
    "extra", [(11,), (9,), (9, 11), (11, 12), (8, 9, 11, 12, 13)], ids=str
)
def test_zero_volt_neighbours_do_not_move_the_feed(extra):
    """Measured: 2.1e-4 for one neighbour, 4.3e-4 for two; 4e-1 before."""
    alone = 1 / _y(_dipole((10,)))[0, 0]
    s = _dipole((10, *extra))
    assert _breaks(s) == 1 + len(extra)
    assert _rel(1 / _y(s)[0, 0], alone) < 1e-3


def test_the_neighbours_move_is_bounded_and_falls_with_distance():
    """Next segment, at 21, 63 and 189 segments: 2.1e-4, 1.4e-4, 1.5e-4; two
    away at 21: 1.3e-5; the same PLACE as the next one at 63 (three away):
    under 1e-5."""

    def move(n, d):
        c = n // 2
        alone = 1 / _y(_dipole((c,), n=n))[0, 0]
        return _rel(1 / _y(_dipole((c, c + d), n=n))[0, 0], alone)

    assert max(move(n, 1) for n in (21, 63, 189)) < 3e-4
    assert move(21, 2) < 3e-5
    assert move(63, 3) < 1e-5


def test_knot_ports_on_adjacent_knots_are_both_broken():
    def knots(ks):
        return BSplineSolver(
            wires=[np.array([(0.0, -5.0, 0.0), (0.0, 5.0, 0.0)])],
            n_per_edge_per_wire=[[20]],
            feeds=[(0, k * 0.5, 1.0 * (i == 0)) for i, k in enumerate(ks)],
            wavelength=C0 / 28.2e6,
            wire_radius=5e-4,
            feed_break=True,
        )

    two = knots((10, 11))
    assert _breaks(two) == 2
    alone = 1 / _y(knots((10,)))[0, 0]
    assert _rel(1 / _y(two)[0, 0], alone) < 2e-3


@pytest.mark.parametrize("z1", [0.0, 50.0, 1000 + 2000j], ids=str)
def test_the_answer_is_near_its_refined_mesh(z1):
    """Port 2, on the next segment, closed by z1, at x1 against the UNBROKEN
    x27 mesh, which favours the smooth answer: within 2 %, where leaving both
    smooth, as the rule on main did, was 17 to 36 % off."""

    def zin(m, on):
        Y = _y(_dipole((10, 11), m=m, on=on))
        return 1 / (Y[0, 0] - Y[0, 1] * z1 / (1 + Y[1, 1] * z1) * Y[1, 0])

    ref = zin(27, False)
    assert _rel(zin(1, True), ref) < 0.02
    assert _rel(zin(1, False), ref) > 0.1


# ---- the spread load, which stays smooth ------------------------------------


def _sites(monkeypatch, cards, n=21):
    monkeypatch.setenv(ENV, "1")
    text = (
        f"CM momwire#2407 invented\nCE\nGW 1,{n},0.,-5.,10.,0.,5.,10.,.001\nGE 0\n"
        f"{cards}FR 0,1,0,0,14.2\nXQ 0\nEN\n"
    )
    s = deck.build_solver(deck.parse(text), basis="bs2").solver
    return _breaks(s), s


SPREAD = "LD 0,1,4,8,20.,0.,0.\n"
FEED = "EX 0,1,15,0,1.,0.\n"


@pytest.mark.parametrize(
    ("cards", "breaks"),
    [
        (SPREAD + FEED, 1),
        # the same load card by card
        ("".join(f"LD 0,1,{k},{k},20.,0.,0.\n" for k in range(4, 9)) + FEED, 1),
        # a source beside the range, and on a segment of it
        (SPREAD + FEED + "EX 0,1,9,0,0.,0.\n", 2),
        (SPREAD + FEED + "EX 0,1,6,0,0.,0.\n", 2),
        (SPREAD + "EX 0,1,6,0,1.,0.\n", 1),
        # a TL end on a segment of it: its near end, and its far one
        (SPREAD + FEED + "TL 1,6,1,19,50.,1.,0.,0.,0.,0.\n", 3),
        # two unequal loads side by side are two parts, a tiny one included
        ("LD 0,1,4,4,0.,3.E-5,0.\nLD 0,1,5,5,20.,0.,0.\n" + FEED, 3),
        ("LD 0,1,4,4,0.,3.E-5,0.\nLD 4,1,5,5,1.E-6,0.\n" + FEED, 3),
        # equal loads two segments apart are two points
        ("LD 0,1,4,4,20.,0.,0.\nLD 0,1,6,6,20.,0.,0.\n" + FEED, 3),
    ],
)
def test_only_equal_loads_side_by_side_are_left_smooth(monkeypatch, cards, breaks):
    assert _sites(monkeypatch, cards)[0] == breaks


def test_a_source_in_a_range_leaves_the_loads_beside_it_smooth(monkeypatch):
    """Three loads, the middle one driven: neither end load has another
    load-only neighbour, and both are still the range's."""
    n, s = _sites(monkeypatch, "LD 0,1,10,12,20.,0.,0.\nEX 0,1,11,0,1.,0.\n")
    assert n == 1
    assert sorted(s._feed_loads, key=str) == [(0, False), (0, True), (0, True)]


def test_a_deck_with_no_load_passes_no_feed_loads(monkeypatch):
    assert _sites(monkeypatch, FEED)[1]._feed_loads is None


def test_feed_loads_is_read_by_the_break_alone():
    """Flag off it changes nothing, bit for bit; a wrong length is refused."""
    ports = (10, 3, 4, 5)
    tags = [None, (1, True), (1, True), (1, True)]
    a = _y(_dipole(ports, on=False))
    assert np.array_equal(_y(_dipole(ports, on=False, feed_loads=tags)), a)
    assert _breaks(_dipole(ports, feed_loads=tags)) == 1
    assert _breaks(_dipole(ports)) == 4
    with pytest.raises(ValueError, match="one entry per feed"):
        _dipole(ports, feed_loads=tags[:2])


# ---- every route takes the same breaks ----------------------------------------

PORTS = (10, 11, 9, 3, 4)


def test_the_swept_fill_takes_the_same_breaks():
    k = 2 * np.pi * np.array([27e6, 28.2e6, 29e6]) / C0
    s = _dipole(PORTS)
    swept = np.asarray(s.compute_impedance_swept(k), dtype=complex)
    assert s._swept_batched_available()
    for i, kk in enumerate(k):
        one = _dipole(PORTS, f=kk * C0 / (2 * np.pi))
        z = np.asarray(one.compute_impedance()[0], dtype=complex)
        assert _breaks(one) == _breaks(s) == len(PORTS)
        # the driven port: the 0 V ones have no impedance
        assert _rel(swept[i].ravel()[:1], z.ravel()[:1]) < 1e-9


def _row(cls, n_elem=6, n=41, **kw):
    """Dipoles 4 m apart, one fed with a 0 V port on the next segment."""
    return cls(
        wires=[
            np.array([(4.0 * i, -5.0, 0.0), (4.0 * i, 5.0, 0.0)]) for i in range(n_elem)
        ],
        n_per_edge_per_wire=[[n]] * n_elem,
        feeds=[(2, 5.0, 1.0), (2, 5.0 + 10.0 / n, 0.0)],
        wavelength=C0 / 14.2e6,
        wire_radius=1e-3,
        feed_break=True,
        **kw,
    )


def test_pair_reuse_serves_neighbouring_breaks():
    size = dict(n_elem=12, n=81)
    plain = _row(BSplineSolver, pair_reuse=False, **size)
    reuse = _row(BSplineSolver, pair_reuse=True, **size)
    assert _rel(_y(reuse), _y(plain)) < 1e-9
    assert reuse.pair_reuse_declined is None
    assert _breaks(reuse) == _breaks(plain) == 12 * 3  # with the mirror site


@pytest.mark.parametrize("cls", [ArrayBlockSolver, HMatrixSolver])
def test_the_compressed_routes_take_the_same_breaks(cls):
    s, dense = _row(cls), _row(BSplineSolver)
    assert _rel(_y(s), _y(dense)) < 1e-4
    assert _breaks(s) == _breaks(dense) == 6 * 3
