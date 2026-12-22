"""The sector route reads a deck at 1e-6 of its extent, and solves a deck
that needs more than 1e-9 as its exactly symmetric idealisation (momwire
0.100.1).

What is held here:

- a screen typed by hand at seven significant digits, whose rotated copies
  miss by about 1e-7 m on a 1.5 m extent, is refused at the old 1e-9 bar
  (`EXACT_REL`, the reading main took) and served now, through the nec2c
  portal, with a `RotationalSymmetryIdealised` advisory naming the largest
  miss and the deck's own GW tag;
- what is solved is the idealised model, not the deck: the solver's
  polylines are exact rotations of one sector, and the route's Z is the
  dense Z of those polylines to roundoff; against the same screen written at
  full precision and solved densely it is within 1e-6;
- the same deck with one radial moved 1e-5 of the extent is declined;
- a deck read at 1e-9 is solved as given: no idealisation, no advisory;
- the idealisation is refused when it would change what the deck is: a
  junction momwire's 1e-9 m rule would group differently, or a vertex that
  would change sides of the ground's contact band.

The screen's axis stands at (0.3, 0.2), not the origin, on purpose: about the
origin, seven-digit cosines and sines are exact negations and swaps of one
another, so the typed deck is EXACTLY 2- and 4-fold symmetric and the 1e-9
reading finds N = 4; since momwire#2340 the 1e-6 reading then takes N
(test_rotational_higher_order_2340), which is not the case this file is about.
"""

from __future__ import annotations

import io
import math
import warnings

import numpy as np
import pytest

from momwire import _features as F
from momwire import _rotational_symmetry as rs
from momwire.bspline import BSplineSolver
from momwire.deck import build_solver, parse
from momwire.dropin.nec2c import _portal

ENV = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
N = 8
CX, CY = 0.3, 0.2


@pytest.fixture
def no_features(monkeypatch):
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside (`BSplineSolver._feed_break_engages_exact_kernel`); the
    # route's own machinery is pinned here on the flag-off basis
    # (tests/test_feed_break_routes_2407.py holds the step aside).
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    return monkeypatch


def typed(v):
    return f"{v:.7g}"


def full(v):
    return repr(float(v))


def radial_deck(fmt, *, bump=0.0, n=N):
    """A whip at (CX, CY) over `n` one-metre radials, the radial tags written
    in REVERSE line order (GW n+1 first) so a tag is never an index plus
    one. `bump` moves radial tag 3's tip along x."""
    lines = [
        "CM invented radial screen, hand-typed",
        "CE",
        f"GW 1 9 {CX} {CY} 1.0 {CX} {CY} 1.5 0.002",
    ]
    for i in reversed(range(n)):
        a = 2 * math.pi * i / n
        x, y = CX + math.cos(a), CY + math.sin(a)
        tag = i + 2
        if tag == 3:
            x += bump
        lines.append(f"GW {tag} 8 {CX} {CY} 1.0 {fmt(x)} {fmt(y)} 1.0 0.002")
    lines += ["GE 0", "EX 0 1 2 0 1 0", "FR 0 1 0 0 100 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def portal(monkeypatch, deck, flag):
    """`(Y per port solution, mapped per solution, warnings)` of a nec2c
    portal run of `deck` on bs2 with the variable at `flag`."""
    if flag is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, flag)
    ys, mapped, solvers = [], [], []
    with monkeypatch.context() as m:
        original = BSplineSolver.compute_port_solution

        def recorded(solver, *a, **k):
            out = original(solver, *a, **k)
            ys.append(np.array(out.y))
            mapped.append(solver._rotational_map is not None)
            solvers.append(solver)
            return out

        m.setattr(BSplineSolver, "compute_port_solution", recorded)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _portal.engine_scope():
                rc = _portal.main(
                    [],
                    stdin=io.StringIO(deck),
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                    prog="momwire-nec2c-bs2",
                )
    assert rc == 0
    return ys, mapped, solvers, caught


def of(caught, category):
    return [str(w.message) for w in caught if issubclass(w.category, category)]


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _solver(deck, **kw):
    return build_solver(parse(deck, dialect="nec2"), basis="bs2", **kw).solver


def test_the_old_bar_refuses_the_hand_typed_screen(no_features):
    """What main did: read at 1e-9 of the extent, the typed screen is not a
    screen."""
    solver = _solver(radial_deck(typed))
    with pytest.raises(rs.RotationalSymmetryRefused):
        rs.sector_map(solver, tol_rel=rs.EXACT_REL)
    assert rs.TOL_REL == 1e-6 and rs.EXACT_REL == 1e-9


def test_the_hand_typed_screen_is_served_as_its_symmetric_model(no_features):
    ys, mapped, solvers, caught = portal(no_features, radial_deck(typed), "1")
    assert mapped and all(mapped)
    assert not of(caught, rs.RotationalSymmetryDeclined)
    (advice,) = set(of(caught, rs.RotationalSymmetryIdealised))
    assert advice.startswith(
        f"rotational symmetry: solved the deck as exactly {N}-fold symmetric; "
        "the largest rotated-copy mismatch was "
    )
    # The deck's own tag, never a zero-based index.
    assert "(wire " in advice and "index" not in advice
    smap = solvers[0]._rotational_map
    dist, w = smap.mismatch
    assert 1e-9 * smap.extent < dist <= 1e-6 * smap.extent
    assert f"(wire {smap.wire_labels[w][0]})" in advice
    assert solvers[0].rotational_symmetry_idealised == advice

    # Against the same screen at full precision, solved densely.
    dense, dmapped, _s, _c = portal(no_features, radial_deck(full), None)
    assert not any(dmapped)
    assert rel(ys[0], dense[0]) <= 1e-6


def test_what_is_solved_is_the_idealised_model(no_features):
    """The polylines the route fills are exact rotations of one sector and
    the axial wires sit on the axis; the route's Z is the dense Z of THOSE
    polylines, not of the deck's."""
    no_features.setenv(ENV, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rs.RotationalSymmetryIdealised)
        solver = _solver(radial_deck(typed))
    smap = solver._rotational_map
    assert smap is not None and smap.symmetric is not None
    pls = solver.wires_polylines
    assert all(a is b for a, b in zip(pls, smap.symmetric, strict=True))
    centre = np.array([smap.axis[0], smap.axis[1], 0.0])
    for c in range(len(smap.sectors[0])):
        p0 = pls[smap.sectors[0][c]] - centre
        for s in range(1, smap.n_sectors):
            q = p0 @ rs._rot(2 * math.pi * s / smap.n_sectors).T + centre
            assert float(np.max(np.abs(q - pls[smap.sectors[s][c]]))) <= 1e-15
    for w in smap.axial:
        assert np.all(pls[w][:, 0] == smap.axis[0])
        assert np.all(pls[w][:, 1] == smap.axis[1])

    z_route = np.ravel(solver.compute_impedance()[0])
    no_features.setenv(ENV, "0")
    deck_solver = _solver(radial_deck(typed))
    assert deck_solver._rotational_map is None
    model = BSplineSolver(
        wires=[np.array(p) for p in smap.symmetric],
        n_per_edge_per_wire=deck_solver.n_per_edge_per_wire,
        feeds=deck_solver.feeds,
        wavelength=deck_solver.wavelength,
        wire_radius=0.002,
        exact_kernel="auto",
        rotational_symmetry=False,
    )
    z_model = np.ravel(model.compute_impedance()[0])
    z_deck = np.ravel(deck_solver.compute_impedance()[0])
    assert rel(z_route, z_model) <= 1e-12
    # The model is the mean of the copies, so for a drive on the axis it
    # differs from the deck only at second order in the misses: the first-
    # order change is one sensitivity times the sum of the N back-rotated
    # misses, which the mean makes zero.
    assert rel(z_deck, z_model) <= 1e-9


def test_a_radial_moved_1e_5_of_the_extent_is_declined(no_features):
    ys, mapped, _s, caught = portal(no_features, radial_deck(typed, bump=1.5e-5), "1")
    assert not any(mapped)
    (why,) = set(of(caught, rs.RotationalSymmetryDeclined))
    assert not of(caught, rs.RotationalSymmetryIdealised)
    assert "wire 3" in why and "index" not in why


def test_a_deck_inside_the_old_bar_is_solved_as_given(no_features):
    no_features.setenv(ENV, "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = _solver(radial_deck(full))
    smap = solver._rotational_map
    assert smap is not None and smap.symmetric is None and smap.mismatch is None
    assert smap.tol == pytest.approx(1e-9 * smap.extent)
    assert not of(caught, rs.RotationalSymmetryIdealised)
    assert solver.rotational_symmetry_idealised is None


# --- what the idealisation must not change -----------------------------------


def _stub_screen(gaps, z_tip=(0.0, 0.0, 0.0, 0.0), ground_z=None):
    """Python API: a vertical over four radials, and beyond each radial's tip
    a free stub starting `gaps[s]` further out. No stub touches its radial
    (every gap is far over 1e-9 m), so the deck has no junction there."""
    wires = [np.array([(0.0, 0.0, z_tip[0]), (0.0, 0.0, 2.0)])]
    counts = [[9]]
    for s in range(4):
        a = math.pi / 2 * s
        u = np.array([math.cos(a), math.sin(a), 0.0])
        tip = 1.0 * u + np.array([0.0, 0.0, z_tip[s]])
        wires.append(np.array([(0.0, 0.0, z_tip[0]), tip]))
        counts.append([6])
    for s in range(4):
        a = math.pi / 2 * s
        u = np.array([math.cos(a), math.sin(a), 0.0])
        wires.append(np.array([(1.0 + gaps[s]) * u, 1.5 * u]))
        counts.append([3])
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=counts,
        wire_radius=1e-3,
        feeds=[(0, 0.5, 1.0)],
        rotational_symmetry=True,
    )
    if ground_z is not None:
        kw["ground_z"] = ground_z
    return kw


def test_a_gap_the_mean_would_close_is_refused():
    """Gaps of +-5e-8 m and +-2.5e-8 m round the screen: every one is open in
    the deck, and their mean is 0, which the junction rule would read as a
    stub welded to its radial. (Not +-d alternating: that deck is EXACTLY
    2-fold symmetric and is served as given at N = 2.)"""
    d = 5e-8
    with pytest.raises(rs.RotationalSymmetryRefused) as exc:
        BSplineSolver(**_stub_screen((d, -d, d / 2, -d / 2)))
    msg = str(exc.value)
    assert "would change its connectivity" in msg
    assert "junction rule (1e-9 m)" in msg
    # The same deck with the gaps all one size is idealised, not refused:
    # the mean keeps every gap open.
    with pytest.warns(rs.RotationalSymmetryIdealised):
        ok = BSplineSolver(**_stub_screen((d, 1.4 * d, 1.2 * d, 1.6 * d)))
    assert ok._rotational_map.symmetric is not None


def test_a_vertex_the_mean_would_lift_off_the_ground_is_refused():
    """Radial tips 2.6, 1.0, 2.4 and 1.2 um above a PEC ground: the 1 m
    radials' contact band is 1e-6 m (`ground_touch_tol`), so sector 1's tip
    touches and the others do not, and the mean (1.8 um) would lift it."""
    z = (2.6e-6, 1.0e-6, 2.4e-6, 1.2e-6)
    kw = _stub_screen((1e-3,) * 4, ground_z=0.0)
    for s in range(4):
        kw["wires"][1 + s] = kw["wires"][1 + s].copy()
        kw["wires"][1 + s][-1, 2] = z[s]
    with pytest.raises(rs.RotationalSymmetryRefused, match="ground plane"):
        BSplineSolver(**kw)
