"""momwire#2407 PR 3: `feed_break` breaks every congruent sibling alike.

A fed element of an array of identical elements used to be broken alone: its
halved fed segment (or raised knot) made it a shape of its own, so ArrayBlock
saw two element shapes and left the lattice FFT, and bs2's pair-reuse census
lost the congruence between the fed element and the rest. Now each element
congruent to a broken one is broken alike, at the corresponding site and with
no source there (`_congruent_elements.sibling_sites`): +2 unknowns an element
for a halved segment centre, +1 for a knot. "Dropping C1 never excludes the
right answer; it only adds one unknown" (Steve, 2026-12-18), so the extra
breaks are legitimate; measured on invented decks
(scratch/2407-siblings/measure_z.py, Haswell, 21 segments an element), the
sibling breaks move the fed port's Z by 5.5e-7 to 4.1e-6 of |Z|, against a
fine-mesh (x9) distance of 4.5e-3 to 7.7e-3 that they leave unchanged in its
first three figures.

A sibling is a translate (`wire_to_element`'s elements, grouped by the
geometric part of ArrayBlock's own shape signature, on the caller's mesh).
The executables' C++ mirrors the rule (`tests/test_feed_break_cxx_2407.py`,
the `siblings_three_dipoles` deck). The decks are invented.

A row of identical straight dipoles is also symmetric under a half turn
about the vertical through its centre, which carries the first dipole onto
the last (C2v), so since the images (`_congruent_elements.image_sites`) a
feed off an element's centre is broken at its image site, the mirror one,
on every element as well (the first two tests); a centre feed is its own
image. A lone dipole, whose half turn carries it only onto itself, takes
no image (`test_feed_break_sites_2407.py`).
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire.bspline as bs
from momwire import ArrayBlockSolver, BSplineSolver

pytestmark = pytest.mark.reach(9)

WL = 299.792458 / 14.0
A = 1e-3


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


def _dipoles(n=21, feeds=((0, None),), reverse=(1,), dx=3.0, lengths=None):
    """Identical dipoles along y, `dx` apart; those in `reverse` drawn from
    +y to -y."""
    lengths = lengths or [10.0, 10.0, 10.0]
    wires = []
    for i, L in enumerate(lengths):
        w = np.array([(i * dx, -L / 2, 10.0), (i * dx, L / 2, 10.0)])
        wires.append(w[::-1].copy() if i in reverse else w)
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[n]] * len(wires),
        feeds=[(w, s, 1.0 + 0j) for w, s in feeds],
        wavelength=WL,
        wire_radius=A,
    )


def _solver(on=True, **kw):
    return BSplineSolver(feed_break=on, **kw)


def _n_basis(s):
    return s._build_basis_polynomials(s._build_geometry())[0].shape[0]


def _siblings(s):
    s._feed_refine_sites()
    return [(w, u) for w, u, _s in s._feed_break_siblings]


def _sites(s):
    return {w: tuple(u) for w, u in s._feed_break_sites(s._build_geometry()).items()}


def test_a_centre_fed_dipole_breaks_its_siblings_alike():
    """Feed at segment 4's centre (21 segments of 10/21 m): the reversed sibling's corresponding segment is 16, read from its own
    start; every wire is halved once, so each gets one inserted knot."""
    h = 10.0 / 21
    s = _solver(**_dipoles(feeds=((0, 4.5 * h),)))
    # the translates, then the mirror images (segment 16 of each)
    assert _siblings(s) == [(1, 33), (2, 9), (0, 33), (1, 9), (2, 33)]
    assert s._feed_refine_sites() == {0: (4, 16), 1: (4, 16), 2: (4, 16)}
    assert _sites(s) == {0: (5, 18), 1: (5, 18), 2: (5, 18)}
    assert _n_basis(s) - _n_basis(_solver(on=False, **_dipoles())) == 12


def test_a_knot_fed_dipole_breaks_its_siblings_at_the_knot():
    """An even count fed on knot 7: no segment is halved anywhere, and each
    sibling's knot is raised (+1 basis each)."""
    h = 10.0 / 20
    kw = _dipoles(n=20, feeds=((0, 7 * h),))
    s = _solver(**kw)
    assert s._feed_refine_sites() == {}
    assert _siblings(s) == [(1, 26), (2, 14), (0, 26), (1, 14), (2, 26)]
    assert _sites(s) == {0: (7, 13), 1: (7, 13), 2: (7, 13)}
    assert _n_basis(s) - _n_basis(_solver(on=False, **kw)) == 6


def test_an_element_of_another_shape_is_not_a_sibling():
    """A shorter third dipole, and a copy turned 90 degrees (a rotation, not
    a translate), are left unbroken."""
    s = _solver(**_dipoles(lengths=[10.0, 10.0, 9.0]))
    assert {w for w, _u in _siblings(s)} == {1}
    kw = _dipoles()
    kw["wires"][2] = np.array([(10.0, -5.0, 10.0), (20.0, -5.0, 10.0)])
    s = _solver(**kw)
    assert {w for w, _u in _siblings(s)} == {1}


def test_a_port_of_its_own_does_not_stop_a_sibling_break():
    """A 0 V port one segment from the corresponding site on wire 2: both
    sites are broken there, and on every other wire, the feed's included, as
    the two ports would be on one wire (momwire#2407, a neighbour decides no
    break). Every wire ends with segments 9, 10 and 11 halved (the mirror
    image of 11 is 9)."""
    h = 10.0 / 21
    s = _solver(**_dipoles(feeds=((0, 10.5 * h), (2, 11.5 * h))))
    # wire 1 is reversed: centre 10 maps to 10, segment 11 to 9
    assert sorted(_siblings(s)) == [
        (0, 19), (0, 23), (1, 19), (1, 21), (1, 23), (2, 19), (2, 21)
    ]  # fmt: skip
    assert s._feed_refine_sites() == {w: (9, 10, 11) for w in range(3)}


def test_a_wire_fed_off_any_site_takes_no_sibling_break():
    h = 10.0 / 21
    with pytest.warns(bs.FeedBreakDeclined):
        s = _solver(**_dipoles(feeds=((0, 10.5 * h), (2, 11.3 * h))))
    assert _siblings(s) == [(1, 21)]


def test_the_extra_breaks_barely_move_the_fed_port():
    """Siblings broken vs the fed element alone: measured 2.2e-6 of |Z| on
    this deck's 0.15-wavelength spacing (module docstring)."""
    kw = _dipoles(dx=0.15 * WL)
    z_sib = complex(_solver(**kw).compute_impedance()[0])
    alone = _solver(**kw)
    alone._feed_refine_cache = None
    ce = bs._congruent_elements
    real = ce.sibling_sites, ce.image_sites
    try:
        ce.sibling_sites = ce.image_sites = lambda *a, **k: ()
        z_alone = complex(alone.compute_impedance()[0])
    finally:
        ce.sibling_sites, ce.image_sites = real
    assert _n_basis(alone) == _n_basis(_solver(**kw)) - 4
    assert 0 < abs(z_sib - z_alone) / abs(z_alone) < 2e-5


def test_flag_off_places_no_sibling_break():
    s = _solver(on=False, **_dipoles())
    assert s._feed_refine_sites() == {}
    assert _sites(s) == {}
    assert s._feed_break_siblings == ()


def _twin(n, **kw):
    """Two 1 m dipoles of 5 mm, 1 m apart, the first fed at its centre, at
    140 MHz (`test_feed_break_guard_kernel_2407`'s dipole, twice)."""
    wires = [np.array([(x, -0.5, 10.0), (x, 0.5, 10.0)]) for x in (0.0, 1.0)]
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=[[n]] * 2,
        feeds=[(0, 0.5, 1 + 0j)],
        wavelength=299792458.0 / 140e6,
        wire_radius=5e-3,
        feed_break=True,
        **kw,
    )


def test_a_declined_short_ports_sibling_is_not_broken():
    """At 29 segments under the extended kernel the fed halves are 3.45
    radii and "auto" stays off, so the guard declines the port: its sibling
    is not broken either, and neither wire is halved. At 61 the short break
    engages "auto" and is kept, and its sibling is broken with it."""
    with pytest.warns(bs.FeedBreakDeclined, match="radii long"):
        declined = _twin(29, exact_kernel="auto", extended_kernel=True)
    assert declined._feed_refine_sites() == {}
    assert declined._feed_break_siblings == ()
    assert declined._build_geometry()["n_segs_total"] == 58
    kept = _twin(61, exact_kernel="auto")
    assert kept._feed_refine_sites() == {0: (30,), 1: (30,)}
    assert _siblings(kept) == [(1, 61)]
    assert kept.exact_kernel is True


# -- the routes it keeps -------------------------------------------------------


def _row(n_elem=16, fed=8, nseg=21):
    wires = [
        np.array([(i * 0.5 * WL, -5.0, 10.0), (i * 0.5 * WL, 5.0, 10.0)])
        for i in range(n_elem)
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg]] * n_elem,
        feeds=[(fed, None, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )


def test_a_row_fed_at_one_element_keeps_the_lattice_fft():
    s = ArrayBlockSolver(feed_break=True, **_row())
    y = np.asarray(s.compute_y_matrix())
    dense = np.asarray(BSplineSolver(feed_break=True, **_row()).compute_y_matrix())
    assert np.max(np.abs(y - dense)) / np.max(np.abs(dense)) <= 1e-5
    diag = s.solver_diag()
    assert diag["operator"] == "LatticeArrayBlock" and diag["n_shapes"] == 1
    assert s._hmatrix.stats()["lattice_fft"] is True


@pytest.fixture
def reuse():
    acc = bs._acc
    if acc is None or not hasattr(acc, "bspline_reuse_plan"):
        pytest.skip("bs2's pair-reuse census is not built")
    acc.bspline_reuse_cache_clear()
    yield
    acc.bspline_reuse_cache_clear()


def test_pair_reuse_serves_three_dipoles_one_fed_and_the_sweep_reads_it(
    reuse, monkeypatch
):
    """Above the small-deck floor (303 segments), with the siblings broken
    alike: the plan is served and the sweep reads it at every k, the batched
    route never runs."""
    batched = []
    real = BSplineSolver._swept_batched_z_chunks_filled

    def spy(self, *a, **kw):
        batched.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(BSplineSolver, "_swept_batched_z_chunks_filled", spy)
    kw = _dipoles(n=101, reverse=(), dx=3.0)
    s = BSplineSolver(feed_break=True, pair_reuse=True, **kw)
    s.compute_impedance()
    assert s.pair_reuse_declined is None
    assert s.pair_reuse_served["copied_pairs"] > 0
    assert len(s._feed_break_siblings) == 2
    k = 2 * np.pi / WL * np.array([0.98, 1.0, 1.02])
    s = BSplineSolver(feed_break=True, pair_reuse=True, **kw)
    s.compute_impedance_swept(k)
    assert batched == [] and s.pair_reuse_declined is None
