"""momwire#2407 step 2: the routes that cannot carry `feed_break`'s broken
basis hand the request to one that can, and the routes that can, carry it.

`feed_break` (an opt-in feature of the B-spline family, `momwire._features`)
halves a fed segment centre and raises the break knot to multiplicity d. The
promotion path (momwire#2407) asks every route to give the dense broken
answer before the feature can be turned on by default. What this file holds,
route by route, each with the flag off unchanged:

* the dense basis itself: a knot feed and a halved segment's new knot can
  carry the same solved knot index, so the basis cache keys the halved
  segments too (the two used to alias, order-dependent);
* the array-block route carries the break natively (each element's self
  block is keyed by its own solved segments and bases); its module operator
  cache now keys the break, so a flag-on solve is never served the flag-off
  operator or another feed set's. A partly fed array has two element shapes,
  so the lattice FFT steps aside to the per-pair blocks, as for any two
  shapes;
* the H-matrix route carries it: it fills the same basis;
* the rotational-symmetry sector route steps aside to the dense solve with
  a `RotationalSymmetryDeclined` note, the keyword included; a deck or a
  solver the keyword refuses is still refused.

Tolerances. The iterative routes answer to their own tolerance, not to
rounding: GMRES stops at `solve_tol` (1e-6 here, the class default) and the
far blocks are ACA factorisations at `aca_tol` (1e-6), so their Y lands on
the dense Y to ~1e-6 relative with the flag off as with it on (measured
4e-8 to 1e-6 on these decks; `ARRAY_BLOCK_VS_DENSE`, 1e-5, is the class
docstring's "~1e-5"). The sector route's step aside IS the dense solve, so
it is compared bit for bit.

The decks are invented.
"""

import math
import warnings

import numpy as np
import pytest

import momwire.array_block as array_block
import momwire.bspline as bspline
from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire._rotational_symmetry import (
    RotationalSymmetryDeclined,
    RotationalSymmetryRefused,
)

WL = 299.792458 / 14.0
A = 5e-4
# The iterative routes' agreement with the dense fill (module docstring).
ARRAY_BLOCK_VS_DENSE = 1e-5


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)
    monkeypatch.delenv("MOMWIRE_X_ROTATIONAL_SYMMETRY", raising=False)
    monkeypatch.delenv("MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY", raising=False)


def _y(s):
    return np.asarray(s.compute_y_matrix())


def _rel(y, ref):
    return float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))


# -- the dense basis cache ---------------------------------------------------


def _dipole(arc, nseg=10, **kw):
    return BSplineSolver(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=[[nseg]],
        feeds=[(0, arc, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


@pytest.mark.parametrize("first", ["knot", "centre"])
def test_a_knot_feed_and_a_halved_segment_do_not_share_a_basis(first):
    """10 segments of 1 m: a feed at 5 m sits on knot 5; one at 4.5 m halves
    segment 4, whose new knot is also index 5 on the solved mesh. Each must
    solve on its own basis whichever ran first."""
    arcs = {"knot": 5.0, "centre": 4.5}
    fresh = {}
    for name, arc in arcs.items():
        bspline._BASIS_POLY_CACHE.clear()
        fresh[name] = _y(_dipole(arc, feed_break=True))
    bspline._BASIS_POLY_CACHE.clear()
    second = "centre" if first == "knot" else "knot"
    _y(_dipole(arcs[first], feed_break=True))
    assert np.array_equal(_y(_dipole(arcs[second], feed_break=True)), fresh[second])


# -- the array-block and H-matrix routes -------------------------------------


def _array(fed_every, n_elem=4, nseg=21, **kw):
    """A line of half-wave dipoles 5 m apart, every `fed_every`-th fed at its
    centre segment's centre (an odd count, so the break halves it)."""
    wires = [
        np.array([(i * 5.0, -5.0, 10.0), (i * 5.0, 5.0, 10.0)]) for i in range(n_elem)
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg]] * n_elem,
        feeds=[(i, 5.0, 1.0 + 0j) for i in range(0, n_elem, fed_every)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


@pytest.mark.parametrize(
    ("fed_every", "n_elem", "operator"),
    [(1, 4, "ArrayBlock"), (2, 4, "ArrayBlock"), (1, 16, "LatticeArrayBlock")],
)
def test_the_array_block_route_carries_the_break(fed_every, n_elem, operator):
    """Flag-off operator first: the case the unkeyed cache served stale."""
    kw = _array(fed_every, n_elem)
    _y(ArrayBlockSolver(**kw))
    dense = _y(BSplineSolver(feed_break=True, **kw))
    s = ArrayBlockSolver(feed_break=True, **kw)
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    assert s.solver_diag()["operator"] == operator


def test_a_partly_fed_array_has_two_shapes_and_leaves_the_lattice():
    s = ArrayBlockSolver(feed_break=True, **_array(3, 16))
    dense = _y(BSplineSolver(feed_break=True, **_array(3, 16)))
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    diag = s.solver_diag()
    assert diag["operator"] == "ArrayBlock"
    assert diag["reason"] == "2 distinct element shapes; the FFT path needs 1"


def test_require_lattice_fft_names_the_break_that_split_the_shapes():
    """`require_lattice_fft=True` is an assertion, so a partly fed array is
    still refused, and the sentence names `feed_break` as the cause."""
    s = ArrayBlockSolver(feed_break=True, require_lattice_fft=True, **_array(3, 16))
    with pytest.raises(
        array_block.LatticeFFTUnavailable, match="2 distinct element shapes"
    ) as exc:
        s.compute_y_matrix()
    assert "feed_break halves each fed segment centre" in str(exc.value)


def test_the_array_block_route_off_is_unchanged_after_a_flag_on_solve():
    kw = _array(2, 4)
    array_block._ARRAY_OP_CACHE.clear()
    off_fresh = _y(ArrayBlockSolver(**kw))
    _y(ArrayBlockSolver(feed_break=True, **kw))
    assert np.array_equal(_y(ArrayBlockSolver(feed_break=False, **kw)), off_fresh)


@pytest.mark.parametrize("feed_break", [False, True])
def test_the_h_matrix_route_carries_the_break(feed_break):
    kw = _array(3, 16, nseg=41)
    dense = _y(BSplineSolver(feed_break=feed_break, **kw))
    s = HMatrixSolver(feed_break=feed_break, **kw)
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    # the accelerated route ran (far blocks exist), not a dense fallback
    assert s._hmatrix is not None and len(s._hmatrix.far) > 0


# -- the rotational-symmetry sector route -------------------------------------


def _screen(**kw):
    """A vertical over four elevated radials in free space, fed at the
    centre of the vertical's third segment."""
    wires = [
        np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 13.0)]),
        *(
            np.array([(0.0, 0.0, 3.0), (10 * math.cos(p), 10 * math.sin(p), 3.0)])
            for p in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
        ),
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[11]] + [[7]] * 4,
        wire_radius=1e-3,
        wavelength=40.0,
        degree=2,
        feeds=[(0, 2.5 * 10.0 / 11, 1 + 0j)],
        junctions=[tuple((w, "start") for w in range(5))],
        **kw,
    )


@pytest.mark.parametrize("kw", ["rotational_symmetry", "partial_rotational_symmetry"])
def test_the_sector_keyword_steps_aside_to_the_dense_broken_solve(kw):
    with pytest.warns(RotationalSymmetryDeclined, match="feed_break") as rec:
        s = BSplineSolver(**_screen(feed_break=True, **{kw: True}))
    assert f"{kw}=True: solved densely" in str(rec[0].message)
    assert s._rotational_map is None
    assert "feed_break" in s.rotational_symmetry_declined
    dense = BSplineSolver(**_screen(feed_break=True))
    assert np.array_equal(_y(s), _y(dense))


def test_the_sector_variable_steps_aside_as_before(monkeypatch):
    monkeypatch.setenv("MOMWIRE_X_ROTATIONAL_SYMMETRY", "1")
    with pytest.warns(RotationalSymmetryDeclined, match="feed_break"):
        s = BSplineSolver(**_screen(feed_break=True))
    assert s._rotational_map is None


def test_the_sector_keyword_off_still_takes_the_route():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RotationalSymmetryDeclined)
        s = BSplineSolver(**_screen(rotational_symmetry=True))
    assert s._rotational_map is not None
    assert s.rotational_symmetry_declined is None


def test_what_the_keyword_refuses_is_still_refused():
    """The step aside is for a route that would serve; a solver with no
    sector solve is refused before it is asked."""
    with pytest.raises(RotationalSymmetryRefused, match="no sector solve"):
        HMatrixSolver(**_screen(feed_break=True, rotational_symmetry=True))


# -- port_sites ----------------------------------------------------------------


def _fed(extra=(), nseg=21, **kw):
    """A 10 m dipole of 21 segments fed at its centre segment's centre."""
    return BSplineSolver(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=[[nseg]],
        feeds=[(0, 5.0, 1.0 + 0j), *((0, x, 1.0 + 0j) for x in extra)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


# Off every knot and segment centre of the 21-segment wire, and more than a
# segment from the feed, so a fresh solve with a feed there breaks only at
# the configured feed, as the sites do.
OFF_SITE = (1.37, 8.123)
# Knot 4: a fresh solve with a feed there breaks it too; the sites cannot.
ON_KNOT = 4 * 10.0 / 21


@pytest.mark.parametrize("feed_break", [False, True])
def test_port_sites_is_the_dense_solve_with_a_feed_added(feed_break):
    """`y([x])` against `compute_y_matrix()` of the same solver with a point
    feed added at x, to rounding (the house bar for this identity,
    `tests/test_port_sites_1915.py`, 1e-10), on and off."""
    s = _fed(feed_break=feed_break)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bspline.FeedBreakDeclined)
        sites = s.port_sites(0)
    y_feed = np.asarray(sites.y([5.0]))
    assert abs(y_feed[1, 1] - _y(s)[0, 0]) <= 1e-12 * abs(_y(s)[0, 0])
    for x in OFF_SITE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", bspline.FeedBreakDeclined)
            fresh = _y(_fed((x,), feed_break=feed_break))
        assert _rel(np.asarray(sites.y([x])), fresh) <= 1e-10


def test_port_sites_moving_port_carries_no_break_of_its_own():
    """On a knot the dense solve would break at x as well, and the sites do
    not: they differ there by the break's own size (5.9e-3 here), and on the
    flag-off basis they agree."""
    on = _fed(feed_break=True)
    with pytest.warns(bspline.FeedBreakDeclined, match="no break of its own"):
        sites = on.port_sites(0)
    fresh = _y(_fed((ON_KNOT,), feed_break=True))
    assert _rel(np.asarray(sites.y([ON_KNOT])), fresh) > 1e-3
    off = _fed(feed_break=False).port_sites(0)
    assert _rel(np.asarray(off.y([ON_KNOT])), _y(_fed((ON_KNOT,)))) <= 1e-10


def test_port_sites_off_is_silent(recwarn):
    _fed().port_sites(0)
    assert not [w for w in recwarn if issubclass(w.category, bspline.FeedBreakDeclined)]


# -- a malformed mesh ------------------------------------------------------------


@pytest.mark.parametrize("npe", [[[0]], [[5.0]]])
def test_a_malformed_mesh_is_refused_in_the_flag_off_words(npe):
    kw = dict(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=npe,
        feeds=[(0, None, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )
    with pytest.raises(Exception) as off:
        BSplineSolver(**kw)
    with pytest.raises(type(off.value), match=None) as on:
        BSplineSolver(feed_break=True, **kw)
    assert str(on.value) == str(off.value)
