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
* the H-matrix route carries it: it fills the same basis.

Tolerances. The iterative routes answer to their own tolerance, not to
rounding: GMRES stops at `solve_tol` (1e-6 here, the class default) and the
far blocks are ACA factorisations at `aca_tol` (1e-6), so their Y lands on
the dense Y to ~1e-6 relative with the flag off as with it on (measured
4e-8 to 1e-6 on these decks; `ARRAY_BLOCK_VS_DENSE`, 1e-5, is the class
docstring's "~1e-5").

The decks are invented.
"""

import numpy as np
import pytest

import momwire.array_block as array_block
import momwire.bspline as bspline
from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver

WL = 299.792458 / 14.0
A = 5e-4
# The iterative routes' agreement with the dense fill (module docstring).
ARRAY_BLOCK_VS_DENSE = 1e-5


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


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
