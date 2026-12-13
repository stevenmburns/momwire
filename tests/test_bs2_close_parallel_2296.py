"""momwire#2296: bs2 on two parallel wires closer than a segment length.

The deck is invented: two parallel 12 m lines of 1 mm wire d apart in free
space, each one polyline graded to 0.05 m segments at its middle node, both
fed. Before the fix the off-edge product rule missed the ridge the two
wires put in each close pair's square, and at d = 5 mm bs2 answered
|Z12| = 1152 ohm against |Z11| = 594 ohm, which no passive reciprocal 2-port
can do; sg and razor2p stayed together. `_bspline_close_pairs` re-integrates
those pairs on a graded rule.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

WAVELENGTH = 299.792458 / 7.0
VERTS = [-2.0, -0.5, -0.1, 0.0, 0.1, 0.5, 10.0]
NSEG = [3, 2, 2, 2, 2, 19]
FEED = 6.3333333333


def _deck(d, **kw):
    line = np.array([(0.0, 0.0, z) for z in VERTS])
    out = dict(
        wires=[line, line + np.array([d, 0.0, 0.0])],
        n_per_edge_per_wire=[list(NSEG), list(NSEG)],
        feeds=[(0, FEED, 1 + 0j), (1, FEED, 1 + 0j)],
        wavelength=WAVELENGTH,
        wire_radius=0.001,
    )
    out.update(kw)
    return out


def _z(solver):
    return np.linalg.inv(np.asarray(solver.compute_port_solution().y, dtype=complex))


# sg at the same mesh, and the 2 % the fix is held to: sg and razor2p
# differ by up to 0.4 % at these spacings, and bs2 at refine 4 sits within
# 1 % of both down to 5 mm (the study, scratch/2296-close-parallel).
@pytest.mark.parametrize("d", [0.05, 0.02, 0.005, 0.002])
def test_close_parallel_bs2_is_passive_and_tracks_sg(d):
    zb = _z(BSplineSolver(**_deck(d)))
    zs = _z(SinusoidalGalerkinSolver(**_deck(d)))
    assert abs(zb[0, 1]) <= abs(zb[0, 0]), (
        f"d = {d}: |Z12| = {abs(zb[0, 1]):.2f} > |Z11| = {abs(zb[0, 0]):.2f}, "
        "a non-passive 2-port"
    )
    rel = np.abs(zb - zs) / np.abs(zs)
    assert rel.max() <= 0.02, f"d = {d}: bs2 {zb.ravel()} vs sg {zs.ravel()}"


def test_the_census_finds_the_close_pairs_and_nothing_else():
    s = BSplineSolver(**_deck(0.005))
    geom = s._build_geometry()
    I, J = s._close_pair_census(geom)
    n1 = sum(NSEG)
    assert I.size > 0
    # every pair is across the two wires, never inside one (the polyline's
    # collinear next-but-one pairs are coaxial and stay the fill's)
    assert np.all((I < n1) & (J >= n1))
    # far apart, nothing
    far = BSplineSolver(**_deck(1.0))
    assert far._close_pair_census(far._build_geometry())[0].size == 0


def test_numpy_and_cpp_twins_agree():
    if not cp._HAVE_ACCEL:
        pytest.skip("the accelerator does not carry the close-pair twin")
    s = BSplineSolver(**_deck(0.005, extended_kernel=True))
    geom = s._build_geometry()
    supp, polys = s._build_basis_polynomials(geom)[:2]
    edge_of = np.empty(geom["n_segs_total"], dtype=np.int64)
    for e, sl in enumerate(s._same_edge_slices(geom)):
        edge_of[sl] = e
    a_row = s._seg_radius(geom)
    I, J = cp.close_pair_census(geom["seg_l"], geom["seg_r"], edge_of, a_row)
    In, Jn = cp.close_pair_census_numpy(geom["seg_l"], geom["seg_r"], edge_of, a_row)
    np.testing.assert_array_equal(I, In)
    np.testing.assert_array_equal(J, Jn)
    args = (
        geom["seg_l"],
        geom["seg_r"],
        geom["tangents"],
        a_row,
        I,
        J,
        supp,
        polys,
        s.k,
        s.n_qp_pair,
        True,
        s.omega,
        s.eps,
        s.mu,
    )
    r, c, v = cp.close_pair_triplets(*args)
    rn, cn, vn = cp.close_pair_triplets_numpy(*args)
    np.testing.assert_array_equal(r, rn)
    np.testing.assert_array_equal(c, cn)
    assert np.max(np.abs(v - vn)) <= 1e-9 * np.max(np.abs(vn))


def test_swept_and_per_k_routes_agree_on_a_close_deck():
    s = BSplineSolver(**_deck(0.005, feeds=[(0, FEED, 1 + 0j)]))
    ks = np.array([s.k, 1.1 * s.k])
    z_swept = s.compute_impedance_swept(ks)
    for kk, zs in zip(ks, z_swept):
        t = BSplineSolver(**_deck(0.005, feeds=[(0, FEED, 1 + 0j)]))
        t._set_k(kk)
        z, _ = t.compute_impedance()
        assert abs(z - zs) <= 1e-9 * abs(z)
