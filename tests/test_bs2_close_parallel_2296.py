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
    across = (I < n1) & (J >= n1)
    assert np.any(across)
    # inside one wire, only the polyline's collinear pairs across its edges:
    # coaxial, kept because no exact kernel runs on this deck
    mid = 0.5 * (geom["seg_l"] + geom["seg_r"])
    assert np.all(mid[I[~across], 0] == mid[J[~across], 0])
    s_ek = BSplineSolver(**_deck(0.005, exact_kernel=True))
    I_ek, J_ek = s_ek._close_pair_census(s_ek._build_geometry())
    assert np.all((I_ek < n1) & (J_ek >= n1))  # the exact kernel's, not ours
    # far apart, nothing across the wires
    far = BSplineSolver(**_deck(1.0))
    I_far, J_far = far._close_pair_census(far._build_geometry())
    assert not np.any((I_far < n1) & (J_far >= n1))


def _step_deck():
    """Two collinear wires, 1 mm then 4 mm, meeting at z = 0: a radius step,
    whose coaxial pairs across it carry the floored EK factor's kink."""
    lo = np.array([(0.0, 0.0, z) for z in (-2.0, -0.5, -0.1, 0.0)])
    hi = np.array([(0.0, 0.0, z) for z in (0.0, 0.1, 0.5, 10.0)])
    return dict(
        wires=[lo, hi],
        n_per_edge_per_wire=[[3, 2, 2], [2, 2, 19]],
        junctions=[[(0, "end"), (1, "start")]],
        feeds=[(0, -1.0, 1 + 0j)],
        wavelength=WAVELENGTH,
        wire_radius=[0.001, 0.004],
        extended_kernel=True,
    )


@pytest.mark.parametrize("which", ["close", "step"])
def test_numpy_and_cpp_twins_agree(which, monkeypatch):
    if not cp._HAVE_ACCEL:
        pytest.skip("the accelerator does not carry the close-pair twin")
    deck = _step_deck() if which == "step" else _deck(0.005, extended_kernel=True)
    s = BSplineSolver(**deck)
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
    kinks = []
    roots_in = cp._roots_in

    def counted(*a):
        out = roots_in(*a)
        kinks.extend(out)
        return out

    monkeypatch.setattr(cp, "_roots_in", counted)
    r, c, v = cp.close_pair_triplets(*args)
    rn, cn, vn = cp.close_pair_triplets_numpy(*args)
    np.testing.assert_array_equal(r, rn)
    np.testing.assert_array_equal(c, cn)
    assert np.max(np.abs(v - vn)) <= 1e-9 * np.max(np.abs(vn))
    # the step's pairs across it are in the census and their kink is split
    # on; an equal-radius deck never enters that path
    across = a_row[I] != a_row[J]
    assert bool(np.any(across)) == bool(kinks) == (which == "step")


def test_swept_and_per_k_routes_agree_on_a_close_deck():
    s = BSplineSolver(**_deck(0.005, feeds=[(0, FEED, 1 + 0j)]))
    ks = np.array([s.k, 1.1 * s.k])
    z_swept = s.compute_impedance_swept(ks)
    for kk, zs in zip(ks, z_swept):
        t = BSplineSolver(**_deck(0.005, feeds=[(0, FEED, 1 + 0j)]))
        t._set_k(kk)
        z, _ = t.compute_impedance()
        assert abs(z - zs) <= 1e-9 * abs(z)


def _near_ground_geometry():
    """A tilted wire near the plane (each segment near its own image and its
    neighbours'), a flat edge at grazing height (its self-image block is the
    fill's closed form, so the census leaves it out), and a bend."""
    t = np.deg2rad(2.0)
    tilted = np.array(
        [(0.0, 0.0, 0.02), (2.0 * np.cos(t), 0.0, 0.02 + 2.0 * np.sin(t))]
    )
    flat = np.array([(0.0, 0.5, 0.004), (2.0, 0.5, 0.004), (2.0, 0.5, 0.6)])
    s = BSplineSolver(
        wires=[tilted, flat],
        n_per_edge_per_wire=[[20], [10, 4]],
        feeds=[(0, 1.0, 1 + 0j)],
        wavelength=299792458.0 / 14.0e6,
        wire_radius=0.001,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )
    return s, s._build_geometry()


def test_image_census_and_terms_twins_agree():
    """The image census, the general terms (real and complex k, a ladder
    with tiers inside the close range), the weights and the combine: numpy
    and C++ agree."""
    if not cp._HAVE_ACCEL_IMAGE:
        pytest.skip("the accelerator does not carry the close-pair image twin")
    s, geom = _near_ground_geometry()
    supp, polys = s._build_basis_polynomials(geom)[:2]
    a_row = s._seg_radius(geom)
    skip = np.full(geom["n_segs_total"], -1, dtype=np.int64)
    for sl, _arc, _a in s._near_image_edge_blocks(geom):
        skip[sl] = sl.start
    assert (skip >= 0).any()
    seg_l, seg_r = geom["seg_l"], geom["seg_r"]
    I, J = cp.close_pair_census_image(seg_l, seg_r, a_row, 0.0, skip)
    In, Jn = cp.close_pair_census_image_numpy(seg_l, seg_r, a_row, 0.0, skip)
    np.testing.assert_array_equal(I, In)
    np.testing.assert_array_equal(J, Jn)
    assert np.any(I == J)  # a segment and its own image
    assert not np.any((skip[I] >= 0) & (skip[I] == skip[J]))
    src_l, src_r = cp.mirror(seg_l, 0.0), cp.mirror(seg_r, 0.0)
    ladder = ((0.1, 32), (1.5, 16))
    for k in (s.k, complex(3.0 * s.k, -0.4 * s.k)):
        args = (
            seg_l,
            seg_r,
            src_l,
            src_r,
            a_row,
            I,
            J,
            supp,
            polys,
            k,
            64,
            False,
            ladder,
        )
        got = cp.close_pair_terms(*args)
        ref = cp.close_pair_terms_numpy(*args)
        for x, y in zip(got[:5], ref[:5]):
            np.testing.assert_array_equal(x, y)
        # graded minus product is a small difference of O(1) moments: the
        # twins agree to those moments rounding, not to the differences
        for x, y in zip(got[5:], ref[5:]):
            assert np.max(np.abs(x - y)) <= 1e-13
    pi, pj, rows, cols, pidx, sA, sP = got
    c2 = complex(0.8, -0.1)
    w = cp.weights(geom["tangents"], pi, pj, True, c2)
    tj = geom["tangents"][pj] * [1.0, 1.0, -1.0]
    td = np.einsum("ni,ni->n", geom["tangents"][pi], tj)
    assert np.allclose(w[0], c2 * td, rtol=0, atol=1e-15) and np.all(w[1] == c2)
    v = cp.combine(pidx, sA, sP, *w, s.omega, complex(s.eps * 13, -1e-12), s.mu, -1.0)
    cA, cP = 1j * s.omega * s.mu, 1.0 / (1j * s.omega * complex(s.eps * 13, -1e-12))
    vn = -(cA * (w[0][pidx] * sA) + cP * (w[1][pidx] * sP))
    assert np.max(np.abs(v - vn)) <= 1e-12 * np.max(np.abs(vn))


def _buried_pair(m, d=0.005):
    """Two parallel horizontal wires 4 m long, `d` apart at 0.3 m in soil,
    each fed at its centre, 0.5 mm radius, 7 MHz: invented."""
    w1 = np.array([(-2.0, 0.0, -0.3), (2.0, 0.0, -0.3)])
    return dict(
        wires=[w1, w1 + [0.0, d, 0.0]],
        n_per_edge_per_wire=[[11 * m], [11 * m]],
        feeds=[(0, 2.0, 1 + 0j), (1, 2.0, 1 + 0j)],
        wavelength=299792458.0 / 7.0e6,
        wire_radius=0.0005,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )


def _uniform_screen():
    """momwire#1131's 12-radial screen at h = 2a over Sommerfeld soil
    (`test_remainder_pair_order_1189.surface_screen_deck`), its mast one
    uniform edge: the radials' close and touching pairs at the hub and
    their images 4a below, and no collinear mast edges (the exact kernel's
    pairs, which this rule leaves alone)."""
    from test_remainder_pair_order_1189 import surface_screen_deck

    kw = surface_screen_deck(12)
    h = kw["wires"][0][0, 2]
    mast = 33.5 * 0.3048
    kw["wires"][12] = np.array([(0.0, 0.0, mast + h), (0.0, 0.0, h)])
    kw["n_per_edge_per_wire"][12] = [20]
    kw["feeds"] = [(12, mast / 2, 1 + 0j)]
    return kw


# n_qp_pair = 128 on the same deck (Haswell); the rule changes it by under
# 1e-9 there, where the product rule has converged on every pair.
UNIFORM_SCREEN_128 = complex(117.08143914965149, 26.93942751141331)


@pytest.mark.slow  # ~9 s cold: the Sommerfeld grid
def test_the_screen_lands_near_its_converged_answer_at_the_default_order():
    """Direct pairs, touching pairs and image pairs together: at the default
    order the screen sits 2.3e-4 from its 128-point answer, where the
    product rule alone sat 9.9e-4 (and 5.1e-3 with only the images
    corrected, which is why touching pairs are the rule's too)."""
    # momwire#2407: feed_break is opt-in (Steve, 12-22); the 128-point
    # answer is the flag-off deck's, so the pair order is held on the
    # flag-off basis.
    s = BSplineSolver(**_uniform_screen(), feed_break=False)
    z = complex(np.ravel(s.compute_impedance()[0])[0])
    assert abs(z - UNIFORM_SCREEN_128) / abs(UNIFORM_SCREEN_128) <= 3e-4, z


def test_close_buried_pair_is_passive_and_its_order_drops_out():
    """Two parallel buried wires 5 mm apart: a passive 2-port with
    |Z12| < |Z11|, and with the close pairs re-integrated the buried fill's
    pair order no longer moves the answer (32 against the default 8)."""
    zs = []
    for q in (None, 32):
        kw = _buried_pair(1)
        if q is not None:
            kw["n_qp_pair"] = q
        z = _z(BSplineSolver(**kw))
        herm = 0.5 * (z + z.conj().T)
        assert np.all(np.linalg.eigvalsh(herm.real) > 0), z
        assert abs(z[0, 1]) < abs(z[0, 0]), z
        zs.append(z)
    assert np.max(np.abs(zs[1] - zs[0]) / np.abs(zs[0])) <= 1e-6, zs


def _split_dipole(**kw):
    """a half-wave dipole as two collinear wires meeting at its feed, the
    way a drop-in deck splits a wire at a source"""
    out = dict(
        wires=[
            np.array([[0, 0, -2.5], [0, 0, 0.0]]),
            np.array([[0, 0, 0.0], [0, 0, 2.5]]),
        ],
        nsegs=11,
        node_gaps=[(1, "start", 1 + 0j)],
        junctions=[[(0, "end"), (1, "start")]],
        wavelength=10.4,
        wire_radius=0.001,
    )
    out.update(kw)
    return out


def test_a_feed_split_lands_on_its_quadrature_limit():
    """The two segments meeting at the split are coaxial and touching: the
    q = 8 product rule sat 8.4e-4 off the 128-point answer there; covered,
    the default order lands on it."""
    z8 = complex(np.ravel(BSplineSolver(**_split_dipole()).compute_impedance()[0])[0])
    z128 = complex(
        np.ravel(
            BSplineSolver(
                **_split_dipole(n_qp_pair=128, pair_order_ladder=())
            ).compute_impedance()[0]
        )[0]
    )
    assert abs(z8 - z128) / abs(z128) <= 1e-9, (z8, z128)


@pytest.mark.parametrize("name", ["HMatrixSolver", "ArrayBlockSolver"])
def test_the_iterative_operators_carry_the_correction(name):
    """The H-matrix folds the correction into its blocks, the array-block
    operator carries it as a sparse term: both read the dense Z back on
    the close deck (whose correction moves Z12 by 3 %)."""
    import momwire

    cls = getattr(momwire, name)
    ref = _z(BSplineSolver(**_deck(0.005)))
    got = _z(cls(**_deck(0.005), aca_tol=1e-10, solve_tol=1e-12))
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) <= 1e-7, (got, ref)
