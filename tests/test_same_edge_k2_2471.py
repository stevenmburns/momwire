"""bs2's same-edge k^2 term in closed form (momwire#2471).

The remainder's Gauss-Legendre grid cannot see the |t| kink of its k^2 term on
a thin segment, and left about 7e-6 of Z there at the default order. These
hold the closed form to a converged integral, the C++ twin to the numpy
reference, every fill route to the closed form (by counting the pairs it
moved, not by agreement alone), and the two dipoles of the issue to the value
the grid only reaches at high order.
"""

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _bspline_kernels as bk
from momwire import _bspline_same_edge_k2 as k2
from momwire import bspline as bs
from momwire._accel import acc
from momwire._quadrature import leggauss

H_OVER_A = (0.5, 1.0, 3.0, 10.0, 50.0, 300.0, 1000.0)


def _rule(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _reference(hi, hj, c, a, max_d, ek):
    """The k^2 moments by nested quadrature that resolves the kink: the
    source integral is cut at the kink and graded towards it by powers of
    two, down past the radius. No closed form, and none of the code under
    test."""
    nd = max_d + 1
    t, w = _rule(20)
    # observer panels graded to both ends, where the source's own cut lands
    steps = np.concatenate([[0.0], 2.0 ** np.arange(-14, 0)])
    cuts = hi * np.unique(np.concatenate([steps, 1.0 - steps]))
    out = np.zeros((nd, nd))
    for lo, up in zip(cuts[:-1], cuts[1:]):
        for u, wu in zip(lo + (up - lo) * t, (up - lo) * w):
            kink = u - c  # v where t = v - u + c = 0
            r = a * 2.0 ** np.arange(-3, 30)
            marks = np.concatenate([[0.0, hj, kink], kink - r, kink + r])
            marks = np.unique(marks[(marks >= 0.0) & (marks <= hj)])
            v = (marks[:-1, None] + np.diff(marks)[:, None] * t).ravel()
            wv = (np.diff(marks)[:, None] * w).ravel()
            d = (v - u) + c
            R = np.sqrt(d * d + a * a)
            f = R + (a * a / (2 * R) - a**4 / (4 * R**3) if ek else 0.0)
            inner = np.array([np.sum(wv * f * v**q) for q in range(nd)])
            out += wu * np.outer(u ** np.arange(nd), inner)
    return out


@pytest.mark.parametrize("ek", [False, True])
@pytest.mark.parametrize("h_over_a", H_OVER_A)
@pytest.mark.parametrize(
    "hi, hj, c", [(1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (0.4, 1.0, 0.4)]
)
def test_closed_form_is_the_integral(ek, h_over_a, hi, hj, c):
    a = 1.0 / h_over_a
    got = k2.k2_exact_moments(hi, hj, c, a, 3, ek)
    ref = _reference(hi, hj, c, a, 3, ek)
    np.testing.assert_allclose(got, ref, rtol=3e-11)


@pytest.mark.parametrize("ek", [False, True])
def test_f_is_the_remainders_k2_term(ek):
    """f is what the remainder's own kernel holds at order k^2: the real part
    of 4 pi G / k^2 as k -> 0, over R from a to 100 a."""
    a, k = 1.0, 1e-4
    R = np.geomspace(1.0, 100.0, 25)
    spec = bk._EK(a=None, group_i=None, group_j=None)
    G = (
        bk._ek_reg_kernel(R, bk._ek_radius(spec, a), k)
        if ek
        else bk._expm1_neg_jkR(k, R) / (4 * np.pi * R)
    )
    f = R + (a * a / (2 * R) - a**4 / (4 * R**3) if ek else 0.0)
    np.testing.assert_allclose(G.real / k**2, -f / (8 * np.pi), rtol=2e-5)


def _dense(arc, a, k, max_d, n_qp, ek):
    spec = bk._EK(a=None, group_i=None, group_j=None) if ek else None
    return bk._seg_seg_reg_moments(arc, a, k, max_d, n_qp, ek=spec)


@pytest.mark.parametrize("ek", [False, True])
@pytest.mark.parametrize("max_d", [1, 2, 3])
@pytest.mark.parametrize("kh", [1e-3, 0.03, 0.3, 1.0])
def test_order_4_reads_what_a_high_order_reads(ek, max_d, kh):
    """Every basis degree, both kernels, h/a 0.5 to 1000: the order-4 block
    agrees with the order-32 one, relative to the moment's largest static
    plus remainder entry. On main the worst is 6e-4 (kh)^2."""
    arc = np.arange(7, dtype=float)
    spec = bk._EK(a=None, group_i=None, group_j=None) if ek else None
    for h_over_a in H_OVER_A:
        a = 1.0 / h_over_a
        lo = _dense(arc, a, kh, max_d, 4, ek)
        hi = _dense(arc, a, kh, max_d, 32, ek)
        st = bk._seg_seg_static_moments(arc, a, max_d=max_d, ek=spec)
        scale = np.abs(st + hi).max(axis=(2, 3), keepdims=True)
        err = (np.abs(lo - hi) / scale).max()
        assert err <= 4e-6 * kh**2, (h_over_a, err)


@pytest.mark.skipif(acc is None, reason="no accelerator")
@pytest.mark.parametrize("ek", [False, True])
@pytest.mark.parametrize("k", [0.3, 0.9 - 0.4j])
@pytest.mark.parametrize("graded", [False, True])
def test_cpp_twin(monkeypatch, ek, k, graded):
    if ek and isinstance(k, complex) and graded:
        pytest.skip("covered by the uniform case")
    arc = np.cumsum(np.r_[0.0, 1.3 ** np.arange(6)]) if graded else np.arange(7.0)
    for a in (2.0, 0.3, 1e-3):
        for max_d in (1, 2, 3):
            fast = _dense(arc, a, k, max_d, 4, ek)
            with monkeypatch.context() as m:
                m.setattr(bk, "_HAVE_SAME_EDGE_K2_ACCEL", False)
                ref = _dense(arc, a, k, max_d, 4, ek)
            assert np.abs(fast - ref).max() <= 1e-14 * np.abs(ref).max()


def test_a_scattered_window_reads_the_whole_edges_values():
    """A pair's moments do not depend on the window it was asked for in,
    consecutive columns or not."""
    arc = np.arange(10) * 0.05
    sq = bk._seg_seg_reg_moments(arc, 1e-3, 3.0, 2, 4)
    rows, cols = np.array([1, 2, 6]), np.array([0, 2, 3, 5, 7, 8])
    geo = bk._seg_seg_reg_geometry_pairs(
        bk._seg_seg_reg_nodes(arc, 2, 4), 1e-3, 4, rows, cols
    )
    got = bk._seg_seg_reg_moments_from_geometry(geo, 3.0)
    np.testing.assert_allclose(got, sq[:, :, rows[:, None], cols], rtol=1e-12)


def test_outside_the_served_range_the_grid_stands():
    """A segment a quarter of the radius long, and a radius of zero, keep the
    grid's sum to the bit."""
    arc = np.arange(5, dtype=float)
    for a in (4.001, 0.0):
        J = np.ones((1, 3, 3, 4, 4), dtype=complex)
        t, w = _rule(4)
        idx = np.arange(4)
        for add in (k2.add_k2, acc.same_edge_k2_add) if acc else (k2.add_k2,):
            assert add(J, np.array([0.3 + 0j]), arc, idx, idx, a, True, t, w, True) == 0
            assert np.all(J == 1.0)


# ---------------------------------------------------------------------------
# Z
# ---------------------------------------------------------------------------


def _dipole(a, n, **kw):
    return BSplineSolver(
        **{
            "wires": [np.array([[0, 0, -0.25], [0, 0, 0.25]])],
            "n_per_edge_per_wire": [[n]],
            "wavelength": 1.0,
            "wire_radius": a,
            "feeds": [(0, 0.25, 1.0 + 0j)],
            "extended_kernel": True,
            "degree": 2,
            **kw,
        }
    )


def _z(solver):
    return complex(np.atleast_1d(solver.compute_impedance()[0])[0])


def test_the_issues_dipoles():
    """78.23936 on main against 78.24003 at order 32; the grid itself was
    still 1.3e-7 short there. Each is now its own limit at order 4."""
    thin = _z(_dipole(1e-4, 6))
    assert thin.real == pytest.approx(78.24004, abs=1e-5)
    for a, n in ((1e-4, 6), (1e-3, 10), (1e-3, 6)):
        z4 = _z(_dipole(a, n))
        for q in (16, 32):
            zq = _z(_dipole(a, n, n_qp_pair_same_edge=q))
            assert abs(z4 - zq) <= 2e-8 * abs(zq)


def test_without_it_the_grid_converges_to_the_same_value(monkeypatch):
    """The reference that owes the closed form nothing: with the term left to
    the grid, orders 4, 16 and 32 approach the order-4 answer above."""
    z = _z(_dipole(1e-4, 6))
    monkeypatch.setattr(bk, "_SAME_EDGE_K2", False)
    gaps = [
        abs(_z(_dipole(1e-4, 6, n_qp_pair_same_edge=q)) - z) / abs(z)
        for q in (4, 16, 32)
    ]
    assert gaps[0] > 5e-6
    assert gaps[0] > 10 * gaps[1] > 20 * gaps[2]
    assert gaps[2] < 3e-7


def _moved(fn):
    before = acc.same_edge_k2_pairs()
    z = fn()
    return z, acc.same_edge_k2_pairs() - before


_SOIL = {"ground_z": 0.0, "ground_eps": (13.0, 0.005), "ground_model": "sommerfeld"}


def _routes():
    yield "tensor", {}, 1e-12
    yield "chunked", {"swept_mem_mb": 1}, 1e-9
    yield "pair_reuse", {"pair_reuse": True, "swept_mem_mb": 1}, 1e-9


@pytest.mark.skipif(acc is None, reason="no accelerator")
@pytest.mark.parametrize("route, kw, tol", list(_routes()), ids=lambda v: str(v)[:12])
def test_each_fill_route_carries_it(route, kw, tol):
    """Each free-space route moves pairs in C++, and reads the tensor
    route's answer. A route that missed the term would be 1e-6 away."""
    n = 240  # past a 1 MB tensor budget
    base = {"wires": [np.array([[0, 0, -2.0], [0, 0, 2.0]])], "feeds": [(0, 2.0, 1.0)]}
    ref = _z(_dipole(1e-3, n, **base))
    banded = bs.SAME_EDGE_BANDED_EDGES
    solver = _dipole(1e-3, n, **base, **kw)
    z, moved = _moved(lambda: _z(solver))
    assert moved >= 3 * n - 2, route
    # which fill ran: the chunked one's banded fixup, or a plan's class values
    assert bs.SAME_EDGE_BANDED_EDGES - banded == (route == "chunked")
    assert bool(getattr(solver, "pair_reuse_served", None)) == (route == "pair_reuse")
    assert abs(z - ref) <= tol * abs(ref)


@pytest.mark.skipif(acc is None, reason="no accelerator")
def test_the_sweep_carries_it():
    s = _dipole(1e-3, 10)
    ks = np.array([0.9, 1.0, 1.1]) * 2 * np.pi
    swept, moved = _moved(lambda: np.asarray(s.compute_impedance_swept(ks)[0]).ravel())
    assert moved >= 3 * 10 - 2
    for k, z in zip(ks, swept):
        one = _z(_dipole(1e-3, 10, wavelength=2 * np.pi / k))
        assert abs(z - one) <= 1e-9 * abs(one)


@pytest.mark.skipif(acc is None, reason="no accelerator")
def test_a_buried_wire_carries_it_at_its_complex_k():
    """Below the plane k is the soil's. Order 4 reads order 16, and the
    grid alone does not."""
    kw = {
        "wires": [np.array([[-0.05, 0, -0.1], [0.05, 0, -0.1]])],
        "feeds": [(0, 0.05, 1.0 + 0j)],
        "extended_kernel": False,
        **_SOIL,
    }
    z4, moved = _moved(lambda: _z(_dipole(1e-4, 4, **kw)))
    assert moved >= 3 * 4 - 2
    z16 = _z(_dipole(1e-4, 4, n_qp_pair_same_edge=16, **kw))
    assert abs(z4 - z16) <= 1e-7 * abs(z16)


@pytest.mark.skipif(acc is None, reason="no accelerator")
def test_the_exact_kernel_still_replaces_the_block_whole(monkeypatch):
    """The exact ring kernel takes the fill's moments back out through the
    same routine and puts its own in, so the term cancels: a fat wire under
    it does not move past rounding."""
    kw = {"exact_kernel": True}
    z = _z(_dipole(5e-3, 20, **kw))
    monkeypatch.setattr(bk, "_SAME_EDGE_K2", False)
    assert abs(_z(_dipole(5e-3, 20, **kw)) - z) <= 1e-11 * abs(z)
