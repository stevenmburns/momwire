"""momwire#2494: the edges of `bend_exact_kernel`'s region
(`_bend_exact_kernel.region_weight`).

A region with a hard edge is a kernel discontinuity of its own: a pair
crossing it switches between the fill's series and the exact kernel at once.
Measured here, as the relative jump |M_exact - M_base| / |M_base| of the
pair's moments (M0, M1) where the edge would sit, and as Zin across a
crossing:

- at rho = a and a small gap (the study's hard edge) the jump is 9 to 24 %
  of the pair's moment, h/a 3 down to 0.3, and Zin stepped by 9e-5 where two
  pairs crossed it. So the region blends there: the weight is C1 in the
  observer's position, and the same crossing is smooth;
- at the far cap (16 radii) the jump, weighted, is under 1e-5 of the pair's
  moment: below a printout's resolution, so the cap stays hard.
"""

import warnings

import numpy as np
import pytest

from momwire import RazorSolver
from momwire import _bend_exact_kernel as B
from momwire._bspline_kernels import _EK

pytestmark = pytest.mark.reach(1)

A = 0.01
LAM = 2.0
K = 2 * np.pi / LAM


@pytest.fixture(scope="module")
def solver():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RazorSolver(
            wires=[[[0, 0, -0.5], [0, 0, 0.5]]],
            nsegs=11,
            wire_radius=A,
            wavelength=LAM,
            extended_kernel=True,
            nec5_quadrature=True,
        )


def _jump(solver, rho, z, h):
    """The relative moment jump between the fill's extended kernel and the
    exact ring kernel at the surface point, per observer (rho, z) of one
    source segment [0, h] on the z axis."""
    sub = {
        "seg_p0": np.zeros((1, 3)),
        "seg_t": np.array([[0.0, 0.0, 1.0]]),
        "seg_h": np.array([h]),
        "seg_a": np.array([A]),
    }
    obs = np.stack([rho, np.zeros_like(rho), z], -1)
    ek = _EK(None, np.zeros(rho.size, np.int64), np.zeros(1, np.int64), None)
    M0, M1 = solver._seg_moments(obs, sub, K, ek=ek)
    n = rho.size
    ex = B.pair_moments(-z, np.full(n, h), np.hypot(rho, A), np.full(n, A), K)
    j0 = np.abs(ex[0] - M0[:, 0]) / np.abs(M0[:, 0])
    j1 = np.abs(ex[1] - M1[:, 0]) / np.abs(M1[:, 0])
    return np.maximum(j0, j1)


@pytest.mark.parametrize(
    "h_over_a,lo,hi", [(0.3, 0.2, 0.3), (1.0, 0.13, 0.22), (3.0, 0.08, 0.14)]
)
def test_a_hard_edge_at_rho_a_would_jump_by_a_tenth(solver, h_over_a, lo, hi):
    """Why the region blends in rho: the study's edge (rho = a, gap < 4a)
    sits where the series is far from the exact kernel."""
    h = h_over_a * A
    z = np.array([-1e-9 * A])
    worst = float(_jump(solver, np.array([A]), z, h).max())
    assert lo < worst < hi, worst


def test_the_far_cap_jump_is_below_a_printout(solver):
    gap = B.REGION_GAP_MAX * A * (1 - 1e-9)
    worst = 0.0
    for h_over_a in (0.1, 1.0, 3.0):
        h = h_over_a * A
        r_b = B.REGION_RHO * A * (B.REGION_GAP / B.REGION_GAP_MAX) ** B.REGION_TAPER
        rho = np.linspace(0.0, 2 * r_b, 21)
        w = B.region_weight(rho, np.full(rho.size, gap), np.full(rho.size, A))
        for z in (-gap, h + gap):
            j = _jump(solver, rho, np.full(rho.size, z), h)
            worst = max(worst, float(np.max(w * j)))
    assert worst < 1e-5, worst


def _steepest(n, rho_of, gap_of):
    t = np.linspace(0.0, 1.0, n + 1)
    w = B.region_weight(rho_of(t), gap_of(t), np.full(t.size, A))
    return float(np.max(np.abs(np.diff(w)))), w


@pytest.mark.parametrize("gap_over_a", [0.0, 2.0, 3.999, 4.0, 4.001, 8.0, 15.9])
def test_the_weight_is_continuous_in_rho_inside_the_cap(gap_over_a):
    """Lipschitz: doubling the sampling halves the largest step."""

    def rho(t):
        return 2.5 * A * t

    def gap(t):
        return np.full(t.size, gap_over_a * A)

    coarse, w = _steepest(2000, rho, gap)
    fine, _ = _steepest(4000, rho, gap)
    assert w[0] == 1.0 and w[-1] == 0.0
    assert fine < 0.51 * coarse + 1e-15, (coarse, fine)


@pytest.mark.parametrize("rho_over_a", [0.0, 0.05, 0.5, 1.0, 1.5])
def test_the_weight_is_continuous_in_the_gap_inside_the_cap(rho_over_a):
    def rho(t):
        return np.full(t.size, rho_over_a * A)

    def gap(t):
        return 15.99 * A * t

    coarse, _ = _steepest(2000, rho, gap)
    fine, _ = _steepest(4000, rho, gap)
    assert fine < 0.51 * coarse + 1e-15, (coarse, fine)


def test_the_weight_is_zero_at_the_cap():
    edge = B.region_weight(
        np.array([0.0]), np.array([B.REGION_GAP_MAX * A]), np.array([A])
    )
    assert edge[0] == 0.0


def _kinked(theta_deg, bend):
    t = np.radians(theta_deg)
    wire = [[0, 0, -0.5], [0, 0, 0], [0.5 * np.sin(t), 0, 0.5 * np.cos(t)]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = RazorSolver(
            wires=[wire],
            n_per_edge_per_wire=[[25, 25]],
            wire_radius=A,
            wavelength=2.2,
            feeds=[(0, 0.24, 1 + 0j)],
            extended_kernel=True,
            exact_kernel=True,
            nec5_quadrature=True,
            bend_exact_kernel=bend,
        )
        return complex(np.atleast_1d(s.compute_impedance()[0])[0])


def test_zin_is_smooth_where_a_pair_crosses_rho_a():
    """h = 2a; the centroid 1.5 h past the joint is rho = a off the other
    leg's last segment at sin(theta) = 1/3 (19.47 degrees), at a gap of
    2.8a. Under the study's hard edge Zin stepped there by 9e-5 of |Z|
    (0.0107 ohm over a 0.05 degree step whose trend is 0.017 ohm); blended,
    the second difference across it is the curvature's, 3.5e-7."""
    th = np.array([19.40, 19.45, 19.50, 19.55])
    z = np.array([_kinked(t, True) for t in th])
    d2 = np.abs(z[2] - 2 * z[1] + z[0]), np.abs(z[3] - 2 * z[2] + z[1])
    assert max(d2) / abs(z[1]) < 2e-6, d2
