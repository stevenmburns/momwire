"""Tent-basis (BSplineSolver degree=1) pinned-value regressions.

These pins are the surviving half of the TriangularSolver transfer-of-trust
tests (docs/triangular-retirement-plan.md). Before the retirement, every
value below was asserted equal to TriangularSolver's answer to ≤1e-8
relative on the same mesh — the two solvers are the SAME numerical scheme
(same tent basis, same quadratures, same assembly) whenever the delta-gap
feed lands on a mesh knot, which holds at even per-wire segment counts
(the parity antennaknobs enforces for d=1), at kink knots, and whenever
`feed_arclength` names a knot. The constants therefore ARE the retired
triangular solver's values; a drift here means the tent-basis pipeline
changed behavior, not that a tolerance was mis-guessed.

momwire#2471 is such a change, made on purpose: the same-edge remainder's k^2
term is in closed form now, where both solvers had it on an order-4 grid. Every
pin moved by 6e-7 to 3.9e-5 relative, onto its own same-edge order 16 to 8e-10;
the old grid at order 32 sits 50 to 80 times nearer the new value than the old.
So the constants are the retired solver's scheme with that error removed.

The one convention difference triangular had: for a feed arclength BETWEEN
knots (odd nsegs, midpoint feed) it snapped to the nearest interior knot,
while bspline excites the exact arclength by splitting the delta-gap
across the two straddling tents (a poor representation on a linear basis —
snap-or-even-N is the better choice, and the last test pins the gap so
the convention difference stays visible).
"""

import numpy as np
import pytest

from momwire.bspline import BSplineSolver

from test_momwire import _fandipole_two_band_sim

HD = 0.962 * 22 / 4

# Relative gate: the pins were recorded at solve-order-roundoff agreement
# with the retired TriangularSolver; 1e-6 leaves room for BLAS/OMP
# reduction-order jitter across machines while still catching any real
# change in quadrature, assembly, or feed handling.
RTOL = 1e-6


def _z(wires, nsegs, **kw):
    z, _ = BSplineSolver(wires=wires, nsegs=nsegs, degree=1, **kw).compute_impedance()
    return z


@pytest.mark.parametrize(
    "half,nsegs,z_pin",
    [
        (5.29, 20, 69.069410 - 20.347880j),  # resonant 0.481λ
        (5.29, 40, 69.403093 - 19.237809j),
        (2.65, 20, 11.984893 - 942.536367j),  # short 0.24λ (big |X|)
        (2.65, 40, 11.965806 - 941.021773j),
    ],
)
def test_d1_dipole_pinned(half, nsegs, z_pin):
    wires = [np.array([[0.0, 0.0, -half], [0.0, 0.0, half]])]
    z = _z(wires, nsegs)
    assert abs(z - z_pin) <= RTOL * abs(z_pin), f"z={z} pin={z_pin}"


def test_d1_two_wire_yagi_pinned():
    refl = 1.05 * HD
    wires = [
        np.array([[0.0, 0.0, -HD], [0.0, 0.0, HD]]),
        np.array([[-2.2, 0.0, -refl], [-2.2, 0.0, refl]]),
    ]
    z = _z(wires, 20)
    z_pin = 27.793045 + 2.328113j
    assert abs(z - z_pin) <= RTOL * abs(z_pin), f"z={z}"


def test_d1_v_dipole_pinned():
    c30, s30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
    wires = [
        np.array(
            [[-HD * c30, 0.0, HD * s30], [0.0, 0.0, 0.0], [HD * c30, 0.0, HD * s30]]
        )
    ]
    z = _z(wires, 10)
    # momwire#743: cross-edge default 4 -> 8. Re-pinned, not relaxed — the
    # cross-edge ladder at this mesh converges monotonically (steps 0.291,
    # 0.111, 0.055, 0.031, 0.019, 0.013 for q=2..8), so q=8 sits ~10x closer
    # to the quadrature limit than q=4 did. A V-dipole is all cross-edge
    # pairs at the apex, which is why it moves at all.
    # momwire#2296: the apex's touching pairs now take the graded rule, which
    # lands on the q -> 128 limit (53.6316575067 - 32.7803069892j) to 8.9e-10;
    # the q = 8 product rule sat 6.2e-4 off it. Was 53.632833 - 32.819371j.
    # momwire#2471: was 53.631658 - 32.780307j.
    z_pin = 53.631689 - 32.779724j
    assert abs(z - z_pin) <= RTOL * abs(z_pin), f"z={z}"


def test_d1_pec_ground_pinned():
    wires = [np.array([[-HD, 0.0, 7.0], [HD, 0.0, 7.0]])]
    z = _z(wires, 20, ground_z=0.0)
    z_pin = 93.328770 - 12.162287j
    assert abs(z - z_pin) <= RTOL * abs(z_pin), f"z={z}"


def test_d1_fandipole_k3_junctions_pinned():
    wavelength = 299_792_458.0 / 14.3e6
    z, _ = _fandipole_two_band_sim(
        20, wavelength, solver_cls=BSplineSolver, degree=1
    ).compute_impedance()
    # momwire#743, as above: ladder steps 0.119 (q=4->6) and 0.044 (6->8),
    # monotone, so the new value is the better one.
    # momwire#2296: the junctions' touching pairs on the graded rule land on
    # the q -> 128 limit (60.3379231236 - 0.6108822520j) to 5e-13; the q = 8
    # product rule sat 7.9e-4 off it. Was 60.333917 - 0.658639j.
    # momwire#2471: was 60.337923 - 0.610882j.
    z_pin = 60.337946 - 0.610672j
    assert abs(z - z_pin) <= 10 * RTOL * abs(z_pin), f"z={z}"


def test_d1_multifeed_y_matrix_pinned():
    wires = [
        np.array([[0.0, 0.0, -HD], [0.0, 0.0, HD]]),
        np.array([[3.0, 0.0, -HD], [3.0, 0.0, HD]]),
    ]
    feeds = [(0, None, 1.0), (1, None, 1.0 + 0.5j)]
    Y = BSplineSolver(wires=wires, nsegs=20, degree=1, feeds=feeds).compute_y_matrix()
    assert abs(Y[0, 0] - (0.02086365 + 0.02461794j)) < 1e-7
    assert abs(Y[0, 1] - (-0.01344622 - 0.02291775j)) < 1e-7
    assert abs(Y[0, 1] - Y[1, 0]) < 1e-10  # reciprocity


def test_d1_swept_pinned():
    wires = [np.array([[0.0, 0.0, -HD], [0.0, 0.0, HD]])]
    k0 = 2 * np.pi / 22
    k_array = np.linspace(0.9 * k0, 1.1 * k0, 7)
    zs = BSplineSolver(wires=wires, nsegs=20, degree=1).compute_impedance_swept(k_array)
    for got, pin in [
        (zs[0], 50.602767 - 180.304963j),
        (zs[-1], 94.257418 + 139.986931j),
    ]:
        assert abs(got - pin) <= RTOL * abs(pin), f"got={got} pin={pin}"


def test_d1_odd_nsegs_feed_convention():
    """At odd nsegs with a midpoint feed the delta-gap falls BETWEEN knots.
    The retired TriangularSolver snapped it to the nearest interior knot;
    bspline excites the exact arclength. Pin both numbers so the
    convention difference stays visible: the knot-fed value equals the
    old triangular answer, the midpoint-fed value is the (worse-
    conditioned) between-knots excitation. Callers wanting triangular-
    compatible results at odd N must feed at a knot (or use even N —
    which antennaknobs' parity coercion already guarantees).
    """
    half, nsegs = 2.65, 21
    wires = [np.array([[0.0, 0.0, -half], [0.0, 0.0, half]])]
    h = 2 * half / nsegs
    knot_arc = round(half / h) * h
    z_knot = _z(wires, nsegs, feed_arclength=knot_arc)
    z_mid = _z(wires, nsegs)
    pin_knot = (
        11.989310 - 944.750630j
    )  # retired triangular's snap: 11.989311 - 944.752814j
    pin_mid = 13.238608 - 992.754667j
    assert abs(z_knot - pin_knot) <= RTOL * abs(pin_knot), f"z={z_knot}"
    assert abs(z_mid - pin_mid) <= RTOL * abs(pin_mid), f"z={z_mid}"
    assert abs(z_knot - z_mid) > 1e3 * RTOL * abs(pin_knot)
