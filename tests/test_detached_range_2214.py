"""The transmitted family past 2 free-space wavelengths (momwire#2214).

A detached buried deck (wires above and below the interface, no junction in
the plane) whose above/below pairs reach farther than 2 λ0 from a buried
source's ground projection used to be refused by bs2, sg and sinusoidal while
razor2p served it. The table's cap is now 8 λ0, the old 2 λ0 cap stays an
EDGE (a bucket edge, the switch to the finer θ step, the anchors' cap), and
the rows past it are gated against direct integrals in
`test_sommerfeld_transmitted.py`'s whole-rectangle test at the new cap.

Measured, `scratch/2214-detached-range/`: per-surface relative error past the
edge ≤ 2.2e-4 at Δθ = 1.5° (5.9e-3 at the shipped 3°); every printout inside
the old cap byte-identical, the (1.953, 2] bucket band included.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, SinusoidalGalerkinSolver
from momwire import _below_geometry as _bg
from momwire import _below_interface as bi
from momwire import _sommerfeld_transmitted as trans
from momwire import _transmitted_anchors as anchors
from momwire._sommerfeld import _GRID_CACHE

C0 = 299792458.0
EPS0 = 8.8541878128e-12
F = 7.1e6
WL = C0 / F
K2 = 2.0 * math.pi / WL
OMEGA = 2.0 * math.pi * F
SOIL = complex(13.0, -0.005 / (OMEGA * EPS0))
K_M = trans.k_medium(SOIL, K2)
GROUND = dict(ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld")


def _plan(x_above):
    """`serve_plan` for one above point 2 m up at horizontal range `x_above`
    from two buried points 0.3 m down at the origin."""
    above = np.array([(x_above, 0.0, 2.0), (x_above, 1.0, 2.0)])
    below = np.array([(0.0, 0.0, -0.3), (1.0, 0.0, -0.3)])
    seg = np.zeros((1, 3))
    return bi.serve_plan(
        0.0,
        seg,
        seg,
        np.arange(1),
        above,
        below,
        K2,
        K_M,
        crossing=False,
        pair_extents=_bg.pair_extents_below,
    )


def test_the_cap_is_eight_air_wavelengths_and_the_old_one_an_edge():
    assert trans._R_CAP_LAMBDA_P == 8.0
    assert trans._R_EDGE_LAMBDA_P == 2.0
    assert trans._DTH_FAR_DEG == 1.5
    assert trans._DTH_DEG == 3.0


@pytest.mark.parametrize("wl", [2.5, 5.0, 7.9])
def test_a_detached_pair_past_the_old_cap_is_planned(wl):
    plan = _plan(wl * WL)
    assert plan["r_cross_max"] / WL == pytest.approx(wl, rel=2e-3)


def test_past_the_new_cap_the_refusal_names_both_numbers():
    with pytest.raises(ValueError) as ei:
        _plan(8.2 * WL)
    msg = str(ei.value)
    assert msg.startswith("this deck's cross-medium pairs reach an observer radius")
    assert "(8.2 free-space wavelengths)" in msg
    assert f"past the {8.0 * WL:.6g} m (8 free-space wavelengths)" in msg
    assert "range past this cap has not been measured" in msg


def test_inside_the_edge_the_bucketing_is_the_old_caps_to_the_bit():
    """(1.953, 2] λ0 is the band the old cap clamped: key 1.25^4 = 2.44, table
    to exactly 2 λ0 on the 3° lattice. Without the edge a deck there would
    build to 2.44 on the 1.5° lattice and every printout in the band would
    move."""
    lam_p = WL
    for r_wl in (1.96, 2.0):
        key, top = trans.r_bucket(r_wl * lam_p, lam_p)
        assert key == 1.25**4
        assert top == 2.0
        _rmin, rmax, _th = trans.grid_extent(K2, r_wl * lam_p, 0.3)
        assert rmax == 2.0 * lam_p
        assert trans.theta_step_deg(rmax, lam_p) == 3.0
    key, top = trans.r_bucket(1.9 * lam_p, lam_p)
    assert key == top == 1.25**3
    key, top = trans.r_bucket(2.0001 * lam_p, lam_p)
    assert key == top == 1.25**4
    assert trans.theta_step_deg(top * lam_p, lam_p) == 1.5
    key, top = trans.r_bucket(7.9 * lam_p, lam_p)
    assert (key, top) == (1.25**10, 8.0)


@pytest.mark.parametrize(
    "r_wl,top,n_th_step",
    [(1.97, 2.0, 3.0), pytest.param(2.1, 1.25**4, 1.5, marks=pytest.mark.slow)],
)
def test_the_cached_grid_is_tabulated_to_the_bucket_on_its_own_theta_step(
    r_wl, top, n_th_step
):
    _GRID_CACHE.clear()
    g = trans.get_grid_below_above(SOIL, K2, r_wl * WL, 0.3, 0.3, OMEGA)
    _GRID_CACHE.clear()
    assert g.r_max == top * WL
    n_int = max(round((90.0 - math.degrees(g.th_min)) / n_th_step), 4)
    assert g.n_th == n_int + 1


def test_the_anchors_keep_the_old_cap_and_the_exact_grid_serves_past_it():
    """The frequency blend was measured inside 2 λ0 only."""
    anchors.reset()
    try:
        assert (
            anchors.get_grid(SOIL, K2, 3.0 * WL, 0.3, 0.3, OMEGA, trans._MU0, r_min=0.2)
            is None
        )
    finally:
        anchors.reset()


def _detached(cls, x, buried=True):
    """A half-wave dipole 2 m up whose centre sits `x` metres along the
    ground from a 5 m wire 0.3 m deep: the farthest above/below pair is
    about `x` out."""
    hw = 0.25 * WL * 0.95
    wires = [np.array([(x, -hw, 2.0), (x, hw, 2.0)])]
    npe = [[21]]
    if buried:
        wires.append(np.array([(-2.5, 0.0, -0.3), (2.5, 0.0, -0.3)]))
        npe.append([5])
    return cls(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=[(0, 0.5, 1 + 0j)],
        wavelength=WL,
        wire_radius=0.001,
        **GROUND,
    )


@pytest.mark.parametrize(
    "cls",
    [BSplineSolver, pytest.param(SinusoidalGalerkinSolver, marks=pytest.mark.slow)],
    ids=["bs2", "sg"],
)
def test_bs2_and_sg_serve_a_detached_deck_at_three_wavelengths(cls):
    """Refused before momwire#2214. The coupling of a 5 m buried wire to a
    dipole 3 λ0 off is milliohms (razor2p reads 6e-9 ohm), so the gate is
    that it serves and that the buried wire moves the answer by milliohms,
    not that it matches a reference to a digit it does not have."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z_far = complex(_detached(cls, 3.0 * WL).compute_impedance()[0])
        z_none = complex(_detached(cls, 3.0 * WL, buried=False).compute_impedance()[0])
    assert np.isfinite(z_far)
    assert abs(z_far - z_none) < 1e-2
