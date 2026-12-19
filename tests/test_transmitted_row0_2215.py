"""The transmitted table's θ = 0 row and the lattice that holds it
(momwire#2215).

On and near the interface the transmitted surface carries the LOWER
medium's own lateral wave, e^{−jk_m ρ}, besides the air one the table's
divide-out flattens. On the shipped fixed lattice (Δln R = 0.1, Δθ = 3°)
that wave was under-resolved inside the shipped domain: soil C at 28.4 MHz,
|z′| = 0.3 m, read 7.3e-2 against direct quadrature at an ln R mid-cell of
the θ = 0 row at 1.72 λ_p, past the family's own 1e-3 bar (G-U3-8). The
lattice is now sized per grid from a bound on that wave
(`r_subdivision`, `theta_subdivision`); these gates hold the bar where the
old lattice missed it and pin the sizing's contract.

THE METRIC is G-U3-8's per-surface relative error with one change, named:
the denominator is floored at 1e-3 of that surface's own maximum over the
scored line (and 1e-8 of its maximum over the whole scored set, for the
θ = 90° row where some surfaces vanish identically), so a surface passing
through a deep null (soil A's TrhoH at 2.4e-4 of its row's scale at 28 MHz,
where the interpolant's error is 3.3e-7 of scale) is scored of its scale
there rather than against a vanishing quantity. The lateral wave's misses
were at 1e-2 to 1 of scale, so the floor cannot hide them.

The reference is `t_surfaces_direct` at the scored point itself: the same
contour the table's nodes are filled by, run at the mid-cell, so the only
difference measured is the interpolant's.
"""

import math

import numpy as np
import pytest

from momwire import _sommerfeld_transmitted as trans

C0 = 299792458.0
EPS0 = 8.8541878128e-12
KEYS = trans._SURF_KEYS_T
BAR = 1e-3
NULL_FLOOR = 1e-3
GLOBAL_FLOOR = 1e-8


def medium(eps_r, sigma, f_mhz):
    om = 2.0 * math.pi * f_mhz * 1e6
    return complex(eps_r, -sigma / (om * EPS0)), om / C0, om


def worst_rel(got, ref, shape, axis):
    """Per-surface relative error with the null floor, worst over surfaces.
    `axis` is the axis of `shape` the floor's maximum is taken along (the
    scored line)."""
    err = np.zeros(shape)
    for k in KEYS:
        a = np.abs(np.asarray(ref[k])).reshape(shape)
        d = np.abs(np.asarray(got[k]) - np.asarray(ref[k])).reshape(shape)
        floor = np.maximum(
            NULL_FLOOR * a.max(axis=axis, keepdims=True), GLOBAL_FLOOR * a.max()
        )
        err = np.maximum(err, d / np.maximum(a, floor))
    return err


def r_midcells(grid, lam_p, theta_rows):
    """Every ln R half-step mid-cell from 0.01 λ_p to the top, on the named
    θ rows (indices). Below 0.01 λ_p is G-U3-8's near band, pinned there."""
    lnr = grid.lnr0 + grid.dlnr * np.arange(grid.n_r)
    mid = np.exp(0.5 * (lnr[:-1] + lnr[1:]))
    mid = mid[(mid >= max(grid.r_min, 0.01 * lam_p)) & (mid <= grid.r_max)]
    th = grid.th0 + grid.dth * np.asarray(theta_rows)
    return np.meshgrid(mid, th, indexing="ij")


def theta_midcells(grid, lam_p, th_max_deg, r_every):
    """Every θ half-step mid-cell up to `th_max_deg`, on every `r_every`-th
    ln R node from 0.01 λ_p to the top."""
    rn = np.exp(grid.lnr0 + grid.dlnr * np.arange(grid.n_r))
    rn = rn[(rn >= max(grid.r_min, 0.01 * lam_p)) & (rn <= grid.r_max)][::r_every]
    thn = grid.th0 + grid.dth * np.arange(grid.n_th)
    tm = 0.5 * (thn[:-1] + thn[1:])
    tm = tm[tm <= math.radians(th_max_deg)]
    return np.meshgrid(rn, tm, indexing="ij")


def score(grid, et, kp, om, zp, R, T, axis):
    got = grid.eval(R.ravel(), T.ravel(), -zp)
    ref = trans.t_surfaces_direct(
        et,
        kp,
        np.maximum((R * np.cos(T)).ravel(), 0.0),
        np.maximum((R * np.sin(T)).ravel(), 0.0),
        -zp,
        rtol=1e-9,
        omega=om,
    )
    return worst_rel(got, ref, R.shape, axis)


# ----------------------------------------------------------------------
# The issue's cell, inside the shipped 2 λ_p domain
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def soil_c_28():
    """Soil C (5, 1 mS/m) at 28.4 MHz, one rung at |z′| = 0.3 m, tabulated to
    the 2 λ_p edge every ordinary deck's table stops at — the worst cell of
    the #2214 survey on the θ = 0 row (7.3e-2 on the shipped lattice)."""
    et, kp, om = medium(5.0, 0.001, 28.4)
    lam = 2.0 * math.pi / kp
    grid = trans.TransmittedGrid(et, kp, 2.0 * lam, 0.3, 0.3, rtol=1e-9, omega=om)
    return grid, (et, kp, om, lam)


def test_the_theta0_row_holds_the_bar_at_28mhz(soil_c_28, record_property):
    """Every ln R mid-cell of the bottom row (the observer on the interface;
    this grid's grazing floor is exactly 0) against direct quadrature."""
    grid, (et, kp, om, lam) = soil_c_28
    assert grid.th_min == 0.0
    R, T = r_midcells(grid, lam, [0])
    err = score(grid, et, kp, om, 0.3, R, T, axis=0)
    i = int(np.argmax(err[:, 0]))
    record_property("row0_worst", float(err.max()))
    record_property("row0_at_R_wl", float(R[i, 0] / lam))
    assert err.max() <= BAR, (
        f"theta = 0 row reads {err.max():.3e} at R = {R[i, 0] / lam:.3f} lambda_p"
    )


def test_the_near_interface_theta_cells_hold_the_bar_at_28mhz(soil_c_28):
    """The same wave across the θ axis: every θ mid-cell under 15° (it read
    1.2e-2 at 1.5° on the 3° step) on every shipped-step R node."""
    grid, (et, kp, om, lam) = soil_c_28
    R, T = theta_midcells(grid, lam, 15.0, getattr(grid, "r_subdiv", 1))
    err = score(grid, et, kp, om, 0.3, R, T, axis=1)
    i, j = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= BAR, (
        f"theta mid-cell reads {err.max():.3e} at R = {R[i, j] / lam:.3f} "
        f"lambda_p, theta = {math.degrees(T[i, j]):.2f} deg"
    )


# ----------------------------------------------------------------------
# The sizing's contract
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "eps_r, sigma, f_mhz, r_top, want",
    [
        # the buried goldens' cells: soil A at 7.15 MHz, soil A / B at 7 MHz
        (13.0, 0.005, 7.15, 2.0, (3, 1)),
        (13.0, 0.005, 7.0, 2.0, (3, 1)),
        (20.0, 0.03, 7.0, 2.0, (2, 1)),
        # the issue's cell, and the extremes of the sweep
        (5.0, 0.001, 28.4, 2.0, (7, 5)),
        (3.0, 0.0001, 28.4, 8.0, (16, 13)),
        (80.0, 0.01, 30.0, 2.0, (20, 15)),
    ],
)
def test_the_subdivisions_are_pinned(eps_r, sigma, f_mhz, r_top, want):
    """The closed form's answer on named cells. Every buried printout reads
    these lattices, so a change here moves bytes: make it deliberately,
    regenerate the goldens, and re-run the slow domain sample below."""
    et, kp, om = medium(eps_r, sigma, f_mhz)
    lam = 2.0 * math.pi / kp
    got = (
        trans.r_subdivision(et, kp, r_top * lam),
        trans.theta_subdivision(et, kp, r_top * lam),
    )
    assert got == want


@pytest.mark.parametrize("r_top", [0.5, 2.0, 8.0])
def test_a_refined_lattice_holds_every_shipped_node(r_top):
    """An integer subdivision: the refined ln R axis contains every node of
    the shipped one (so `r_min_bucket`'s whole-step coincidence still holds),
    and the subdivision never falls as the reach grows."""
    et, kp, om = medium(5.0, 0.001, 28.4)
    lam = 2.0 * math.pi / kp
    n = trans.r_subdivision(et, kp, r_top * lam)
    assert n >= trans.r_subdivision(et, kp, 0.5 * r_top * lam) >= 1
    shipped = np.arange(0, 40) * trans._R_STEP_LOG
    refined = np.arange(0, 40 * n) * (trans._R_STEP_LOG / n)
    assert np.allclose(refined[::n], shipped, rtol=0, atol=1e-12)


def test_the_issues_cell_is_refined_on_both_axes(soil_c_28):
    grid, (et, kp, om, lam) = soil_c_28
    assert grid.r_subdiv > 1 and grid.th_subdiv > 1
    assert grid.dlnr == trans._R_STEP_LOG / grid.r_subdiv


@pytest.mark.skipif(
    not trans._HAVE_TRANSMITTED_FILLS_ACCEL, reason="no C++ transmitted fills"
)
def test_the_executables_lay_the_same_refined_lattice():
    """The executables' `TransmittedGrid` (`make_grid`) takes the same
    subdivision on both axes: same rows, same step, same θ lattice."""
    from momwire._accel import acc

    if not hasattr(acc, "transmitted_grid_core"):
        pytest.skip("accelerator built without the near-buried hooks")
    et, kp, om = medium(5.0, 0.001, 28.4)
    lam = 2.0 * math.pi / kp
    g = trans.TransmittedGrid(et, kp, 0.3 * lam, 0.3, 0.3, rtol=1e-9, omega=om)
    c = acc.transmitted_grid_core(et, kp, 0.3 * lam, 0.3, 0.3, om, trans._MU0, None)
    assert g.r_subdiv > 1 and g.th_subdiv > 1
    assert (c["n_r"], c["dlnr"], c["lnr0"]) == (g.n_r, g.dlnr, g.lnr0)
    assert (c["n_th"], c["dth"], c["th0"]) == (g.n_th, g.dth, g.th0)
    np.testing.assert_allclose(np.asarray(c["vals"]), g._vals, rtol=1e-12, atol=0)


def test_the_anchors_decline_a_refined_request():
    """The frequency anchors' metres lattice is on the shipped steps, so a
    request whose exact grid is refined is declined and the exact grid
    serves it (a blend would carry the coarse lattice's error through).

    The TRIPWIRE for `DECLINED_2215` in the two anchors test files: the day
    the anchors carry the subdivision this fails, and their blend tests
    come back."""
    from momwire import _transmitted_anchors as anchors

    et, kp, om = medium(5.0, 0.001, 28.4)
    before = anchors.STATS["declined"]
    got = anchors.get_grid(et, kp, 10.0, 0.3, 0.3, om, trans._MU0)
    assert got is None
    assert anchors.STATS["declined"] == before + 1


# ----------------------------------------------------------------------
# A sample of the domain: grounds x frequencies, every row
# ----------------------------------------------------------------------

_DOMAIN = [
    # (eps_r, sigma, f_MHz, |z'|): the #553/#2214 soils at the band ends, a
    # dry-sand ground (the lowest loss) and fresh water (the largest k_m)
    (13.0, 0.005, 3.5, 0.3),
    (13.0, 0.005, 7.0, 0.15),
    (13.0, 0.005, 28.4, 0.3),
    (5.0, 0.001, 14.0, 0.05),
    (5.0, 0.001, 28.4, 0.05),
    (20.0, 0.03, 28.4, 0.3),
    (3.0, 0.0001, 7.0, 0.05),
    (80.0, 0.01, 7.0, 0.05),
]


@pytest.mark.slow
@pytest.mark.parametrize("eps_r, sigma, f_mhz, zp", _DOMAIN)
def test_every_row_holds_the_bar_over_a_sample_of_the_domain(
    eps_r, sigma, f_mhz, zp, record_property
):
    """2 λ_p tables (the edge every ordinary deck's table stops at): every
    ln R mid-cell of every θ row under 20° and of every second row above,
    and every θ mid-cell under 20°, against direct quadrature."""
    et, kp, om = medium(eps_r, sigma, f_mhz)
    lam = 2.0 * math.pi / kp
    grid = trans.TransmittedGrid(et, kp, 2.0 * lam, zp, zp, rtol=1e-9, omega=om)
    thn = grid.th0 + grid.dth * np.arange(grid.n_th)
    rows = [j for j in range(grid.n_th) if thn[j] <= math.radians(20.0) or j % 2 == 0]
    R, T = r_midcells(grid, lam, rows)
    e_r = score(grid, et, kp, om, zp, R, T, axis=0)
    R2, T2 = theta_midcells(grid, lam, 20.0, grid.r_subdiv)
    e_t = score(grid, et, kp, om, zp, R2, T2, axis=1)
    record_property("r_subdiv", int(grid.r_subdiv))
    record_property("th_subdiv", int(grid.th_subdiv))
    record_property("worst_r_axis", float(e_r.max()))
    record_property("worst_theta_axis", float(e_t.max()))
    assert e_r.max() <= BAR, f"ln R mid-cell {e_r.max():.3e}"
    assert e_t.max() <= BAR, f"theta mid-cell {e_t.max():.3e}"
