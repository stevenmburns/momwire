"""The far field integrates the solved current along each segment
(momwire#1664) instead of summing one trapezoid moment per segment.

The ANALYTIC ORACLE. Inside one span of the SOLVED mesh bs2's current is a
quadratic in arc and sinusoidal's is ``A + B sin ku + C cos ku`` (u from the
span's centre). `feed_break` solves a fed segment as two spans, so there the
oracle integrates each half. Each is fitted EXACTLY from three samples of ``currents_at_knots``
(a fourth sample checks the shape), and its far-field moment

    M = Σ_seg t̂ e^{jk r̂·r_c} ∫_{-H}^{H} I(u) e^{jαu} du,    α = k r̂·t̂

is then written in closed form: ``∫ e^{jβu} du = 2H sinc(βH/π)`` for the
sinusoidal terms, and a converged power series for ``∫ u^n e^{jαu} du``. No
quadrature reads the current. The served pattern must equal it to
round-off; the trapezoid (the old route,
``element_currents``' moments) misses it by ~1 % in |E| at
N = 11, which is the 0.06 dB the issue measured.
"""

import math

import numpy as np
import pytest

from momwire import BSplineSolver, SinusoidalSolver
from momwire._element_currents import FAR_GAUSS_POINTS, FAR_GAUSS_T, FAR_GAUSS_W
from momwire._far_readout import Ground, pattern_fields

WL = 299.792458 / 7.0  # 7 MHz
L = 10.0
K = 2.0 * math.pi / WL
FREE = Ground("free")
THETAS = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
PHIS = np.array([0.0, 40.0])


def dipole(n, feed_frac=0.5, tilt=False, radius=1e-3):
    top = (0.3 * L, 0.2 * L, 0.5 * L) if tilt else (0.0, 0.0, 0.5 * L)
    a = np.array(top)
    a = a * (0.5 * L / np.linalg.norm(a))
    return dict(
        wires=[np.array([-a, a])],
        n_per_edge_per_wire=[[n]],
        wavelength=WL,
        wire_radius=radius,
        feeds=[(0, feed_frac * L, 1.0 + 0j)],
    )


def bent(n):
    """Two edges in one wire, so the walk crosses an edge inside a wire."""
    return dict(
        wires=[np.array([(0.0, 0.0, -5.0), (0.0, 0.0, 3.0), (2.5, 0.0, 4.5)])],
        n_per_edge_per_wire=[[n, max(n // 3, 2)]],
        wavelength=WL,
        wire_radius=1e-3,
        feeds=[(0, 5.0, 1.0 + 0j)],
    )


def solve(cls, kw):
    s = cls(**kw)
    sol = s.compute_port_solution()
    return s, sol.coeffs[:, 0], 0.5 * float(np.real(sol.y[0, 0]))


def fields(s, c, p_in, mid=None, mom=None):
    if mid is None:
        mid, mom = s.far_elements(c)
    return pattern_fields(mid, mom, K, THETAS, PHIS, FREE, 0.0, 7e6, p_in)


def _rhat():
    t, p = np.radians(THETAS)[:, None], np.radians(PHIS)[None, :]
    return np.stack(
        [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t) + 0 * p], -1
    )


def _poly_moments(alpha, H, n_max=2, terms=40):
    """∫_{-H}^{H} u^n e^{jαu} du for n = 0..n_max, by its power series
    (|αH| < 1 here, so 40 terms is exact to round-off)."""
    out = np.zeros((*alpha.shape, n_max + 1), dtype=complex)
    fact = 1.0
    for m in range(terms):
        if m:
            fact *= m
        for n in range(n_max + 1):
            p = n + m + 1
            if p % 2:  # odd powers of u integrate to zero
                out[..., n] += (1j * alpha) ** m / fact * 2.0 * H**p / p
    return out


def _solved_spans(s, family, c):
    """The arcs of the SOLVED mesh's knots on the one wire: bspline's own
    `arc_at_knot` (feed_break's halving knots included), sinusoidal's the
    chords' running sum. Read from the solver, not from `far_elements`."""
    if family == "bspline":
        return np.asarray(s._build_geometry()["per_wire"][0]["arc_at_knot"])
    _mid, _m, nodes, _d = s.element_currents(c)  # the knots only
    return np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
    )


def analytic_moment(s, c, family):
    """Closed-form M over the (theta, phi) grid of the solver's own current."""
    assert len(s.wires_polylines) == 1  # one straight wire per oracle deck
    _mid, _m, nodes, _d = s.element_currents(c)
    p0 = nodes[0]
    t_hat = (nodes[-1] - nodes[0]) / np.linalg.norm(nodes[-1] - nodes[0])
    arcs = _solved_spans(s, family, c)
    rhat = _rhat()
    M = np.zeros((*rhat.shape[:2], 3), dtype=complex)
    u_fit = np.array([-0.3, 0.05, 0.35])
    for i in range(arcs.size - 1):
        h_i = arcs[i + 1] - arcs[i]
        H = 0.5 * h_i
        u = np.concatenate([u_fit, [0.2]]) * h_i
        cur = s.currents_at_knots(c, [arcs[i] + H + u])[0]
        if family == "bspline":
            basis = np.stack([u**0, u, u**2], 1)
        else:
            basis = np.stack([u**0, np.sin(K * u), np.cos(K * u)], 1)
        coef = np.linalg.solve(basis[:3], cur[:3])
        # the fourth sample: the current IS this shape inside the segment
        assert abs(basis[3] @ coef - cur[3]) <= 1e-9 * np.max(np.abs(cur)), i
        rc = p0 + t_hat * (arcs[i] + H)
        alpha = K * (rhat @ t_hat)
        if family == "bspline":
            integral = _poly_moments(alpha, H) @ coef
        else:

            def e(beta, H=H):
                return 2.0 * H * np.sinc(beta * H / math.pi)

            integral = (
                coef[0] * e(alpha)
                + coef[1] * (e(alpha + K) - e(alpha - K)) / 2j
                + coef[2] * (e(alpha + K) + e(alpha - K)) / 2.0
            )
        M += (np.exp(1j * K * (rhat @ rc)) * integral)[..., None] * t_hat
    return M


def _e_from_moment(M, p_in):
    t, p = np.radians(THETAS)[:, None], np.radians(PHIS)[None, :]
    th = np.stack(
        [np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t) + 0 * p], -1
    )
    ph = np.stack([-np.sin(p) + 0 * t, np.cos(p) + 0 * t, 0 * t + 0 * p], -1)
    scale = -1j * 376.730_313_668 * K / (4.0 * math.pi)
    return scale * np.sum(M * th, -1), scale * np.sum(M * ph, -1)


@pytest.mark.parametrize(
    "cls,family", [(BSplineSolver, "bspline"), (SinusoidalSolver, "sinusoidal")]
)
@pytest.mark.parametrize("tilt", [False, True])
def test_the_pattern_is_the_closed_form_integral_of_the_solved_current(
    cls, family, tilt
):
    s, c, p_in = solve(cls, dipole(11, tilt=tilt))
    et_ref, ep_ref = _e_from_moment(analytic_moment(s, c, family), p_in)
    scale = np.max(np.hypot(np.abs(et_ref), np.abs(ep_ref)))
    et, ep, _gv, _gh = fields(s, c, p_in)
    err_on = max(np.max(np.abs(et - et_ref)), np.max(np.abs(ep - ep_ref))) / scale
    assert err_on < 1e-10, err_on
    # The trapezoid, on the SAME current, fails the oracle.
    mid, mom, _n, _d = s.element_currents(c)
    et0, ep0, _gv, _gh = fields(s, c, p_in, mid, mom)
    err_off = max(np.max(np.abs(et0 - et_ref)), np.max(np.abs(ep0 - ep_ref))) / scale
    assert err_off > 3e-3, err_off


def _oracle_error(s, c, p_in, family):
    et_ref, ep_ref = _e_from_moment(analytic_moment(s, c, family), p_in)
    scale = np.max(np.hypot(np.abs(et_ref), np.abs(ep_ref)))
    et, ep, _gv, _gh = fields(s, c, p_in)
    return max(np.max(np.abs(et - et_ref)), np.max(np.abs(ep - ep_ref))) / scale


@pytest.mark.parametrize("tilt", [False, True])
def test_feed_breaks_fed_segment_is_integrated_half_by_half(tilt):
    # feed_break (momwire#2407) solves the fed segment as two spans and breaks
    # the basis at its centre: the current is C0 with a slope kink there, so
    # one rule across the caller's segment is not exact. far_elements
    # integrates each half; the oracle (each SOLVED span in closed form)
    # holds it to round-off. The single rule across the kink misses.
    s, c, p_in = solve(BSplineSolver, dict(dipole(11, tilt=tilt), feed_break=True))
    arcs = _solved_spans(s, "bspline", c)
    assert arcs.size == 13, arcs.size  # 11 caller segments, the fed one halved
    assert s._far_halved() == [(5,)]
    err = _oracle_error(s, c, p_in, "bspline")
    assert err < 1e-12, err
    mid, _mom = s.far_elements(c)
    assert mid.shape[0] == 12 * FAR_GAUSS_POINTS
    s._far_halved = lambda: [()]  # one 4-point rule across the kink
    err_one_rule = _oracle_error(s, c, p_in, "bspline")
    assert err_one_rule > 1e3 * max(err, 1e-15), (err_one_rule, err)


@pytest.mark.parametrize("tilt", [False, True])
def test_without_feed_break_no_segment_is_halved(tilt):
    s, c, p_in = solve(BSplineSolver, dict(dipole(11, tilt=tilt), feed_break=False))
    assert s._far_halved() == [()]
    assert s.far_elements(c)[0].shape[0] == 11 * FAR_GAUSS_POINTS
    assert _oracle_error(s, c, p_in, "bspline") < 1e-12


def _twin_deck(n):
    """Three wires: a fed multi-edge wire with unequal per-edge counts, a
    parasite joined to its far end, and a second parasite listed twice, the
    copy reversed (solved once, momwire#1042: the copy reads zero current)."""
    par = np.array([(1.5, 0.0, -4.0), (1.5, 0.0, 4.0)])
    return dict(
        wires=[
            np.array([(0.0, 0.0, -5.0), (0.0, 0.0, 3.0), (2.5, 0.0, 4.5)]),
            np.array([(2.5, 0.0, 4.5), (4.0, 1.0, 4.5)]),
            par,
            par[::-1].copy(),
        ],
        n_per_edge_per_wire=[[n, max(n // 3, 2)], [3], [n - 2], [n - 2]],
        wavelength=WL,
        wire_radius=1e-3,
        feeds=[(0, 4.0, 1.0 + 0j)],
        junctions=[[(0, "end"), (1, "start")]],
    )


def _e_of(mid, mom, p_in):
    et, ep, _gv, _gh = pattern_fields(mid, mom, K, THETAS, PHIS, FREE, 0.0, 7e6, p_in)
    return np.concatenate([et.ravel(), ep.ravel()])


@pytest.mark.filterwarnings("ignore:.*listed twice")
@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalSolver])
def test_a_multi_wire_deck_matches_a_brute_force_resample(cls):
    # A second walk: `element_currents(subdiv=64)` samples the same current
    # at 64 points a segment through `wire_knots` / `wire_arcs` (the midpoint
    # rule, error ~ (kh/64)^2), with none of far_elements' own index
    # algebra (the per-wire split, the pieces, the dedup's zero copy).
    s, c, p_in = solve(cls, _twin_deck(9))
    assert getattr(s, "_wire_dedup", None) is not None  # the twin was dropped
    ref = _e_of(*s.element_currents(c, subdiv=64)[:2], p_in)
    scale = np.max(np.abs(ref))
    err = np.max(np.abs(_e_of(*s.far_elements(c), p_in) - ref)) / scale
    trap = np.max(np.abs(_e_of(*s.element_currents(c)[:2], p_in) - ref)) / scale
    assert err < 1e-5, err
    assert trap > 1e-3, trap


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalSolver])
def test_the_sources_are_gauss_points_and_sum_to_the_segment_moment(cls):
    s, c, _p = solve(cls, bent(9))
    mid, mom = s.far_elements(c)
    mid0, mom0, _n, _d = s.element_currents(c)
    p = FAR_GAUSS_POINTS
    assert mid.shape == (mid0.shape[0] * p, 3) and mom.shape == mid.shape
    # each segment's points centre on its midpoint (GL is symmetric)
    assert np.allclose(mid.reshape(-1, p, 3).mean(1), mid0, atol=1e-12)
    # and the summed moment is ∫ I ds t̂, near the trapezoid's on a fine mesh
    summed = mom.reshape(-1, p, 3).sum(1)
    assert np.max(np.abs(summed - mom0)) < 0.05 * np.max(np.abs(mom0))


def test_the_constants_are_legendres():
    x, w = np.polynomial.legendre.leggauss(FAR_GAUSS_POINTS)
    # To the ulp, not the bit: numpy's leggauss differs in the last bit across
    # platforms (macOS); the constants are fixed literals.
    eps = np.finfo(float).eps
    np.testing.assert_allclose(FAR_GAUSS_T, 0.5 * (1.0 + x), rtol=0, atol=eps)
    np.testing.assert_allclose(FAR_GAUSS_W, 0.5 * w, rtol=0, atol=eps)


@pytest.mark.parametrize(
    "cls,gain_factor", [(BSplineSolver, 20.0), (SinusoidalSolver, 4.0)]
)
def test_a_coarse_mesh_sits_closer_to_the_converged_pattern(cls, gain_factor):
    def gain_db(n, integral):
        s, c, p_in = solve(cls, dipole(n))
        if integral:
            _et, _ep, gv, gh = fields(s, c, p_in)
        else:
            mid, mom, _n, _d = s.element_currents(c)
            _et, _ep, gv, gh = fields(s, c, p_in, mid, mom)
        return 10 * np.log10(gv + gh)

    limit = gain_db(161, True)
    trap = np.max(np.abs(gain_db(11, False) - limit))
    served = np.max(np.abs(gain_db(11, True) - limit))
    assert trap > 0.05, trap  # the issue's 0.06 dB
    assert served * gain_factor < trap, (served, trap)


DIPOLE_DECK = """CM 10 m dipole, 11 segments, centre-fed, 7 MHz
CE
GW 1 11 0 0 -5 0 0 5 0.001
GE 0
FR 0 1 0 0 7
EX 0 1 6 0 1 0
RP 0 4 1 1000 10 0 20 0
EN
"""
# Public nec2c 1.3.1's total gain on this deck at theta = 10/30/50/70, and at
# N = 81, its converged pattern (momwire#1664's 2026-10-23 comment). nec2c
# solves the same sinusoidal basis, so the 0.06 dB the trapezoid left
# (-13.84 / -4.56 / -0.71 / +1.18 before momwire#1664) was the readout's.
NEC2C_ROW = [-13.78, -4.50, -0.65, 1.24]
NEC2C_CONVERGED_ROW = [-13.76, -4.49, -0.64, 1.25]


def _totals(printout):
    out = []
    for ln in printout.splitlines():
        t = ln.split()
        if (
            len(t) >= 8
            and t[1] == "0.00"
            and t[0] in ("10.00", "30.00", "50.00", "70.00")
        ):
            out.append(float(t[4]))
    return out


def test_the_nec42_sinusoidal_slot_prints_nec2cs_row():
    # Through the seam, not a hand-built source list: the printout is what
    # the production readout serves.
    from momwire.dropin.nec5 import _nec4

    assert _totals(_nec4.render(DIPOLE_DECK, basis="sinusoidal")) == NEC2C_ROW


# The NEC-5 seam's row: its knot feed is a node gap, one digit off the
# converged row at 10 degrees. The trapezoid printed -13.77 / -4.50 / -0.65 /
# +1.25 there, so this row too separates the integral from it.
NEC5_ROW = [-13.77, -4.49, -0.64, 1.25]


def test_every_bs2_door_prints_the_converged_row():
    # bs2's integral at N = 11 sits at nec2c's own N = 81 pattern, the
    # converged one: to the printed digit on the NEC-2 portal and the NEC-4.2
    # slot, and NEC5_ROW on the NEC-5 seam.
    from momwire.dropin.nec2c import _nec2d
    from momwire.dropin.nec5 import _nec4, _shell

    assert _totals(_nec2d.render(DIPOLE_DECK)) == NEC2C_CONVERGED_ROW
    assert _totals(_nec4.render(DIPOLE_DECK, basis="bs2")) == NEC2C_CONVERGED_ROW
    assert _totals(_shell.render(DIPOLE_DECK, basis="bs2")) == NEC5_ROW


_TIMING = ("RUN TIME", "SEC.", "momwire 0.")


def _masked(printout):
    return [ln for ln in printout.splitlines() if not any(t in ln for t in _TIMING)]


def test_bs1_keeps_the_trapezoid_at_the_seam(monkeypatch):
    # bs1's current is linear between knots, so the trapezoid is its
    # integral and its printout is the one before momwire#1664. Held at the
    # seam, through the production readout: the served printout is the one
    # the trapezoid prints, and NOT the one the Gauss sources would (so the
    # comparison can see the gate). The executables' C++ far field takes the
    # same degree rule (`far_integrates`); their bs1 printouts are held to
    # this route's in tests/test_standalone_degree_1782.py.
    from momwire import _element_currents as EC
    from momwire.dropin.nec5 import _nec4

    served = _masked(_nec4.render(DIPOLE_DECK, basis="bs1"))
    orig = EC._ElementCurrents.far_elements

    def forced(on):
        def far(self, coeffs, **kw):
            self._far_integrates = on
            return orig(self, coeffs, **kw)

        return far

    monkeypatch.setattr(EC._ElementCurrents, "far_elements", forced(False))
    trapezoid = _masked(_nec4.render(DIPOLE_DECK, basis="bs1"))
    monkeypatch.setattr(EC._ElementCurrents, "far_elements", forced(True))
    integrated = _masked(_nec4.render(DIPOLE_DECK, basis="bs1"))
    assert served == trapezoid
    assert served != integrated


def _average_gain(s, c, p_in, mid, mom):
    """The pattern's power gain averaged over the sphere (48-point Gauss in
    cos theta, 48 phis): exactly 1 for a lossless structure in free space
    when the pattern carries all the power the feed put in."""
    x, w = np.polynomial.legendre.leggauss(48)
    th = np.degrees(np.arccos(x))
    ph = np.linspace(0.0, 360.0, 49)[:-1]
    _et, _ep, gv, gh = pattern_fields(mid, mom, K, th, ph, FREE, 0.0, 7e6, p_in)
    return float(np.sum((gv + gh) * w[:, None]) / (2 * ph.size))


@pytest.mark.parametrize("deck", [dipole, bent])
def test_bs2s_pattern_carries_the_input_power(deck):
    # A PHYSICAL oracle. bs2 is Galerkin: the input power Re(V I*)/2 is the
    # power its current radiates, so the pattern of THAT current must average
    # to unit gain. The integral does, to 5.0e-9 at a = 1 mm; the trapezoid
    # drops 1.4 % at N = 11.
    s, c, p_in = solve(BSplineSolver, deck(11))
    on = _average_gain(s, c, p_in, *s.far_elements(c))
    off = _average_gain(s, c, p_in, *s.element_currents(c)[:2])
    assert abs(on - 1.0) < 1e-7, on
    assert abs(off - 1.0) > 5e-3, off


def test_the_power_residual_is_the_thin_wire_radius_term():
    # What the 5.0e-9 above is. It is the same at N = 11 and 41 and on a 24,
    # 48 or 96-point sphere, so it is neither mesh nor quadrature; the Gauss
    # constants are exact to 1e-16. It is the thin-wire kernel's radius: it
    # scales as a², about 0.8 (ka)²/4 (4.3e-9 at a = 1 mm, 4.3e-11 at
    # 0.1 mm), over a floor of 6.8e-10 that does not move with a (the same
    # at 0.1 mm and 0.01 mm; where it comes from is not established here).
    def residual(a):
        s, c, p_in = solve(BSplineSolver, dipole(11, radius=a))
        return _average_gain(s, c, p_in, *s.far_elements(c)) - 1.0

    r1, r01, r001 = residual(1e-3), residual(1e-4), residual(1e-5)
    floor = r001
    assert 5e-10 < floor < 9e-10, floor
    assert abs(r01 - floor) < 1e-10, (r01, floor)
    ka = K * 1e-3
    assert 0.7 < (r1 - floor) / (ka * ka / 4.0) < 0.9, (r1, floor)


@pytest.mark.parametrize(
    "ground,z0",
    [
        (Ground("free"), 2.0),
        (Ground("pec"), 2.0),
        (Ground("refl", 13.0, 0.005), 2.0),
        (Ground("sommerfeld", 13.0, 0.005), -1.0),  # a buried wire: transmitted
    ],
)
def test_a_chunked_readout_is_the_whole_one(monkeypatch, ground, z0):
    # 4x the sources makes a fine sphere on a large deck 4x the memory, so a
    # grid past _FAR_CHUNK_ELEMENTS pairs is read out in direction chunks.
    # Each direction's sum reads only its own row of each array: the chunked
    # answer is the whole grid's to the bit.
    from momwire import _far_readout as FR

    s, c, _p = solve(
        BSplineSolver,
        dict(dipole(21), wires=[np.array([(0.0, 0.0, z0), (3.0, 1.0, z0 + 0.9 * L)])]),
    )
    mid, mom = s.far_elements(c)
    k, th, ph = (
        K,
        np.radians(np.linspace(0.0, 90.0, 23)),
        np.radians(np.arange(0, 360, 10.0)),
    )
    whole = FR._far_moments(mid, mom, k, th, ph, ground, 0.0, 7e6)
    for chunk in (mid.shape[0] * ph.size * 5, mid.shape[0] * 7, mid.shape[0]):
        monkeypatch.setattr(FR, "_FAR_CHUNK_ELEMENTS", chunk)
        part = FR._far_moments(mid, mom, k, th, ph, ground, 0.0, 7e6)
        assert np.array_equal(part[0], whole[0]) and np.array_equal(
            part[1], whole[1]
        ), chunk
