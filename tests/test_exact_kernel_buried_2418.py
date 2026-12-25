"""momwire#2418: bs2's exact ring kernel on buried wires, and "auto" keyed on
the node gap's error estimate.

Where two wires meet at a fed knot (a node gap: the NEC-5 seam's spelling of
every node feed) bs2's reduced thin-wire kernel puts an excess shunt
susceptance dB = w |eps| a f(h/a) on the gap's two segments, f a function of
h/a alone (scratch/2418-node-gap). In a dielectric soil |Z| w |eps| a is ~37
times its free-space size, so the buried dipole the issue measured was 14 %
off at h/a 3.1. The exact ring kernel removes it, but it refused buried
wires (the lower medium's k_m is complex) and "auto" engaged only below
three radii.

The fix, at its cause:

* bs2 corrects the buried coaxial pairs too, at Re(k_m) in the lower
  medium's permittivity (`_exact_kernel_seam.below_kernel_wavenumber`
  derives the bound: O(Im(k_m) |k_m| a^2) relative to the correction);
* "auto" also engages when 10 |k a| f(h/a) at a reduced-kernel C0 gap
  exceeds its threshold -- 1e-3 on a buried gap segment
  (`EXACT_KERNEL_AUTO_BURIED_GAP_ERROR`, momwire#2498), 5e-6 on an
  above-ground one (`EXACT_KERNEL_AUTO_GAP_ERROR`) -- the gap measured on
  the SOLVED mesh, so `feed_break`'s halves are what it sees.

The decks are the study's invented 0.5 m dipole, 1 m deep in eps_r 13,
sigma 5 mS/m, at 299.79 MHz (lambda = 1 m), a = 0.5 mm.
"""

from __future__ import annotations

import builtins
import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, RazorSolver
from momwire import _exact_kernel as EK
from momwire import _exact_kernel_seam as SEAM

L = 0.5
A = 5e-4
Z0 = -1.0
SOIL = dict(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld")
P0, PC, P1 = (0.0, -L / 2, Z0), (0.0, 0.0, Z0), (0.0, L / 2, Z0)
# What has a mesh limit on a gap-fed buried deck. A C0 gap in a lossy soil
# adds a shunt admittance j w eps_c C = jB_g (1 - j tan d) for ANY gap
# capacitance C: the reduced kernel's excess, but also the delta gap's own,
# which grows without limit as h -> 0 in every engine (R has no limit here,
# and neither has G: tan d = 0.0231 of the gap's B leaks into it). So
# Q = G - tan d * B = Re(Y (1 + j tan d)) is the quantity to converge
# (scratch/2418-fix/gap_invariant.txt). bs2 with the fix, n = 80/160/320/640:
# 3.64629 / 3.64282 / 3.64065 / 3.63951 mS, steps shrinking by 0.63 and 0.52,
# Aitken limit 3.6383 mS; licensed NEC-5 over 320/640/1280 extrapolates to
# 3.634 (its steps shrink by 0.72 only). Without the fix bs2's steps do not
# shrink (5.98, 5.51, 5.32 uS a halving): it has no limit to land on.
Q_LIMIT = 3.6383e-3
TAN_D = 0.005 / (2 * math.pi * 299792458.0 * 8.8541878128e-12 * 13.0)
# The pin: Q at h/a 3.1 (n = 160) within 2e-3 of the limit (1.3e-3 measured),
# and the step ratio (Q160 - Q320) / (Q80 - Q160) at most 0.8 (0.63
# measured; 0.97 with the buried lift reverted, the red control below).
Q_TOL = 2e-3
RATIO_MAX = 0.8


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


def _split(n, *, sigma=0.005, a=A, exact="auto", **kw):
    soil = dict(SOIL, ground_eps=(13.0, sigma))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=[np.array([P0, PC]), np.array([PC, P1])],
            n_per_edge_per_wire=[[n], [n]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            wavelength=1.0,
            wire_radius=a,
            exact_kernel=exact,
            **soil,
            **kw,
        )


def _z(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return complex(np.atleast_1d(s.compute_impedance()[0])[0])


# -- the pin -------------------------------------------------------------------


def _q(n):
    y = 1.0 / _z(_split(n))
    return y.real - TAN_D * y.imag


def test_q_at_three_radii_is_on_its_converging_limit():
    """The issue's mesh, n = 160 a half (h/a 3.125, above the 3-radii rule):
    "auto" engages from the estimate, Q lands within tolerance of the
    converged limit, and Q is converging there."""
    s = _split(160)
    assert s.exact_kernel is True
    assert s.exact_kernel_gap_estimate_below > SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    q80, q160, q320 = _q(80), _q(160), _q(320)
    assert abs(q160 - Q_LIMIT) <= Q_TOL * Q_LIMIT, q160
    assert (q160 - q320) / (q80 - q160) <= RATIO_MAX, (q80, q160, q320)


def test_red_control_without_the_buried_lift_q_does_not_converge(monkeypatch):
    """The lift reverted (the buried pairs uncorrected, so "auto" cannot
    engage on this wholly buried deck): Q's steps do not shrink."""
    monkeypatch.setattr(BSplineSolver, "_serves_exact_kernel_below_buried", False)
    assert _split(160).exact_kernel is False
    q80, q160, q320 = _q(80), _q(160), _q(320)
    assert (q160 - q320) / (q80 - q160) > 0.9, (q80, q160, q320)


def test_auto_reproduces_true_on_the_buried_split():
    auto = _split(40)
    assert auto.exact_kernel is True
    assert _z(auto) == _z(_split(40, exact=True))


# -- P1: the buried pairs --------------------------------------------------------


def test_a_wholly_buried_deck_is_served_on_bs2_and_on_razor():
    """razor2p serves it too since momwire#2498
    (tests/test_razor_exact_kernel_buried_2498.py holds its answers)."""
    s = _split(10, exact=True)
    assert s._exact_kernel_route_refusal(None, False) is None
    assert s.exact_kernel_wires() == (True, True)
    assert s._exact_kernel_resolved() == (True, True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = RazorSolver(
            wires=[np.array([P0, P1])],
            n_per_edge_per_wire=[[21]],
            feeds=[(0, L / 2, 1.0 + 0j)],
            wavelength=1.0,
            wire_radius=A,
            exact_kernel=True,
            nec5_quadrature=True,
            **SOIL,
        )
    assert r._exact_kernel_route_refusal(None, False) is None
    assert r.exact_kernel_wires() == (True,)
    assert np.isfinite(complex(r.compute_impedance()[0]))


def test_bs2_buried_jobs_are_the_buried_segments():
    s = _split(20, exact=True)
    geom = s._build_geometry()
    below = np.asarray(s._below_segments(geom), dtype=bool)
    assert below.all()
    jobs = s._exact_kernel_jobs(geom, medium="below")
    assert sum(S.size for S, _e, _l in jobs) == below.size
    assert s._exact_kernel_jobs(geom, medium="above") == []


def _reduced(z, a, k):
    r = np.sqrt(np.asarray(z, dtype=float) ** 2 + a * a)
    return np.exp(-1j * k * r) / (4 * np.pi * r)


def test_the_buried_base_is_the_fill_block():
    """The moments the buried pass removes are the below/below block's own:
    `_exact_kernel_base_J` over each coaxial group, with the "below" fill
    spec, equals `_build_J_blocks_subset` over the buried segments on the
    group's pairs, at the same wavenumber, to roundoff."""
    s = _split(20, exact=True)
    geom = s._build_geometry()
    kr = SEAM.below_kernel_wavenumber(complex(s._buried_medium()[3]))
    below = np.flatnonzero(np.asarray(s._below_segments(geom), dtype=bool))
    block = s._build_J_blocks_subset(geom, kr, below)
    fill = s._exact_kernel_fill_spec(geom, kr, "below")
    jobs = s._exact_kernel_jobs(geom, medium="below")
    assert jobs
    for S, g_edges, _lab in jobs:
        got = s._exact_kernel_base_J(geom, S, g_edges, kr, fill=fill, ek_se=None)
        want = block[:, :, S[:, None], S[None, :]]
        assert np.max(np.abs(got - want)) <= 1e-13 * np.max(np.abs(want))


def test_swapped_kernel_reproduces_the_buried_fill(monkeypatch):
    """Hand the buried pass the fill's OWN (reduced) kernel. Z moves only by
    the difference between the ring quadrature and the close-pair census's
    graded moments on the pairs the exact kernel owns (the census drops them
    when it runs): 1.0e-5 here, measured, against 2.3e-4 for the plain
    ladder those pairs would otherwise keep. The same exact=True solve with
    the buried pass skipped is that 2.3e-4 off, so the pass is what brings
    the near-coaxial pairs back."""
    kw = dict(n_qp_pair_same_edge=8)
    base = _z(_split(20, exact=False, **kw))
    orig = BSplineSolver._add_exact_kernel_correction
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("medium"))
        if skip and kwargs.get("medium") == "below":
            return None
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(BSplineSolver, "_add_exact_kernel_correction", spy)
    skip = True
    unowned = _z(_split(20, exact=True, **kw))
    skip = False
    monkeypatch.setattr(EK, "_USE_ACCEL", False)
    monkeypatch.setattr(EK, "ring_kernel", _reduced)
    monkeypatch.setattr(
        EK,
        "ring_kernel_split",
        lambda z, a, k: (np.zeros(np.shape(z), complex), _reduced(z, a, k)),
    )
    swapped = _z(_split(20, exact=True, **kw))
    assert "below" in calls
    assert abs(swapped - base) <= 3e-5 * abs(base), (swapped, base)
    assert abs(unowned - base) > 5 * abs(swapped - base)


def _float_abs(x):
    return abs(complex(x)) if np.iscomplexobj(x) else builtins.float(x)


@pytest.mark.parametrize("sigma", [0.0, 0.1])
def test_re_k_is_within_its_bound_of_the_complex_k_correction(monkeypatch, sigma):
    """The correction at Re(k_m) against the same correction at k_m itself
    (the numpy kernel, run at a complex k): within k_i |k_m| a^2 of it, the
    bound `below_kernel_wavenumber` derives; and the same route where the
    soil is lossless, where k_m is real."""
    n, a = 20, 2e-3
    s = _split(n, sigma=sigma, a=a, exact=True)
    z_re = _z(s)
    k_m = complex(s._buried_medium()[3])
    monkeypatch.setattr(SEAM, "below_kernel_wavenumber", lambda k: complex(k))
    monkeypatch.setattr(EK, "_USE_ACCEL", False)
    monkeypatch.setattr(EK, "float", _float_abs, raising=False)
    z_c = _z(_split(n, sigma=sigma, a=a, exact=True))
    bound = abs(k_m.imag) * abs(k_m) * a * a
    assert abs(z_re - z_c) <= max(bound, 1e-12) * abs(z_c), (z_re, z_c, bound)
    if sigma:
        assert abs(z_re - z_c) > 1e-3 * bound * abs(z_c)  # not vacuous


# -- P2: "auto" from the estimate -----------------------------------------------


def test_the_gap_excess_table():
    t = SEAM.GAP_EXCESS_REDUCED
    for x, f in t:
        assert math.isclose(SEAM.gap_excess(x), f, rel_tol=1e-12)
    xs = np.geomspace(0.3, 1e4, 60)
    fs = [SEAM.gap_excess(x) for x in xs]
    assert all(b < a for a, b in zip(fs, fs[1:]))
    assert SEAM.gap_error_estimate(2.0, 1e-3, 3.125e-3) == pytest.approx(
        10 * 2.0 * 1e-3 * 4.96, rel=1e-12
    )


def test_a_free_space_node_gap_under_the_extended_kernel_keeps_the_3_radii_rule():
    """The seams' free-space fill is the extended kernel, which the estimate
    does not read: the decision is the 3-radii rule's, as before."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=[
                np.array([(0, -L / 2, 5.0), (0, 0, 5.0)]),
                np.array([(0, 0, 5.0), (0, L / 2, 5.0)]),
            ],
            n_per_edge_per_wire=[[40], [40]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            wavelength=1.0,
            wire_radius=A,
            extended_kernel=True,
            exact_kernel="auto",
        )
    assert s.exact_kernel is False
    assert s.exact_kernel_gap_estimate == 0.0


def _one_wire(nseg, *, ground=True, **kw):
    z = Z0 if ground else 5.0
    kw.setdefault("exact_kernel", "auto")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=[np.array([(0.0, -L / 2, z), (0.0, L / 2, z)])],
            n_per_edge_per_wire=[[nseg]],
            feeds=[(0, L / 2, 1.0 + 0j)],
            wavelength=1.0,
            **(SOIL if ground else {}),
            **kw,
        )


def test_feed_break_halves_are_what_the_estimate_measures():
    """A buried one-wire dipole fed at its centre segment's centre: without
    `feed_break` the feed is C1 and no gap is estimated; with it the segment
    is solved as two halves and the estimate is the halves'."""
    nseg = 21
    # momwire#2407: "without" is spelled feed_break=False, so this holds
    # whatever the feature's default.
    off = _one_wire(nseg, wire_radius=A, feed_break=False)
    assert off._exact_kernel_gap_estimates() == (0.0, 0.0)
    on = _one_wire(nseg, wire_radius=A, feed_break=True)
    k_m = abs(complex(on._buried_medium()[3]))
    h = L / nseg
    above, below = on._exact_kernel_gap_estimates()
    assert above == 0.0
    assert below == pytest.approx(SEAM.gap_error_estimate(k_m, A, h / 2), rel=1e-12)
    assert below > SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    assert on.exact_kernel is True


def test_feed_break_halves_under_the_3_radii_rule_engage_it_and_keep_the_break():
    """In free space under the extended kernel (no estimate), h/a = 5 does
    not engage "auto". `feed_break` halves the fed segment to 2.5 radii,
    under its guard (`FEED_BREAK_MIN_H_OVER_A`, 4), but the guard holds only
    where the exact kernel does not run (momwire#2407, 12-23): asked on the
    broken mesh, the 2.5-radii halves engage "auto", so the break is kept
    and the kernel runs. Halves of 4 radii or more (a = h / 8) engage
    nothing: kept, and "auto" stays off. `exact_kernel=False` declines the
    2.5-radii break."""
    from momwire.bspline import FEED_BREAK_MIN_H_OVER_A

    assert FEED_BREAK_MIN_H_OVER_A > 3.0
    nseg = 21
    a = (L / nseg) / 5.0
    off = _one_wire(nseg, ground=False, wire_radius=a, extended_kernel=True)
    assert off.exact_kernel is False
    on = _one_wire(
        nseg, ground=False, wire_radius=a, extended_kernel=True, feed_break=True
    )
    assert on._feed_refine_sites() == {0: (10,)}
    assert on.exact_kernel is True
    no_ek = _one_wire(
        nseg,
        ground=False,
        wire_radius=a,
        extended_kernel=True,
        feed_break=True,
        exact_kernel=False,
    )
    assert no_ek._feed_refine_sites() == {}
    kept = _one_wire(
        nseg, ground=False, wire_radius=a / 1.6, extended_kernel=True, feed_break=True
    )
    assert kept._feed_refine_sites() == {0: (10,)}
    assert kept.exact_kernel is False
