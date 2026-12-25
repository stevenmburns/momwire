"""Two sets of constants that live once in Python and once in C++, held equal.

1. `exact_kernel="auto"` (momwire#2418): the node-gap excess table, the 10.0
   of the estimate, the 5e-6 threshold above ground and the 1e-3 one for a
   buried gap segment (momwire#2498), the 3-radii rule, and the 20-radii
   rule for a `feed_break` break's segments (momwire#2407)
   (`_exact_kernel_seam` / `_bspline_fill_core`).
2. The transmitted table's lattice rule (momwire#2215)
   (`_sommerfeld_transmitted` / `_somm_transmitted_core`).

Each is checked two ways: the C++ constants, read back through a test hook,
against Python's; and the two DECISIONS against each other over the range of
their inputs, on both sides of every breakpoint.
"""

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _exact_kernel_seam as SEAM
from momwire import _sommerfeld_transmitted as trans
from momwire._accel import acc

pytestmark = pytest.mark.skipif(acc is None, reason="no accelerator")

C0 = 299792458.0
EPS0 = 8.8541878128e-12
# libm's last bit; a drifted constant is off by far more
ULPS = 1e-14


# -- exact_kernel="auto" ------------------------------------------------------


def test_the_gate_constants_are_pythons():
    c = acc.bspline_exact_kernel_constants()
    assert c["exact_kernel_auto_h_over_a"] == SEAM.EXACT_KERNEL_AUTO_H_OVER_A
    assert c["gap_estimate_z_over_eta"] == SEAM.GAP_ESTIMATE_Z_OVER_ETA
    assert c["exact_kernel_auto_gap_error"] == SEAM.EXACT_KERNEL_AUTO_GAP_ERROR
    assert (
        c["exact_kernel_auto_buried_gap_error"]
        == SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    )
    # momwire#2498: the buried threshold is its own constant, not the
    # above-ground one
    assert SEAM.EXACT_KERNEL_AUTO_GAP_ERROR == 5e-6
    assert SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR == 1e-3
    assert c["gap_excess_reduced"] == [tuple(r) for r in SEAM.GAP_EXCESS_REDUCED]
    assert (
        c["exact_kernel_auto_break_h_over_a"] == SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A
    )


def _ratios():
    knots = [x for x, _f in SEAM.GAP_EXCESS_REDUCED]
    near = [x * (1.0 + d) for x in knots for d in (-1e-12, 0.0, 1e-12)]
    return sorted([*np.geomspace(1e-2, 1e5, 2000).tolist(), *near])


def test_the_gap_excess_and_estimate_agree_over_every_ratio():
    for x in _ratios():
        assert math.isclose(
            acc.bspline_gap_excess(x), SEAM.gap_excess(x), rel_tol=ULPS
        ), x
        k, a = 3.7, 1.3e-3
        assert math.isclose(
            acc.bspline_gap_error_estimate(k, a, x * a),
            SEAM.gap_error_estimate(k, a, x * a),
            rel_tol=ULPS,
        ), x


def _edges(t):
    return (0.0, t / 2, math.nextafter(t, 0.0), t, math.nextafter(t, 1.0), 2 * t)


def test_the_gap_thresholds_are_crossed_at_the_same_double():
    """Each medium's estimate against its own threshold (momwire#2498),
    the other held at zero and at just under its own."""
    ta = SEAM.EXACT_KERNEL_AUTO_GAP_ERROR
    tb = SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    for est in _edges(ta):
        for below in (0.0, math.nextafter(tb, 0.0)):
            want = est > ta
            assert SEAM.gap_estimates_engage(est, below) is want, (est, below)
            assert acc.bspline_exact_kernel_gap_engages(est, below) is want
    for est in _edges(tb):
        for above in (0.0, math.nextafter(ta, 0.0)):
            want = est > tb
            assert SEAM.gap_estimates_engage(above, est) is want, (above, est)
            assert acc.bspline_exact_kernel_gap_engages(above, est) is want
    # a buried estimate between the two thresholds does not engage
    assert SEAM.gap_estimates_engage(0.0, 10 * ta) is False
    assert acc.bspline_exact_kernel_gap_engages(0.0, 10 * ta) is False


def test_the_break_rule_is_crossed_at_the_same_double():
    x = SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A
    for a in (1e-4, 1e-3, 1.3e-3, 6e-3):
        edge = x * a
        hs = (0.5 * edge, math.nextafter(edge, 0.0), edge, math.nextafter(edge, 1.0))
        for h in (*hs, 2.0 * edge):
            for below in (False, True):
                want = SEAM.break_segment_asked(h, a, below)
                assert acc.bspline_break_segment_asked(h, a, below) == want
                assert want == (below or h < edge), (h, a, below)


SOIL = dict(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld")


def _solver(
    h_over_a,
    k,
    *,
    a=(1e-3, 1e-3),
    nseg=(8, 8),
    buried=False,
    extended=False,
    skip=(),
):
    """Two collinear wires meeting at a node gap, every segment `h_over_a`
    radii of the FIRST wire long."""
    h = h_over_a * a[0]
    z = -1.0 if buried else 5.0
    la, lb = nseg[0] * h, nseg[1] * h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=[
                np.array([(-la, 0.0, z), (0.0, 0.0, z)]),
                np.array([(0.0, 0.0, z), (lb, 0.0, z)]),
            ],
            n_per_edge_per_wire=[[nseg[0]], [nseg[1]]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            wavelength=2.0 * math.pi / k,
            wire_radius=list(a),
            extended_kernel=extended,
            exact_kernel="auto",
            exact_kernel_auto_skip=skip,
            **(SOIL if buried else {}),
        )


def _cxx_parts(s):
    geom = s._build_geometry()
    off = [int(v) for v in geom["seg_offsets"]]
    below_wire = []
    if s._exact_kernel_buried():
        below = np.asarray(s._below_segments(geom), dtype=bool)
        below_wire = [int(below[off[w]]) for w in range(len(off) - 1)]
    k_below = abs(complex(s._buried_medium()[3])) if below_wire else 0.0
    return acc.bspline_exact_kernel_auto_parts(
        np.ravel(geom["seg_l"]).tolist(),
        np.ravel(geom["seg_r"]).tolist(),
        off,
        [float(v) for v in s._radius_per_wire],
        [(int(w), end == "start") for w, end, _v in s.node_gaps],
        [[(int(w), end == "start") for w, end in j] for j in s.junctions],
        below_wire,
        [int(w in s.exact_kernel_auto_skip) for w in range(len(off) - 1)],
        bool(s.extended_kernel),
        abs(complex(s.k)),
        k_below,
        {int(w): [int(k) for k in ks] for w, ks in s._feed_break_sites(geom).items()},
    )


def _assert_same_decision(s, what):
    short, above, below = _cxx_parts(s)
    py_above, py_below = s._exact_kernel_gap_estimates()
    assert math.isclose(above, py_above, rel_tol=ULPS), what
    assert math.isclose(below, py_below, rel_tol=ULPS), what
    cxx = short or acc.bspline_exact_kernel_gap_engages(above, below)
    assert cxx == s.exact_kernel, (what, short, above, below)
    return s.exact_kernel


_SHAPES = [
    {},
    {"a": (1e-3, 4e-3)},  # the junction's other member sets the estimate
    {"a": (4e-3, 1e-3), "nseg": (8, 5)},
    {"extended": True},  # above ground: no estimate
    {"skip": (0,)},
    {"skip": (1,)},
    {"skip": (0, 1)},
    {"buried": True},
    {"buried": True, "extended": True},
]


@pytest.mark.parametrize("shape", _SHAPES, ids=str)
def test_the_two_gates_decide_alike_over_ratio_and_frequency(shape):
    ratios = [0.8, 2.0, 3.0 * (1 - 1e-9), 3.0 * (1 + 1e-9), 3.125, 6.25, 12.5]
    ratios += [20.0, 25.0, 50.0, 100.0, 400.0]
    seen = set()
    for x in ratios:
        # the low end reaches under the threshold in soil too (|k_m| >> k)
        for k in (1e-8, 1e-4, 1e-2, 0.1, 1.0, 6.0):
            seen.add(_assert_same_decision(_solver(x, k, **shape), (x, k)))
    # the sweep is on both sides of the gate (every segment skipped: never on)
    assert seen == ({False} if shape.get("skip") == (0, 1) else {False, True})


@pytest.mark.parametrize("x", [3.125, 5.0, 12.5, 31.0, 100.0, 250.0])
def test_the_two_gates_switch_at_the_same_frequency(x):
    """k placed so the estimate is the threshold times 1 -+ 1e-9: above
    the ground (`extended_kernel=False`), still 5e-6 (momwire#2498 moves no
    above-ground decision)."""
    a = 1e-3
    k0 = SEAM.EXACT_KERNEL_AUTO_GAP_ERROR / SEAM.gap_error_estimate(1.0, a, x * a)
    for f, want in ((1 - 1e-9, False), (1 + 1e-9, True)):
        s = _solver(x, k0 * f)
        assert s.exact_kernel_gap_estimate_below == 0.0
        assert _assert_same_decision(s, (x, f)) is want


def _k_free_for_buried_k_abs(k_abs):
    """The free-space k at which `_solver`'s soil has |k_m| = k_abs, by
    bisection on the solver's own `_buried_medium` (|k_m| rises with k)."""

    def k_abs_at(k):
        return abs(
            complex(_solver(400.0, k, buried=True, nseg=(1, 1))._buried_medium()[3])
        )

    lo, hi = 1e-6, 100.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if k_abs_at(mid) < k_abs:
            lo = mid
        else:
            hi = mid
        if hi / lo - 1.0 < 1e-15:
            break
    return hi


@pytest.mark.parametrize("x", [5.5, 12.5, 31.0])
def test_a_buried_gap_switches_at_the_buried_threshold(x):
    """momwire#2498: a buried node gap's estimate placed at 1e-3 times
    1 -+ 1e-6 (|k_m| by bisection on the soil's own medium) resolves off
    under it and on over it, on both gates; at 5e-6 times 10 it is off."""
    a = 1e-3
    t = SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    per_k = SEAM.gap_error_estimate(1.0, a, x * a)
    for f, want in ((1 - 1e-6, False), (1 + 1e-6, True)):
        s = _solver(x, _k_free_for_buried_k_abs(t * f / per_k), buried=True)
        assert s.exact_kernel_gap_estimate_above == 0.0
        assert s.exact_kernel_gap_estimate_below == pytest.approx(t * f, rel=1e-7)
        assert _assert_same_decision(s, (x, f)) is want
    ten = SEAM.EXACT_KERNEL_AUTO_GAP_ERROR * 10
    s = _solver(x, _k_free_for_buried_k_abs(ten / per_k), buried=True)
    assert s.exact_kernel_gap_estimate_below == pytest.approx(ten, rel=1e-7)
    assert _assert_same_decision(s, (x, "10x above-ground")) is False


# -- the momwire#2215 lattice rule --------------------------------------------


def test_the_lattice_constants_are_pythons():
    c = acc.transmitted_lattice_constants()
    assert len(c) == 13
    assert c == {name: getattr(trans, name) for name in c}


# (eps_r, sigma): dry to wet soils, fresh and sea water, the lossless branch
# (alpha = 0), and grounds with no slow wave (Re k_m <= k_p)
_GROUNDS = [
    (13.0, 0.005),
    (5.0, 0.001),
    (20.0, 0.03),
    (3.0, 0.0001),
    (80.0, 0.01),
    (80.0, 5.0),
    (4.0, 0.0),
    (80.0, 0.0),
    (1.0, 0.0),
    (0.5, 0.0),
]
_FREQS = [0.1, 1.8, 7.0, 14.2, 28.4, 54.0, 144.0]


def _medium(eps_r, sigma, f_mhz):
    om = 2.0 * math.pi * f_mhz * 1e6
    return complex(eps_r, -sigma / (om * EPS0)), om / C0


def _both(et, kp, r_max):
    py = (
        trans.r_subdivision(et, kp, r_max),
        trans.theta_subdivision(et, kp, r_max),
    )
    assert acc.transmitted_subdivisions(et, kp, r_max) == py, (et, kp, r_max)
    return py


def _step_points(f, lo, hi):
    """Every r in (lo, hi] where the step function `f` changes, by bisection
    of a fine log scan (to adjacent doubles, or as near as the scan's
    monotone pieces allow)."""
    out = []
    xs = np.geomspace(lo, hi, 400).tolist()
    for a, b in zip(xs, xs[1:]):
        stack = [(a, b)]
        while stack:
            a_, b_ = stack.pop()
            fa, fb = f(a_), f(b_)
            if fa == fb:
                continue
            m = 0.5 * (a_ + b_)
            if m <= a_ or m >= b_:
                out.append(b_)
                continue
            stack += [(a_, m), (m, b_)]
    return out


@pytest.mark.parametrize("eps_r, sigma", _GROUNDS)
def test_the_two_lattice_rules_agree_everywhere(eps_r, sigma):
    for f_mhz in _FREQS:
        et, kp = _medium(eps_r, sigma, f_mhz)
        lam = 2.0 * math.pi / kp
        # both sides of the 2 λ_p switch of the θ step
        edge = trans._R_EDGE_LAMBDA_P * lam
        rs = np.geomspace(1e-3 * lam, trans._R_CAP_LAMBDA_P * lam, 120).tolist()
        rs += [edge * (1.0 + d) for d in (-1e-8, 0.0, 9e-10, 1.1e-9, 1e-8)]
        for r in rs:
            _both(et, kp, r)
        # both sides of every step of either integer
        for i, fn in enumerate((trans.r_subdivision, trans.theta_subdivision)):
            for r in _step_points(
                lambda r, fn=fn, et=et, kp=kp: fn(et, kp, r),
                1e-3 * lam,
                trans._R_CAP_LAMBDA_P * lam,
            ):
                below = _both(et, kp, r * (1.0 - 1e-12))[i]
                above = _both(et, kp, r * (1.0 + 1e-12))[i]
                assert below != above, (et, kp, r)


# -- a feed_break break's segments (momwire#2407) ---------------------------


def _broken(h_over_a, k, *, nseg=9, buried=False, extended=False, skip=()):
    """One wire fed at its centre segment's centre, `feed_break` on: the
    break halves that segment, so its two solved segments are `h_over_a` / 2
    radii long, and the rest `h_over_a`."""
    a = 1e-3
    h = h_over_a * a
    z = -1.0 if buried else 5.0
    length = nseg * h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=[np.array([(0.0, -length / 2, z), (0.0, length / 2, z)])],
            n_per_edge_per_wire=[[nseg]],
            feeds=[(0, length / 2, 1.0 + 0j)],
            wavelength=2.0 * math.pi / k,
            wire_radius=a,
            extended_kernel=extended,
            exact_kernel="auto",
            exact_kernel_auto_skip=skip,
            feed_break=True,
            **(SOIL if buried else {}),
        )


_BREAK_SHAPES = [{}, {"extended": True}, {"skip": (0,)}, {"buried": True}]


@pytest.mark.parametrize("shape", _BREAK_SHAPES, ids=str)
def test_the_two_gates_decide_alike_at_a_break(shape):
    """Both sides of the 20-radii rule (the halves at 20 -+ 1e-9), and of
    the estimate's threshold under it, decided the same by Python and C++."""
    x = 2.0 * SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A
    ratios = [8.0, 12.5, 25.0, x * (1 - 1e-9), x * (1 + 1e-9), 60.0, 400.0]
    seen = set()
    for r in ratios:
        for k in (1e-8, 1e-4, 1e-2, 0.1, 1.0, 6.0):
            s = _broken(r, k, **shape)
            assert s._feed_break_sites(s._build_geometry()), (r, k)
            seen.add(_assert_same_decision(s, (r, k)))
    # free space under the reduced kernel crosses the gate; the extended
    # kernel and a skipped wire never engage it there; a buried break always
    # is asked, and its soil's |k_m| crosses it too
    want = {False} if shape.get("extended") or shape.get("skip") else {False, True}
    assert seen == want


def test_an_above_ground_break_at_20_radii_is_not_asked():
    """The halves just over 20 radii: no estimate at the break, whatever k;
    just under it: the break's estimate itself. Both gates agree."""
    edge = 2.0 * SEAM.EXACT_KERNEL_AUTO_BREAK_H_OVER_A
    for k in (1e-2, 1.0, 6.0):
        over = _broken(edge * (1 + 1e-9), k)
        assert over._exact_kernel_gap_estimates() == (0.0, 0.0)
        assert _assert_same_decision(over, k) is False
        under = _broken(edge * (1 - 1e-9), k)
        h = edge * (1 - 1e-9) * 1e-3 / 2.0
        want = SEAM.gap_error_estimate(k, 1e-3, h)
        above, below = under._exact_kernel_gap_estimates()
        assert above == pytest.approx(want, rel=1e-12)
        assert below == 0.0
        # momwire#2498: an above-ground break still engages at 5e-6
        assert under.exact_kernel is (want > SEAM.EXACT_KERNEL_AUTO_GAP_ERROR)
        _assert_same_decision(under, k)
