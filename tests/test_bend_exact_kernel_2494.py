"""momwire#2494: `bend_exact_kernel`, razor2p's exact ring kernel on the near
non-coaxial pairs, the bent neighbour of short, fat segments
(`momwire._bend_exact_kernel`).

Held here:

- the invented decks of tests/data/bend_exact_kernel_2494 against licensed
  NEC-5 (a black box): every bend target under 0.2 % with the feature on,
  the straight-dipole controls bit for bit and the 12-gon controls no worse;
- one deck's answer pinned with the feature on, away from the off answer,
  so a disabled path fails;
- the C++ pair moments against the numpy reference, and their rho -> 0
  limit, the one-radius exact kernel the coaxial correction uses;
- continuity in the bend angle at one joint (the off route jumps where the
  two legs stop being one coaxial line; the feature removes the jump), and
  on #1368's bend deck;
- the switch: on by default (since 2026-12-27), off by the keyword False or
  the variable at "0", and the step aside where the coaxial correction does
  not run, warned only when asked for.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import RazorSolver
from momwire import _bend_exact_kernel as B
from momwire import _exact_kernel
from momwire.dropin.nec5._shell import close_deck, render
from momwire.razor import BendExactKernelDeclined

pytestmark = pytest.mark.reach(9)

DATA = Path(__file__).resolve().parent / "data" / "bend_exact_kernel_2494"
ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _input_z(printout):
    lines = printout.splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 6:
                    return complex(float(nums[4]), float(nums[5]))
    raise AssertionError("no ANTENNA INPUT PARAMETERS row in the printout")


def _refs():
    out = {}
    for line in (DATA / "nec5_ref.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, re_, im_ = line.split()
        out[name] = complex(float(re_), float(im_))
    return out


REFS = _refs()


def _render(name, on, monkeypatch):
    """razor2p's input Z for a fixture deck through the NEC-5 drop-in, and
    the pairs the correction took. Off is the variable at "0": the feature
    is on by default."""
    monkeypatch.setenv(ENV, "1" if on else "0")
    B.clear_stats()
    z = _input_z(render(close_deck((DATA / name).read_text()), basis="razor2p"))
    return z, B.STATS["pairs"]


def _rel(z, ref):
    return abs(z - ref) / abs(ref)


# ------------------------------------------------------------- the decks
# Off -> on against NEC-5, |dZin|/|Zin| %, Rocketlake avx2 (the PR's table):
# ga_36 .074 -> .083, ga_108 .536 -> .046, ga_324 1.107 -> .042; the 1 mm
# helix m9 .082 -> .013, m27 .929 -> .045; the 1 cm helix m1 .045 -> .018,
# m9 2.996 -> .100, m27 5.719 -> .070; arc_100 1.671 -> .190, arc_300
# 7.154 -> .178, arc_600 3.013 -> .137; gl_180 .133 -> .017, gl_540 .259 ->
# .017, gl_1080 .373 -> .018; rl_20 1.265 -> .044, rl_60 4.176 -> .045,
# rl_180 3.176 -> .077.
TARGETS = [
    "ga_36.nec",
    "ga_108.nec",
    "ga_324.nec",
    "poly1_108.nec",
    "poly1_324.nec",
    "n10_m9_wr0.001.nec",
    "n10_m27_wr0.001.nec",
    "n10_m1_wr0.01.nec",
    "n10_m9_wr0.01.nec",
    "n10_m27_wr0.01.nec",
    "arc_100.nec",
    "arc_300.nec",
    "arc_600.nec",
    "gl_180.nec",
    "gl_540.nec",
    "gl_1080.nec",
    "rl_20.nec",
    "rl_60.nec",
    "rl_180.nec",
]
TARGET_BAR = 2e-3


@pytest.mark.parametrize("name", TARGETS)
def test_a_bend_target_lands_within_0p2_percent_of_nec5(name, monkeypatch):
    on, pairs = _render(name, True, monkeypatch)
    assert pairs > 0, "the correction took no pair"
    assert _rel(on, REFS[name]) < TARGET_BAR, (name, on, REFS[name])


@pytest.mark.parametrize("name", ["sw_11.nec", "sw_33.nec", "sw_99.nec", "sw_297.nec"])
def test_a_straight_dipole_is_the_off_answer(name, monkeypatch):
    off, _ = _render(name, False, monkeypatch)
    on, pairs = _render(name, True, monkeypatch)
    assert pairs == 0
    assert on == off


# 12-gon (one GW per side, k segments a side), off -> on %: k1 .049 -> .049
# (no segment under 3a: the exact kernel is off), k3 .135 -> .078, k9 .055
# -> .044, k27 .051 -> .040.
@pytest.mark.parametrize(
    "name", ["poly12_k1.nec", "poly12_k3.nec", "poly12_k9.nec", "poly12_k27.nec"]
)
def test_a_polygon_control_is_no_worse(name, monkeypatch):
    off, _ = _render(name, False, monkeypatch)
    on, _ = _render(name, True, monkeypatch)
    assert _rel(on, REFS[name]) <= _rel(off, REFS[name]) + 1e-7


@pytest.mark.parametrize("name", ["arc_30.nec", "gl_60.nec", "ga_12.nec"])
def test_a_deck_with_no_segment_under_3_radii_is_the_off_answer(name, monkeypatch):
    """razor2p's exact kernel is "auto" (on where a segment is under 3a), and
    the feature acts only where the coaxial correction does: arc_30 (h/a
    3.9) and gl_60 (4.4) are the off answer. The study's correction applied
    alone took arc_30 from .42 to .30 % and gl_60 from .008 to .021 %."""
    off, _ = _render(name, False, monkeypatch)
    on, pairs = _render(name, True, monkeypatch)
    assert pairs == 0
    assert on == off


def test_one_deck_is_pinned_on_and_away_from_off(monkeypatch):
    """The adversarial pin: fails if the correction's path is disabled."""
    off, _ = _render("ga_324.nec", False, monkeypatch)
    on, pairs = _render("ga_324.nec", True, monkeypatch)
    assert off == complex(71.121, -89.578)
    assert on == complex(72.319, -89.853), on
    assert pairs == 11664
    assert abs(on - off) > 1.0


# ------------------------------------------------------------ the kernel
def _random_pairs(n, seed):
    rng = np.random.default_rng(seed)
    a2 = rng.uniform(1e-3, 1e-2, n)
    h = a2 * rng.uniform(0.1, 4.0, n)
    a1 = np.hypot(a2 * rng.uniform(0.0, 2.0, n), a2 * rng.uniform(0.3, 1.5, n))
    c = -h * rng.uniform(-6.0, 7.0, n)
    a1[: n // 8] = a2[: n // 8]  # the one-radius limit, exactly
    return c, h, a1, a2


def test_the_cxx_pair_moments_are_the_numpy_reference():
    if not B._HAVE_ACCEL:
        pytest.skip("no accelerator")
    c, h, a1, a2 = _random_pairs(400, 7)
    k = 2 * np.pi / 1.3
    cx = B.pair_moments(c, h, a1, a2, k)
    ref = B._pair_moments_numpy(c, h, a1, a2, k)
    scale = np.abs(ref).max(axis=0)
    # The point TU's agreement (not bit-exact: the numpy near series sizes
    # itself per call, test_exact_kernel_two_radius_1438).
    assert np.max(np.abs(cx - ref) / scale) < 1e-11


def test_the_cxx_pair_moments_are_thread_stable():
    if not B._HAVE_ACCEL:
        pytest.skip("no accelerator")
    from momwire._accel import acc

    c, h, a1, a2 = _random_pairs(300, 11)
    k = 2 * np.pi / 2.0
    outs = []
    for nt in (1, 4):
        out = np.empty((2, c.size), dtype=np.complex128)
        acc.bend_exact_kernel_moments(c, h, a1, a2, k, 2, *B._rules(), out, nt)
        outs.append(out)
    assert np.array_equal(outs[0], outs[1])


@pytest.mark.parametrize("c_over_h", [0.2, 1.0, 3.0])
def test_the_rho_to_zero_limit_is_the_coaxial_exact_kernel(c_over_h):
    """rho' = sqrt(rho^2 + a^2) -> a: the two-radius moments tend to the
    one-radius exact kernel's, continuously (the observer just past the
    source's end, as on a bent neighbour)."""
    a, h, k = 0.01, 0.02, 2 * np.pi / 2.0
    c = np.array([c_over_h * h])
    one = B.pair_moments(c, [h], [a], [a], k)
    for rho in (1e-2 * a, 1e-4 * a, 1e-6 * a):
        two = B.pair_moments(c, [h], [np.hypot(rho, a)], [a], k)
        rel = np.max(np.abs(two - one) / np.abs(one))
        # O((rho/a)^2): rho'/a - 1 = (rho/a)^2 / 2 to first order.
        assert rel < 2.0 * (rho / a) ** 2 + 1e-13, (rho, rel)
    ref = _exact_kernel.point_moments(c[0], h, a, k, 2)
    assert np.allclose(one[:, 0], ref, rtol=1e-11, atol=0)


@pytest.mark.parametrize("stepped", [True, False])
def test_the_pairs_it_leaves_to_the_coaxial_correction_are_that_correction_s(stepped):
    """`_owner_labels` reads the grouping directly; the pairs it calls owned
    are exactly those sharing a `coaxial_groups` group or a listed
    `coaxial_lines` line. Two coaxial legs (radius-stepped, or not) and a
    bent third."""
    from momwire import _exact_kernel_seam as seam

    radii = [0.01, 0.012, 0.012, 0.01] if stepped else 0.01
    s = RazorSolver(
        wires=[
            [(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)],
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.3)],
            [(0.0, 0.0, 0.3), (0.2, 0.0, 0.4)],
            [(0.0, 0.0, 0.5), (0.0, 0.0, 0.8)],
        ],
        nsegs=15,
        wire_radius=radii,
        wavelength=2.0,
    )
    geom = s._build_geometry()
    seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
    seg_a = np.asarray(s._medium_seg_radius(geom), dtype=float)
    seg_r = seg_p0 + seg_h[:, None] * seg_t
    labels, line = B._owner_labels(seg_p0, seg_r, seg_t, seg_a)
    mine = (labels[:, None] == labels[None, :]) | (line[:, None] == line[None, :])
    ref_lab, _g = seam.coaxial_groups(seg_p0, seg_r, seg_t, seg_a)
    ref = ref_lab[:, None] == ref_lab[None, :]
    lines = seam.coaxial_lines(seg_p0, seg_r, seg_t, seg_a, ref_lab)
    for S, _lab in lines:
        ref[np.ix_(S, S)] = True
    assert (len(lines) > 0) == stepped
    assert np.array_equal(mine, ref)


# -------------------------------------------------------------- continuity
A, L, N, LAM = 0.01, 0.5, 25, 2.2


def _kinked(theta_deg, bend, **kw):
    t = np.radians(theta_deg)
    wire = [[0, 0, -L], [0, 0, 0], [L * np.sin(t), 0, L * np.cos(t)]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = RazorSolver(
            wires=[wire],
            n_per_edge_per_wire=[[N, N]],
            wire_radius=A,
            wavelength=LAM,
            feeds=[(0, 0.24, 1 + 0j)],
            extended_kernel=True,
            exact_kernel=True,
            nec5_quadrature=True,
            bend_exact_kernel=bend,
            **kw,
        )
        z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
    return z, s


def test_zin_is_continuous_through_a_bend_angle_of_zero():
    """One joint of two 25-segment legs (h/a = 2), the exact kernel on.

    `coaxial_groups`' tolerance keeps the legs one line through 1e-6 degree;
    at 1e-4 degree they part, and that is the route's theta = 0+. There the
    off route jumps (3.8e-5 of Zin, measured: the line's pairs leave the
    exact kernel for the series at once), and with the feature on the step
    is 5.9e-7, what the pairs past its far cap (16 radii) still carry. From
    1e-4 to 1e-1 degree the on route moves by less than its own step at 0+."""
    z0, _ = _kinked(0.0, False)
    z0_on, s0 = _kinked(0.0, True)
    assert z0_on == z0 and s0.bend_exact_kernel_pairs == 0
    off, _ = _kinked(1e-4, False)
    on, s = _kinked(1e-4, True)
    assert s.bend_exact_kernel_pairs > 0
    jump_off = abs(off - z0) / abs(z0)
    jump_on = abs(on - z0) / abs(z0)
    assert jump_off > 2e-5, jump_off
    assert jump_on < 2e-6, jump_on
    on_far, _ = _kinked(1e-1, True)
    assert abs(on_far - on) / abs(z0) < 2e-6


def test_the_1368_bend_deck_stays_continuous_with_the_feature_on():
    """#1368's bend deck (50 mm wire, h/a 18): with the exact kernel and the
    feature on, a 0.02 degree bend moves Zin by under #1368's continuity bar
    from the straight wire, as it does off."""
    C0 = 299792458.0
    wl = C0 / 7e6

    def deck(alpha_deg):
        al = np.radians(alpha_deg)
        p0, p1 = np.array([0.0, 0.0, 10.0]), np.array([10.0, 0.0, 10.0])
        p2 = p1 + 11.0 * np.array([np.cos(al), np.sin(al), 0.0])
        h = 10.0 / 11
        return dict(
            wires=[np.array([p0, p1, p2])],
            n_per_edge_per_wire=[[11, 12]],
            feeds=[(0, np.floor(5.0 / h + 1e-9) * h, 1 + 0j)],
            wavelength=wl,
            wire_radius=0.05,
            extended_kernel=True,
            exact_kernel=True,
            nec5_quadrature=True,
        )

    def z(alpha, bend):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = RazorSolver(**deck(alpha), bend_exact_kernel=bend)
            return complex(np.atleast_1d(s.compute_impedance()[0])[0]), s

    z0, _ = z(0.0, True)
    zb, s = z(0.02, True)
    assert s.bend_exact_kernel_pairs > 0
    assert abs(zb - z0) <= 1e-3, abs(zb - z0)


# --------------------------------------------------------------- the switch
def test_on_by_default_and_the_keyword_wins(monkeypatch):
    # On by default since 2026-12-27 (Steve); the keyword False and the
    # variable at "0" give the route before it, and the keyword wins.
    z_default, s = _kinked(1.0, None)
    assert s.features_bound["bend_exact_kernel"] is True
    assert s.bend_exact_kernel_pairs > 0
    z_off, s = _kinked(1.0, False)
    assert s.features_bound["bend_exact_kernel"] is False
    assert s.bend_exact_kernel_pairs == 0
    assert z_off != z_default
    monkeypatch.setenv(ENV, "0")
    z_env_off, s = _kinked(1.0, None)
    assert s.features_bound["bend_exact_kernel"] is False
    assert s.bend_exact_kernel_pairs == 0
    assert z_env_off == z_off
    _z, s = _kinked(1.0, True)
    assert s.features_bound["bend_exact_kernel"] is True
    assert s.bend_exact_kernel_pairs > 0


def _bent_buried(radius=0.01, **kw):
    """A vertical clear of the plane over a bent buried radial pair."""
    return dict(
        wires=[
            [(0.0, 0.0, 0.02), (0.0, 0.0, 0.5)],
            [(0.0, 0.0, -0.1), (0.4, 0.0, -0.1), (0.4, 0.3, -0.1)],
        ],
        n_per_edge_per_wire=[[24], [20, 15]],
        wire_radius=radius,
        wavelength=4.0,
        feeds=[(0, 0.1, 1 + 0j)],
        ground_z=0.0,
        ground_eps=(13.0, 5e-3),
        ground_model="sommerfeld",
        nec5_quadrature=True,
        **kw,
    )


def _declined_warnings(make):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        s = make()
        s.compute_impedance()
    return s, [w for w in seen if issubclass(w.category, BendExactKernelDeclined)]


def test_stepping_aside_where_nothing_is_lost_is_silent():
    """Asked for, no warning where there is nothing to correct: the coaxial
    kernel off, or a straight fat wire."""
    off_kernel = dict(
        wires=[[[0, 0, -L], [0, 0, 0], [0.1, 0, L]]],
        n_per_edge_per_wire=[[N, N]],
        wire_radius=A,
        wavelength=LAM,
        feeds=[(0, 0.24, 1 + 0j)],
        exact_kernel=False,
        nec5_quadrature=True,
    )
    straight = dict(
        off_kernel, wires=[[[0, 0, -L], [0, 0, L]]], n_per_edge_per_wire=[[2 * N]]
    )
    straight_fat = dict(straight, exact_kernel=True)
    for kw in (off_kernel, straight, straight_fat):
        s, seen = _declined_warnings(
            lambda kw=kw: RazorSolver(**kw, bend_exact_kernel=True)
        )
        assert not seen, [str(w.message) for w in seen]
        assert s.bend_exact_kernel_pairs == 0


def test_a_buried_bent_fat_deck_is_corrected_silently(monkeypatch):
    """The buried radial's bend is in the below medium's own fill, which the
    correction serves (tests/test_razor_bend_exact_kernel_buried_2494.py):
    nothing is declined, so nothing warns, whichever switch asked."""

    def run(bend):
        return _declined_warnings(
            lambda: RazorSolver(
                **_bent_buried(exact_kernel=True), bend_exact_kernel=bend
            )
        )

    for bend in (True, None, False):
        s, seen = run(bend)
        assert not seen
        assert (s.bend_exact_kernel_pairs > 0) is (bend is not False)
    monkeypatch.setenv(ENV, "1")
    s, seen = run(None)
    assert not seen and s.bend_exact_kernel_pairs > 0


def test_it_steps_aside_where_the_coaxial_correction_does_not_run():
    s = RazorSolver(
        wires=[[[0, 0, -L], [0, 0, 0], [0.1, 0, L]]],
        n_per_edge_per_wire=[[N, N]],
        wire_radius=A,
        wavelength=LAM,
        feeds=[(0, 0.24, 1 + 0j)],
        exact_kernel=False,
        nec5_quadrature=True,
        bend_exact_kernel=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", BendExactKernelDeclined)
        s.compute_impedance()  # the kernel is off: nothing is lost
    assert (
        "coaxial exact-kernel correction does not run" in s.bend_exact_kernel_declined
    )
    assert s.bend_exact_kernel_pairs == 0
