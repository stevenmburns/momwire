"""momwire#2494: `bend_exact_kernel` on razor2p's routes.

The correction is a Z-level term added after the fill, from the pair's
exact moments less the fill's own (`_bend_exact_kernel`), so every route
that runs razor2p's Python fill serves it unchanged:

- the fused C++ fill and the numpy fill give the same Z with it on, to the
  742 gate's bars;
- pair reuse on and off agree with it on, within pair reuse's own measured
  agreement on the hairpin (#1971: ~4e-11), since reuse shares only the
  fill's tables and the correction carries its own base;
- over a PEC ground a bent wire well clear of the plane is its free-space
  twin (wire plus image, fed antisymmetrically), the correction being in
  the free-space block of both;
- the C++ front and solve routes decline to the Python route by name;
- a straight buried deck has no bent pair, so it is the off answer; a fill
  the coaxial correction does not run on steps aside by name with the off
  answer (bent buried decks: tests/test_razor_bend_exact_kernel_buried_2494.py).
"""

import warnings

import numpy as np
import pytest

from momwire import _bend_exact_kernel as B
from momwire import _features
from momwire import razor as _razor
from momwire.razor import BendExactKernelDeclined, RazorSolver

pytestmark = pytest.mark.reach(9)

ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# A short-segment bend: two legs at 60 degrees, h/a = 1.2, the exact kernel
# on; the second leg fatter than the first (a junction radius step).
BENT = dict(
    wires=[
        [(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)],
        [(0.0, 0.0, 0.0), (0.26, 0.0, 0.15)],
    ],
    nsegs=25,
    wire_radius=[0.01, 0.012],
    wavelength=2.5,
    feed_wire_index=0,
    feed_arclength=0.15,
    extended_kernel=True,
    exact_kernel=True,
    nec5_quadrature=True,
    bend_exact_kernel=True,
)


def _zmat(s):
    return np.asarray(_quiet(lambda: s._assemble_Z(s._build_geometry(), s.k)))


def test_the_fused_and_numpy_fills_agree_with_it_on(monkeypatch):
    if not _razor._use_razor_fill_accel():
        pytest.skip("razor fill accelerator not built, or forced off for this run")
    out = []
    for force in (True, False):
        monkeypatch.setattr(_razor, "_FORCE_NUMPY", force)
        s = RazorSolver(**BENT)
        out.append((_zmat(s), s.bend_exact_kernel_pairs))
    (z_np, n_np), (z_cx, n_cx) = out
    assert n_np == n_cx > 0
    # test_razor_fill_accel_742's bar (max|dZ| / max|Z| < 1e-15, measured
    # worst 1.0e-16 there).
    assert np.abs(z_np - z_cx).max() / np.abs(z_np).max() < 1e-15


def test_it_moves_the_bent_deck(monkeypatch):
    on = RazorSolver(**BENT)
    off = RazorSolver(**dict(BENT, bend_exact_kernel=False))
    z_on, z_off = _zmat(on), _zmat(off)
    assert on.bend_exact_kernel_pairs > 0
    assert np.abs(z_on - z_off).max() / np.abs(z_off).max() > 1e-4


def _hairpin_zin(mode, bend):
    ws = [
        [[0, -5, 8], [0, 5, 8]],
        [[0, 5, 8], [0.002, 5, 8]],
        [[0.002, 5, 8], [0.002, -5, 8]],
    ]
    wires = [np.array(w, dtype=float) + [3.3, 0.0, 0.0] for w in ws]
    s = RazorSolver(
        wires=wires,
        n_per_edge_per_wire=[[21], [21], [21]],
        feeds=[(0, 5.238095238095238, 1 + 0j)],
        wire_radius=0.001,
        wavelength=20.0,
        nec5_quadrature=True,
        extended_kernel=True,
        exact_kernel=True,
        pair_reuse=mode,
        bend_exact_kernel=bend,
    )
    return complex(1.0 / _quiet(s.compute_port_solution).y[0, 0]), s


@pytest.mark.skipif(
    not _features.certified("pair_reuse", solver="razor"),
    reason="razor2p's pair reuse is not certified on this platform",
)
def test_pair_reuse_on_is_off_with_it_on():
    """The #1971 hairpin (bridge h/a 0.095, cond(Z) ~7e9): its bridge is the
    bend. Reuse on vs off moves Zin ~4e-11 with the correction off (#1971);
    on, the same bar holds, and the correction took the same pairs."""
    off, s_off = _hairpin_zin(False, True)
    on, s_on = _hairpin_zin(True, True)
    assert s_off.bend_exact_kernel_pairs == s_on.bend_exact_kernel_pairs > 0
    plain, _ = _hairpin_zin(False, False)
    assert abs(off - plain) / abs(plain) > 1e-6
    assert abs(on - off) / abs(off) < 1e-9


def test_over_pec_a_bent_wire_clear_of_the_plane_is_its_free_space_twin():
    """The bent wire 1 m up (some 80 radii over the 16-radius cap) and its
    image, fed antisymmetrically in free space: the image pairs are far
    from the region, so both decks correct the same pairs once per wire,
    and the correction moves both by the same amount.

    The twin is not exact with the exact kernel itself on: grounded and twin
    differ by 4.5e-11 of Zin with this feature off (the coaxial correction
    sees the image as an image in one and as a wire in the other). The
    feature moves Zin by 3.1e-5 here, and the two decks' moves agree to
    6e-15 of Zin."""
    up = np.array([0.0, 0.0, 1.0])
    legs = [np.array(w) + up for w in BENT["wires"]]
    mirror = np.array([1.0, 1.0, -1.0])
    twin = legs + [w * mirror for w in legs]
    drop = ("wires", "feed_wire_index", "feed_arclength", "bend_exact_kernel")
    kw = {k: v for k, v in BENT.items() if k not in drop}
    kw["wire_radius"] = 0.01

    def z(on):
        g = RazorSolver(
            wires=legs,
            ground_z=0.0,
            feeds=[(0, 0.15, 1 + 0j)],
            **kw,
            bend_exact_kernel=on,
        )
        t = RazorSolver(
            wires=twin,
            feeds=[(0, 0.15, 1 + 0j), (2, 0.15, -1 + 0j)],
            **kw,
            bend_exact_kernel=on,
        )
        zg = complex(np.atleast_1d(_quiet(g.compute_impedance)[0])[0])
        zt = complex(np.atleast_1d(_quiet(t.compute_impedance)[0])[0])
        return zg, zt, g.bend_exact_kernel_pairs, t.bend_exact_kernel_pairs

    g_off, t_off, _, _ = z(False)
    g_on, t_on, n_g, n_t = z(True)
    assert n_g > 0
    assert n_t == 2 * n_g
    shift_g, shift_t = g_on - g_off, t_on - t_off
    assert abs(shift_g) / abs(g_off) > 1e-5
    assert abs(shift_g - shift_t) / abs(g_off) < 1e-13, (shift_g, shift_t)
    gap_off = abs(g_off - t_off) / abs(g_off)
    gap_on = abs(g_on - t_on) / abs(g_on)
    assert gap_off < 1e-10
    assert abs(gap_on - gap_off) < 1e-13, (gap_on, gap_off)


def test_the_cxx_routes_decline_to_python():
    s = RazorSolver(**BENT)
    assert s._cxx_front_refusal() == "bend-exact-kernel"
    off = RazorSolver(**dict(BENT, bend_exact_kernel=False))
    assert off._cxx_front_refusal() != "bend-exact-kernel"


def test_a_straight_fat_wire_keeps_the_cxx_front_route():
    """Turned on, the correction must not take a solve it cannot change off
    the C++ front route: a straight exact-kernel wire has no bent pair."""
    kw = dict(BENT, wires=[[(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)]], wire_radius=0.01)
    on = RazorSolver(**kw)
    assert on.exact_kernel
    assert (
        on._cxx_front_refusal()
        == RazorSolver(**dict(kw, bend_exact_kernel=False))._cxx_front_refusal()
    )
    assert on.bend_exact_kernel_declined is None
    assert on.bend_exact_kernel_pairs == 0


def test_a_straight_buried_deck_is_the_off_answer():
    kw = dict(
        # A vertical clear of the plane over a detached buried radial.
        wires=[
            [(0.0, 0.0, 0.02), (0.0, 0.0, 0.5)],
            [(0.0, 0.0, -0.1), (0.4, 0.0, -0.1)],
        ],
        nsegs=11,
        wire_radius=0.01,
        wavelength=4.0,
        feed_wire_index=0,
        feed_arclength=0.1,
        ground_z=0.0,
        ground_eps=(13.0, 5e-3),
        ground_model="sommerfeld",
        exact_kernel=True,
        nec5_quadrature=True,
    )
    on = RazorSolver(**kw, bend_exact_kernel=True)
    with warnings.catch_warnings():
        # Straight wires: no bent pair, so nothing is lost and nothing warns.
        warnings.simplefilter("error", BendExactKernelDeclined)
        z_on = on.compute_impedance()[0]
    z_off = _quiet(RazorSolver(**kw, bend_exact_kernel=False).compute_impedance)[0]
    assert on.bend_exact_kernel_declined is None
    assert on.bend_exact_kernel_pairs == 0
    assert np.array_equal(np.atleast_1d(z_on), np.atleast_1d(z_off))


def test_the_numpy_moments_carry_the_fill_when_cxx_is_off(monkeypatch):
    """USE_ACCEL off: the numpy pair moments, the same Z to the moments'
    agreement (test_bend_exact_kernel_2494: 1e-11 per moment)."""
    z_cx = _zmat(RazorSolver(**BENT))
    monkeypatch.setattr(B, "USE_ACCEL", False)
    z_np = _zmat(RazorSolver(**BENT))
    assert np.abs(z_np - z_cx).max() / np.abs(z_cx).max() < 1e-12
