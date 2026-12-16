"""momwire#2298: razor2p's above-ground remainder on the per-pair rule.

razor2p used to fill its above-ground Sommerfeld remainder at ONE order,
ceil(len / R_min) over the worst (path point, source segment) pair. That
order was about 3x short for the near-singular pairs (R1 ~ 2h) and charged
every pair of the fill. Now every pair fills at the base order and the pairs
the remainder's per-pair rule lists -- the rule bs2 lists its Galerkin pairs
by, `_remainder_graded_core.h` -- carry their own moments.

The reference is the OLD route at an order raised until Zin stops moving:
`Remainder.field_windows` with the pairs left unraised and the base order
replaced by `q`, spelled here by wrapping it (no production knob). On the
grazing wire below that reference moves 7e-9 from q = 130 to 162.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire import _potential_ground, _remainder_graded, _sommerfeld, razor
from momwire import bspline as _bs
from momwire.razor import RazorSolver

# The issue's bar: |dZ|/|Z| against the converged order.
CONVERGED_BAR = 1e-6
REFERENCE_Q = 162


def _wire(h, nsegs=21):
    # a horizontal 10 m dipole at height h over lossy soil, 22 m wavelength
    return dict(
        wires=[[(0.0, -5.0, h), (0.0, 5.0, h)]],
        nsegs=nsegs,
        feed_arclength=5.0,
        ground_z=0.0,
        ground_eps=(5.0, 0.001),
        ground_model="sommerfeld",
        wire_radius=0.002,
        wavelength=22.0,
        nec5_quadrature=True,
        exact_kernel="auto",
    )


def _z(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return complex(RazorSolver(**kw).compute_impedance()[0])


@pytest.fixture
def uniform(monkeypatch):
    """`uniform(q)`: the above remainder at ONE order q for every pair, the
    pairs not raised (the pre-#2298 spelling, at a chosen order)."""
    orig = _potential_ground.Remainder.field_windows

    def at(q):
        def fw(self, obs, src=None, *, raise_pairs=False, **kw):
            if raise_pairs:
                kw["n_qp"] = q
                kw.pop("observer_segments", None)
            return orig(self, obs, src, **kw)

        monkeypatch.setattr(_potential_ground.Remainder, "field_windows", fw)

    yield at
    monkeypatch.setattr(_potential_ground.Remainder, "field_windows", orig)


@pytest.fixture
def listed(monkeypatch):
    """Every `point_pairs` call's (pairs, graded pairs), so a gate proves
    the raised branch ran."""
    seen = []
    orig = _remainder_graded.point_pairs

    def pp(*a, **kw):
        out = orig(*a, **kw)
        seen.append((int(out[0].size), int((out[2] >= _remainder_graded.MIN_Q).sum())))
        return out

    monkeypatch.setattr(_remainder_graded, "point_pairs", pp)
    return seen


def test_the_grazing_wire_reaches_the_converged_order(uniform, listed):
    kw = _wire(0.05)
    z_new = _z(kw)
    assert listed and listed[0][0] > 0 and listed[0][1] > 0  # raised, graded
    # the old deck-wide order on this deck: ceil(len / 2h) = 5
    q_old = razor._remainder_qp(
        np.array([[0.0, 0.0, 0.05]]),
        np.array([[0.0, -10.0 / 42, 0.05]]),
        np.array([[0.0, 10.0 / 42, 0.05]]),
        0.0,
        3,
    )
    assert q_old == 5
    uniform(q_old)
    z_old = _z(kw)
    uniform(REFERENCE_Q)
    z_ref = _z(kw)
    # measured 1.4e-7 (new) against 4.6e-3 (the old order)
    assert abs(z_new - z_ref) / abs(z_ref) < CONVERGED_BAR
    assert abs(z_old - z_ref) / abs(z_ref) > 1e-3


def test_a_wire_clear_of_the_plane_lists_nothing_and_does_not_move(uniform, listed):
    # 4 len / (2h) = 0.87: no pair can list, so the fill is the base order's
    kw = _wire(1.1)
    z_new = _z(kw)
    assert listed == [(0, 0)]
    uniform(3)
    assert _z(kw) == z_new


def _hub(n_rad=6, h=0.02, n=8):
    # radials from a common hub 2 cm over the plane: touching segments
    seg_l, seg_r = [], []
    for k in range(n_rad):
        a = 2 * np.pi * k / n_rad
        t = np.linspace(0.0, 5.0, n + 1)
        p = np.stack([t * np.cos(a), t * np.sin(a), np.full_like(t, h)], axis=1)
        seg_l.append(p[:-1])
        seg_r.append(p[1:])
    return np.concatenate(seg_l), np.concatenate(seg_r)


@pytest.mark.parametrize("with_segments", [False, True, "mixed"])
def test_the_numpy_listing_is_the_extension_listing(monkeypatch, with_segments):
    if not _remainder_graded._acc_has("remainder_point_pairs"):
        pytest.skip("the accelerator is not loaded")
    sl, sr = _hub()
    obs = 0.5 * (sl + sr)  # each segment's centroid, as razor's path points
    obs_seg = np.arange(sl.shape[0]) if with_segments else None
    if with_segments == "mixed":
        # two observers a segment (razor's two half-paths), every third on
        # no segment: the C++ dilation forms one row per segment and a lone
        # observer's own (momwire#2323 follow-up)
        obs = np.concatenate([obs, 0.25 * sl + 0.75 * sr])
        obs_seg = np.concatenate([obs_seg, obs_seg])
        obs_seg[::3] = -1
    got = _remainder_graded.point_pairs(obs, sl, sr, 0.0, 3, obs_seg=obs_seg)
    monkeypatch.setattr(_remainder_graded, "_acc_has", lambda name: False)
    want = _remainder_graded.point_pairs(obs, sl, sr, 0.0, 3, obs_seg=obs_seg)
    assert got[0].size > 0
    for g, w in zip(got, want, strict=True):
        assert g.dtype == np.int64
        np.testing.assert_array_equal(g, w)


def test_the_numpy_moments_are_the_extension_moments(monkeypatch):
    if not _remainder_graded._acc_has("remainder_point_moments"):
        pytest.skip("the accelerator is not loaded")
    sl, sr = _hub()
    obs = 0.5 * (sl + sr)
    t = (sr - sl) / np.linalg.norm(sr - sl, axis=1)[:, None]
    pairs = _remainder_graded.point_pairs(
        obs, sl, sr, 0.0, 3, obs_seg=np.arange(sl.shape[0])
    )
    I, J, Q = pairs
    assert (Q >= _remainder_graded.MIN_Q).any() and (Q < _remainder_graded.MIN_Q).any()
    k = 2.0 * np.pi / 22.0
    r1 = _sommerfeld.max_image_distance(sl, sr, 0.0)
    grid = _sommerfeld.get_grid(
        complex(5.0, -0.001 / (k * 299792458.0 * 8.8541878188e-12)),
        k,
        r1,
        omega=k * 299792458.0,
    )
    got = _remainder_graded.point_moments(obs, t, sl, sr, t, pairs, 0.0, k, grid, 2)
    monkeypatch.setattr(_remainder_graded, "_acc_has", lambda name: False)
    want = _remainder_graded.point_moments(obs, t, sl, sr, t, pairs, 0.0, k, grid, 2)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11 * np.abs(want).max())


def test_bs2_reads_the_shared_rule():
    # one core: bs2's listing constants are the shared ones, and it lists
    # through the shared post-processing (no touch lists of its own)
    assert not hasattr(_bs, "_segment_touch_lists")
    assert not hasattr(_bs, "_dilate_pairs")
    assert _bs._REMAINDER_GRADED_C == _remainder_graded.LIST_C == 4.0
    assert _bs._REMAINDER_GRADED_MIN_Q == _remainder_graded.MIN_Q == 16
    assert _bs._REMAINDER_GRADED_EDGE_TOL == _remainder_graded.EDGE_TOL
    assert _bs._REMAINDER_QP_CAP == _remainder_graded.QP_CAP


# ----------------------------------------------------------------------
# The raised pairs through the routes that read the above remainder's
# moments other than the plain window: the fill-pair reuse (its class
# values are base-order moments, and the listed rows are written over them,
# Python's `raise_rows` and the C++ window alike) and the observer-row
# restriction (`_compute_Z_operator(rows=)`, whose windows are the dense
# windows cut to their rows).
# ----------------------------------------------------------------------


def _two_grazing_dipoles(**kw):
    return RazorSolver(
        wires=[np.array([[x, -5.0, 0.05], [x, 5.0, 0.05]]) for x in (0.0, 3.0)],
        nsegs=31,
        wire_radius=0.001,
        wavelength=20.0,
        nec5_quadrature=True,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
        feeds=[(0, 5.0, 1.0 + 0j)],
        **kw,
    )


@pytest.fixture
def reuse_on_small_decks():
    acc = _sommerfeld._acc
    if acc is None or not getattr(acc, "razor_pair_reuse_1971", False):
        pytest.skip("needs the razor pair-reuse kernels")
    acc.razor_reuse_cache_clear()
    acc.razor_reuse_set_small_deck_segs(0, 0)
    razor._PAIR_REUSE_ROUTE.clear()
    yield acc
    acc.razor_reuse_set_small_deck_segs(-1, -1)
    acc.razor_reuse_cache_clear()


@pytest.mark.parametrize("mode", [True, "verify"])
def test_the_pair_reuse_takes_the_raised_pairs(
    monkeypatch, reuse_on_small_decks, listed, mode
):
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_off = _two_grazing_dipoles(pair_reuse=False).compute_port_solution().y
        razor._PAIR_REUSE_ROUTE.clear()
        y_on = _two_grazing_dipoles(pair_reuse=mode).compute_port_solution().y
    # the reuse ran, remainder classes included, on a deck that lists pairs
    assert razor._PAIR_REUSE_ROUTE == {"reuse": 1}
    assert listed[-1][0] > 0
    # measured 5.6e-15: the classes are the base order's, the listed rows
    # are written over them as in the window without reuse
    assert np.max(np.abs(y_on - y_off) / np.abs(y_off)) < 1e-12
    # and the C++ route under the same reuse is the Python route, bit for bit
    if getattr(reuse_on_small_decks, "razor_front_proto", False):
        ctx = razor._cxx_context()
        before = dict(ctx.counters)
        monkeypatch.setattr(razor, "_RAZOR_CXX", True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_cxx = _two_grazing_dipoles(pair_reuse=mode).compute_port_solution().y
        after = razor._cxx_context().counters
        assert after["reuse_q_windows"] > before.get("reuse_q_windows", 0)
        assert np.array_equal(y_cxx, y_on)


def test_the_restricted_rows_are_the_dense_rows_with_raised_pairs(listed):
    s = _two_grazing_dipoles()
    geom = s._build_geometry()
    off = geom["seg_offsets"]
    rows = np.arange(off[1], off[2])  # the second dipole's whole wire
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = s._compute_Z_operator(geom)
        Z_c, R = s._compute_Z_operator(geom, rows=rows, compact=True)
    assert listed and all(n > 0 for n, _ in listed)
    assert R.size and np.array_equal(
        Z_c.view(np.uint64), np.ascontiguousarray(Z[R]).view(np.uint64)
    )
