"""momwire#2347: the below-plane grazing check's per-source order scan.

`_below_plane_grazing_refusal` spent its time in `_quadrature.
remainder_qp_per_source`'s Python loop (one numpy pass over every observer per
source: 0.12 s at 1,059 buried segments), reached through
`_below_remainder_clear_of_floor`. The loop's first pass is now the C++ scan
`remainder_qp_pairs` runs; this file pins that the array is the numpy loop's
bit for bit, and that the check's sentences did not move."""

import math

import numpy as np
import pytest

from momwire import _quadrature
from momwire import razor as _razor
from momwire.razor import RazorSolver

from test_crossing_serve_524 import A_WIRE, SOIL_A, WL7
from test_razor_grazing_shared_1168 import _grazing_deck, _sentence


def _deck(z_end, z_mid):
    return dict(
        wires=[np.array([(0.0, 0.0, -2.0), (0.0, 0.0, z_mid), (3.0, 0.0, z_end)])],
        n_per_edge_per_wire=[[8, 10]],
        feeds=[(0, 1.0, 1 + 0j)],
        wavelength=WL7,
        wire_radius=A_WIRE,
        ground_z=0.0,
        ground_eps=SOIL_A,
        ground_model="sommerfeld",
    )


def test_a_grazing_deck_refuses_with_the_exact_sentence_on_the_default_route():
    s = RazorSolver(**_grazing_deck(), n_qp_path=8)
    want = _sentence(math.degrees(math.atan2(2e-4, 3.0)), 2e-4)
    assert s.buried_serve_refusal() == want
    with pytest.raises(ValueError) as exc:
        s.compute_impedance()
    assert str(exc.value) == want


def test_a_deep_deck_is_served():
    s = RazorSolver(**_deck(-1.0, -1.0), n_qp_path=8)
    assert s.buried_serve_refusal() is None


def _hub_radials(rng, n_rad, n_seg, depth):
    """Radials leaving one hub just under the plane: feet land on segment
    ends exactly, the case the scan must hand back as uncertain."""
    src_l, src_r = [], []
    for k in range(n_rad):
        a = 2 * np.pi * k / n_rad
        dx, dy = math.cos(a), math.sin(a)
        for i in range(n_seg):
            s0, s1 = 0.5 * i, 0.5 * (i + 1)
            src_l.append((s0 * dx, s0 * dy, -depth))
            src_r.append((s1 * dx, s1 * dy, -depth))
    src_l, src_r = np.array(src_l), np.array(src_r)
    obs = 0.5 * (src_l + src_r)
    obs = np.concatenate([obs, src_l, src_r]) + rng.normal(size=(3 * len(src_l), 3)) * 0
    return obs, src_l, src_r


@pytest.mark.parametrize("depth", [3e-3, 2e-2, 0.3])
@pytest.mark.parametrize("base", [2, 3])
def test_the_scan_is_the_numpy_loop_bit_for_bit(monkeypatch, depth, base):
    rng = np.random.default_rng(2347)
    obs, sl, sr = _hub_radials(rng, 12, 6, depth)
    args = (obs, sl, sr, 0.0, base, 192, 1.0)
    monkeypatch.setattr(_quadrature, "_QP_FORCE_NUMPY", False)
    before = dict(_quadrature._QP_PER_SOURCE_ROUTES)
    got = _quadrature.remainder_qp_per_source(*args)
    assert _quadrature._QP_PER_SOURCE_ROUTES["cpp"] == before["cpp"] + 1, (
        "the scan did not run: the accelerator is absent"
    )
    monkeypatch.setattr(_quadrature, "_QP_FORCE_NUMPY", True)
    want = _quadrature.remainder_qp_per_source(*args)
    assert got.dtype == want.dtype
    assert np.array_equal(got, want)
    if depth < 0.1:
        assert (want > base).any(), "the deck must exercise raised orders"


def test_random_decks_agree_with_the_numpy_loop(monkeypatch):
    rng = np.random.default_rng(1)
    raised = 0
    for trial in range(60):
        n, m = int(rng.integers(1, 80)), int(rng.integers(1, 120))
        sc = 10 ** rng.uniform(-2, 1)
        sl = rng.normal(size=(n, 3)) * sc
        sl[:, 2] = -np.abs(sl[:, 2]) * 0.05 - 1e-3 * sc
        sr = sl + rng.normal(size=(n, 3)) * sc * 0.3
        sr[:, 2] = np.minimum(sr[:, 2], -1e-4 * sc)
        if trial % 3 == 0:
            sr[:3] = sl[:3]
        ob = rng.normal(size=(m, 3)) * sc
        ob[:, 2] = -np.abs(ob[:, 2]) * 0.05 - 1e-3 * sc
        args = (ob, sl, sr, 0.0, 3, 192, 1.0)
        monkeypatch.setattr(_quadrature, "_QP_FORCE_NUMPY", False)
        got = _quadrature.remainder_qp_per_source(*args)
        monkeypatch.setattr(_quadrature, "_QP_FORCE_NUMPY", True)
        want = _quadrature.remainder_qp_per_source(*args)
        assert np.array_equal(got, want)
        raised += int((want > 3).sum())
    assert raised > 0


def test_the_check_reads_the_same_with_the_scan_off(monkeypatch):
    """The refusal sentence and the order array the fill reads are the same
    whichever route answered the order scan."""
    want = RazorSolver(**_grazing_deck(), n_qp_path=8).buried_serve_refusal()
    monkeypatch.setattr(_quadrature, "_QP_FORCE_NUMPY", True)
    monkeypatch.setattr(_razor, "_QP_PER_SOURCE_LAST", [])
    got = RazorSolver(**_grazing_deck(), n_qp_path=8).buried_serve_refusal()
    assert got == want
