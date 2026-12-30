"""razor2p's buried block, threaded where it ran serial (momwire#2345).

`_assemble_Z_below_plane(into=)` folded each row window of the below block
into Z with two numpy statements, `d_rows -= i_rows` and `_ix_accumulate`,
both single-threaded; the lazy below grid's census
(`remainder_field_proj_nodes_below`) was a serial loop. Both now run on the
OpenMP pool, and both claim Z unchanged to the bit: the fold is the same two
componentwise operations on the same operands with every Z entry written
once, and the census's marks only store 1 and its extremes are a max / min.

What this pins:

  * Z through the real constructor (`_assemble_Z`) with the fused fold equals
    the numpy pair (`_BELOW_FOLD_FUSED = False`) on the uint64 view, and the
    counters say which route each fill took: every window fused, or none;
  * the negative control ("shift", one window's image rows a row out of
    step) makes the fused fill differ, so the comparison can fail;
  * Z at one OpenMP thread equals Z at four;
  * the kernel alone against numpy on a column-major and a row-major Z with
    scattered index sets, and its refusal of a repeated index;
  * the census's marks and extremes at one thread equal those at four.
"""

from __future__ import annotations

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from momwire import razor as rz
from momwire import _sommerfeld_below as sb
from momwire._sommerfeld import grid_cpp_args
from momwire.razor import RazorSolver
from test_crossing_serve_524 import WL7, invl_deck
from test_triple_memo_1168 import _hub, _razor

# Skipped only without an accelerator at all: a built one that lacks the
# kernel is a stale build, and the counters below fail on it.
pytestmark = pytest.mark.skipif(rz._acc is None, reason="needs the accelerator")


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def _gauss(deck):
    """The deck as razor on the default (Gauss path) lane."""
    return RazorSolver(**{k: v for k, v in deck.items() if k != "junctions"})


# deck -> maker: a buried hub on both quadrature lanes, and a crossing deck
# with several above-side groups.
DECKS = {
    "hub_gauss": lambda: _gauss(_hub(1)),
    "hub_nec5": lambda: _razor(_hub(2)),
    "invl4": lambda: _razor(invl_deck(n_radials=4)),
}


def _fill(make, **flags):
    """Z of a fresh solver's fill and the below-fold counters after it."""
    for key in rz._BELOW_FOLD_ROUTES:
        rz._BELOW_FOLD_ROUTES[key] = 0
    with pytest.MonkeyPatch.context() as m:
        for name, v in flags.items():
            m.setattr(rz, name, v)
        s = make()
        Z = s._assemble_Z(s._build_geometry(), s.k)
    return np.array(Z, copy=True), dict(rz._BELOW_FOLD_ROUTES)


@pytest.mark.parametrize(
    "case",
    # hub_gauss: median 5.9 s on the PR lane at 0.111.0
    [
        pytest.param(c, marks=pytest.mark.slow) if c == "hub_gauss" else c
        for c in sorted(DECKS)
    ],
)
def test_the_fused_fold_is_the_numpy_pair_to_the_bit(case):
    make = DECKS[case]
    ref, r0 = _fill(make, _BELOW_FOLD_FUSED=False)
    got, r1 = _fill(make)
    assert r0["windows"] > 0 and r0["fused"] == 0, r0
    assert r1["fused"] == r1["windows"] == r0["windows"], r1
    assert ref.shape == got.shape
    assert np.array_equal(_bits(ref), _bits(got))


def test_a_misaligned_window_moves_the_fused_fill():
    ref, _ = _fill(DECKS["hub_nec5"])
    bad, r = _fill(DECKS["hub_nec5"], _BELOW_FOLD_CONTROL="shift")
    assert r["fused"] > 0, r
    assert not np.array_equal(_bits(ref), _bits(bad))


def test_the_fill_is_the_same_at_one_thread_and_at_four():
    make = DECKS["hub_nec5"]
    with threadpool_limits(limits=1, user_api="openmp"):
        one, r1 = _fill(make)
    with threadpool_limits(limits=4, user_api="openmp"):
        four, r4 = _fill(make)
    assert r1["fused"] > 0 and r4["fused"] == r1["fused"], (r1, r4)
    assert np.array_equal(_bits(one), _bits(four))


@pytest.mark.parametrize("order", ["F", "C"])
def test_the_kernel_is_numpy_on_scattered_rows_and_columns(order):
    rng = np.random.default_rng(2345)
    n = 97
    Z = np.asfortranarray(
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    )
    if order == "C":
        Z = np.ascontiguousarray(Z)
    z_rows = rng.permutation(n)[:23].astype(np.int64)
    cols = rng.permutation(n)[:61].astype(np.int64)
    d = rng.standard_normal((23, 61)) + 1j * rng.standard_normal((23, 61))
    i = rng.standard_normal((23, 61)) + 1j * rng.standard_normal((23, 61))
    want = Z.copy(order="K")
    dd = d.copy()
    dd -= i
    want[np.ix_(z_rows, cols)] += dd
    with threadpool_limits(limits=4, user_api="openmp"):
        rz._acc.razor_fold_rows_diff(Z, z_rows, cols, d, i)
    assert np.array_equal(_bits(Z), _bits(want))


def test_the_kernel_refuses_a_repeated_index():
    Z = np.zeros((8, 8), complex, order="F")
    d = np.ones((2, 3), complex)
    rows = np.array([1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="distinct rows"):
        rz._acc.razor_fold_rows_diff(Z, rows, np.arange(3), d, d)
    with pytest.raises(ValueError, match="distinct columns"):
        rz._acc.razor_fold_rows_diff(
            Z, np.arange(2), np.array([0, 2, 2], dtype=np.int64), d, d
        )
    assert not Z.any()


def test_the_census_is_the_same_at_one_thread_and_at_four():
    kp = 2.0 * np.pi / WL7
    eps = 13.0 - 12.84j
    lam_m = 2.0 * np.pi / abs(sb.k_medium(eps, kp))
    grid = sb.SommerfeldGridBelow(eps, kp, 6.0 * lam_m, lazy=True)
    for idx in range(len(grid._regions)):
        grid._activate(idx)
    rng = np.random.default_rng(2345)
    # Points 1 cm to 1 m down over a few wavelengths of the medium, so pairs
    # land on both sides of the cap and in several theta bands.
    obs = np.column_stack(
        [
            rng.uniform(-3, 3, 157) * lam_m,
            rng.uniform(-3, 3, 157) * lam_m,
            -rng.uniform(0.01, 1.0, 157),
        ]
    )
    src = np.column_stack(
        [
            rng.uniform(-3, 3, 211) * lam_m,
            rng.uniform(-3, 3, 211) * lam_m,
            -rng.uniform(0.01, 1.0, 211),
        ]
    )
    args = (
        obs,
        src,
        0.0,
        float(grid.r1_cap),
        float(grid.th_min),
        float(grid.th_band_floor_hi),
        float(grid.th_band_lo_hi),
        float(grid.th_band_hi),
        *grid_cpp_args(grid),
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        k1, p1, *ext1 = rz._acc.remainder_field_proj_nodes_below(*args)
    with threadpool_limits(limits=4, user_api="openmp"):
        k4, p4, *ext4 = rz._acc.remainder_field_proj_nodes_below(*args)
    assert sum(int(np.count_nonzero(m)) for m in k1) > 0
    assert sum(int(np.count_nonzero(m)) for m in p1) > 0
    for a, b in zip(k1 + p1, k4 + p4, strict=True):
        assert np.array_equal(a, b)
    assert np.array_equal(
        np.array(ext1).view(np.uint64), np.array(ext4).view(np.uint64)
    )
