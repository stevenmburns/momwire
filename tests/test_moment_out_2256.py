"""The off-edge moment kernels writing straight into a caller's block
(momwire#2256).

bs2's C++ fill evaluates a split off-edge block (radius runs, source-tube
radius runs, the phase split) as leaves, one kernel call each. Each leaf
used to return its own (d+1, d+1, n_i, n_j) tensor, which `place` then
scattered into the outermost block; now the kernel is handed the block and
its row / column maps (`mw::bspline::MomentOut`) and stores every moment at
its final place itself.

That is byte-identical only while every mapped entry receives exactly the
moment the plain call returns, and nothing else is touched. This pins it
through a test hook that calls the tiered entries the way the fill's leaves
do, on all three routes a pair can take inside the kernel: the per-pair
walk (`reference=True`), the per-row lane groups (whose interleaved store
needs the DESTINATION columns consecutive, not only the source ones), and
the mixed-row lane groups. The block is pre-filled with a sentinel, so an
entry the kernel skips, or one it writes twice in the wrong place, shows.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _bspline_kernels as BK

acc = BK._acc

pytestmark = pytest.mark.skipif(
    acc is None or not hasattr(acc, "seg_seg_full_moments_bspline_tiered_into"),
    reason="needs the C++ off-edge moment kernels with the MomentOut hook",
)

K = 2 * np.pi / (299792458.0 / 7e6)
A = 0.002
# bs2's default pair-order ladder: 8 points near, 4 from 16 lengths out
LADDER = ((16.0, 4),)
SENTINEL = complex(np.nan, -7.0)


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def _block(seed, n_i, n_j, n_per=23):
    """Four straight wires of 23 segments, one coaxial group each, every
    third row's label -1 (never EK-eligible). Columns start three segments
    in, so no lane group of four lines up with a wire's start."""
    rng = np.random.default_rng(seed)
    left, right, lab = [], [], []
    for w in range(4):
        a = rng.uniform(-6.0, 6.0, size=3)
        b = a + rng.normal(size=3) * 4.0
        u = np.linspace(0.0, 1.0, n_per + 1)
        pts = a[None, :] + u[:, None] * (b - a)[None, :]
        left.append(pts[:-1])
        right.append(pts[1:])
        lab.append(np.full(n_per, w, dtype=np.int64))
    sl, sr, g = np.concatenate(left), np.concatenate(right), np.concatenate(lab)
    gi = g[:n_i].copy()
    gi[::3] = -1
    return (
        (sl[:n_i], sr[:n_i], sl[3 : 3 + n_j], sr[3 : 3 + n_j]),
        gi,
        g[3 : 3 + n_j].copy(),
    )


def _maps(seed, n_i, n_j, cols_kind):
    """Row and column maps into a larger block (n_i + 5, n_j + 7): rows a
    shuffled subset; columns consecutive (the interleaved store), reversed
    (consecutive sources, non-consecutive destinations) or scattered."""
    rng = np.random.default_rng(seed)
    big_i, big_j = n_i + 5, n_j + 7
    rows = rng.permutation(big_i)[:n_i].astype(np.int64)
    if cols_kind == "run":
        cols = np.arange(3, 3 + n_j, dtype=np.int64)
    elif cols_kind == "reversed":
        cols = np.arange(big_j - 1, big_j - 1 - n_j, -1, dtype=np.int64)
    else:
        cols = np.sort(rng.permutation(big_j)[:n_j]).astype(np.int64)
    return rows, cols, big_i, big_j


def _call(ek, blk, gi, gj, d, reference, into=None):
    tier_t, tier_w, tier_n_qp, tier_ratio = BK._ladder_arrays(8, LADDER)
    lad = (tier_t, tier_w, tier_n_qp, tier_ratio)
    if ek:
        if into is None:
            return acc.seg_seg_full_moments_bspline_ek_tiered(
                *blk, A * A, K, d, *lad, gi, gj, A, reference, 1.5 * A
            )
        return acc.seg_seg_full_moments_bspline_ek_tiered_into(
            *blk, A * A, K, d, *lad, gi, gj, A, reference, 1.5 * A, *into
        )
    if into is None:
        return acc.seg_seg_full_moments_bspline_tiered(
            *blk, A * A, K, d, *lad, reference
        )
    return acc.seg_seg_full_moments_bspline_tiered_into(
        *blk, A * A, K, d, *lad, reference, *into
    )


def _check(ek, d, reference, cols_kind, n_i, n_j, seed=0):
    blk, gi, gj = _block(seed, n_i, n_j)
    want = _call(ek, blk, gi, gj, d, reference)
    rows, cols, big_i, big_j = _maps(seed + 1, n_i, n_j, cols_kind)
    out = np.full((d + 1, d + 1, big_i, big_j), SENTINEL, dtype=np.complex128)
    got = _call(ek, blk, gi, gj, d, reference, into=(out, rows, cols))
    assert got is None
    placed = out[:, :, rows[:, None], cols[None, :]]
    assert np.array_equal(_bits(placed), _bits(want))
    untouched = np.ones((big_i, big_j), dtype=bool)
    untouched[rows[:, None], cols[None, :]] = False
    rest = out[:, :, untouched]
    assert np.array_equal(_bits(rest), _bits(np.full_like(rest, SENTINEL)))


@pytest.mark.parametrize("ek", [False, True], ids=["reduced", "ek"])
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("cols_kind", ["run", "reversed", "scattered"])
@pytest.mark.parametrize("reference", [False, True], ids=["lanes", "walk"])
def test_each_moment_lands_at_its_mapped_place_bit_for_bit(ek, d, cols_kind, reference):
    # 41 x 61: per-row groups of four with a remainder of one column per
    # row, which the mixed-row groups take
    _check(ek, d, reference, cols_kind, 41, 61)


@pytest.mark.parametrize("n_i, n_j", [(1, 1), (3, 2), (5, 4), (2, 9), (0, 5), (6, 0)])
def test_short_and_empty_blocks(n_i, n_j):
    _check(True, 2, False, "reversed", n_i, n_j, seed=3)
    _check(False, 2, False, "scattered", n_i, n_j, seed=4)


def test_a_bad_map_is_refused():
    blk, gi, gj = _block(6, 4, 4)
    out = np.zeros((3, 3, 4, 4), dtype=np.complex128)
    with pytest.raises(RuntimeError, match="outside"):
        _call(False, blk, gi, gj, 2, False, into=(out, np.arange(4) + 1, np.arange(4)))
    with pytest.raises(RuntimeError, match="match"):
        _call(False, blk, gi, gj, 2, False, into=(out, np.arange(3), np.arange(4)))
