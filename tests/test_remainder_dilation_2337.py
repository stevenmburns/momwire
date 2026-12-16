"""momwire#2337: bs2's one-ring dilation of its listed remainder pairs.

`_remainder_qp_pairs` (and the below/below and Sinusoidal-Galerkin listings
beside it) spread each symmetrised listed pair (i, j, q) to every (a, b)
with a touching i and b touching j, then kept each distinct pair at its
largest q: rows, then columns, a `unique` between. At a hub of N radials
that is N^3 entries per side (37.6M at 256 radials for 861k distinct pairs,
4.6 s), and the C++ twin (`raised_pairs_on`) did the same with a std::map.

Both now reach `graded::dilate_pairs`, which forms one output row at a time
(touching is symmetric, so row a is the pairs on the rows touching a, spread
over their sources' touch lists). The numpy body stays as the reference;
these tests hold the accelerator's arrays to it element for element, dtype
and order included, on a hub, on a mixed deck (a hub with a hat ring, a
separate straight wire, lone segments), and with a restricted row set.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from momwire import _remainder_graded, _sinusoidal_mp
from momwire import bspline as _bs

pytestmark = pytest.mark.skipif(
    not _remainder_graded._acc_has("remainder_dilate_pairs"),
    reason="the accelerator is not loaded",
)


def _hub(n_rad=8, h=0.02, n=6, hat=False):
    # radials from a common hub just over the plane: a hub of touching
    # segments, optionally joined at their tips by a ring (a hat)
    seg_l, seg_r = [], []
    tips = []
    for k in range(n_rad):
        a = 2 * np.pi * k / n_rad
        t = np.linspace(0.0, 3.0, n + 1)
        p = np.stack([t * np.cos(a), t * np.sin(a), np.full_like(t, h)], axis=1)
        seg_l.append(p[:-1])
        seg_r.append(p[1:])
        tips.append(p[-1])
    if hat:
        tips = np.array(tips)
        seg_l.append(tips)
        seg_r.append(np.roll(tips, -1, axis=0))
    return np.concatenate(seg_l), np.concatenate(seg_r)


def _mixed():
    # the hatted hub, a straight grazing wire well clear of it, and two lone
    # segments that touch nothing
    hl, hr = _hub(hat=True)
    t = np.linspace(-2.0, 2.0, 9)
    w = np.stack([np.full_like(t, 8.0), t, np.full_like(t, 0.03)], axis=1)
    lone_l = np.array([[-8.0, 0.0, 0.05], [-8.0, 3.0, 0.5]])
    lone_r = np.array([[-7.5, 0.0, 0.05], [-8.0, 3.5, 0.5]])
    return np.concatenate([hl, w[:-1], lone_l]), np.concatenate([hr, w[1:], lone_r])


_SOLVER = types.SimpleNamespace(n_qp_sommerfeld=3)


def _both(monkeypatch, f):
    got = f()
    with monkeypatch.context() as m:
        m.setattr(_remainder_graded, "_acc_has", lambda name: False)
        want = f()
    return got, want


def _same(got, want):
    for g, w in zip(got, want, strict=True):
        assert g.dtype == np.int64 and w.dtype == np.int64
        np.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("deck", ["hub", "mixed"])
def test_the_listing_is_the_numpy_listing(monkeypatch, deck):
    sl, sr = _hub() if deck == "hub" else _mixed()
    n = sl.shape[0]
    got, want = _both(
        monkeypatch,
        lambda: _bs.BSplineSolver._remainder_qp_pairs(_SOLVER, sl, sr, 0.0),
    )
    assert got[0].size > 0
    _same(got, want)
    # a restricted fill's observers: scattered, and one hub segment
    for obs in (np.arange(0, n, 5), np.array([0])):
        got, want = _both(
            monkeypatch,
            lambda obs=obs: _bs.BSplineSolver._remainder_qp_pairs(
                _SOLVER, sl, sr, 0.0, obs=obs
            ),
        )
        assert got[0].size > 0
        _same(got, want)
    # the Sinusoidal-Galerkin route's listing, which shares the dilation
    xg, _ = np.polynomial.legendre.leggauss(3)
    tq = 0.5 * (xg + 1.0)
    nodes = sl[:, None, :] + tq[None, :, None] * (sr - sl)[:, None, :]
    got, want = _both(
        monkeypatch,
        lambda: _sinusoidal_mp.remainder_raised_pairs(nodes, sl, sr, 0.0, 3, n),
    )
    _same(got, want)


def test_the_below_listing_is_the_numpy_listing(monkeypatch):
    sl, sr = _hub(h=-0.03)
    got, want = _both(
        monkeypatch,
        lambda: _bs.BSplineSolver._below_remainder_pairs(_SOLVER, sl, sr, 0.0, 3),
    )
    assert got[0].size > 0
    _same(got, want)


def test_arbitrary_pairs_dilate_as_the_numpy_body(monkeypatch):
    # random listed pairs on the mixed deck: repeats, both orders of a pair,
    # rows and sources with nothing touching, orders of every size
    sl, sr = _mixed()
    n = sl.shape[0]
    ptr, idx = _remainder_graded.segment_touch_lists(sl, sr)
    rng = np.random.default_rng(2337)
    I = rng.integers(0, n, 400)
    J = rng.integers(0, n, 400)
    Q = rng.integers(4, 193, 400)
    I = np.concatenate([I, I[:50], J[:50]])
    J = np.concatenate([J, J[:50], I[:50]])
    Q = np.concatenate([Q, Q[:50] + 1, Q[:50] - 1])
    for rows in (None, np.sort(rng.choice(n, 20, replace=False)), np.array([n - 1])):
        got, want = _both(
            monkeypatch,
            lambda rows=rows: _remainder_graded.dilate_pairs(
                ptr, idx, I, J, Q, n, rows
            ),
        )
        _same(got, want)
    # a key over more segments than the touch lists hold (SG keys its pairs
    # over the whole class list)
    got, want = _both(
        monkeypatch, lambda: _remainder_graded.dilate_pairs(ptr, idx, I, J, Q, n + 7)
    )
    _same(got, want)


def test_the_binding_refuses_what_it_cannot_index():
    acc = _bs._sommerfeld._acc
    sl, sr = _hub()
    n = sl.shape[0]
    ptr, idx = _remainder_graded.segment_touch_lists(sl, sr)
    one = np.array([0])
    with pytest.raises(ValueError):
        acc.remainder_dilate_pairs(ptr, idx, np.array([n]), one, one, n)
    with pytest.raises(ValueError):
        acc.remainder_dilate_pairs(ptr[:-1], idx, one, one, one, n)
    with pytest.raises(ValueError):
        acc.remainder_dilate_pairs(ptr, idx, one, one, one, n, np.array([-1]))
