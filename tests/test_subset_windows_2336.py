"""momwire#2336: the buried subset fill's windows and their basis lookup.

`_accumulate_Z_subset_chunked` made one window per (observer chunk x source
run), and every buried radial is its own run, so a radial field made ~N^2
windows, each rescanning every basis's support with a mask. It now (a) finds
a window's bases through a segment-sorted index of the support slots
(`_support_lookup`), and (b) numbers its windows in the subset's compact
index and merges adjacent runs into one span (`_schedule.pack`) unless a
basis's support meets both.

Both are gated as BIT equality, not tolerance:

* the lookup returns the mask's set in the mask's order, for every window of
  a mixed deck's support (padded slots included) and of a compact remap with
  off-subset slots;
* the packed walk's Z is the unpacked walk's Z as uint64 -- square and
  row-compact (momwire#1132), at the default chunk and at one that cuts
  the runs -- and the packed walk really merged windows while holding
  apart the units `apart` names;
* NEGATIVE CONTROL: merging the units a basis straddles (the chunk-cut
  pieces of one run), ignoring `apart` and the chunk bound, fuses that
  basis's two adds into one sum, and Z moves.

Both walks here form the image block's tangent dots per unmerged rectangle,
so the k = 3 matmul's shape dependence (one matmul over a merged window
moved 4 entries of a 64-radial deck by up to 5.5e-16) is outside what this
file can see: that half is the cross-build record against main's bytes,
`scratch/2336-subset-windows/`.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import momwire.bspline as _bs
from momwire import _rotational_symmetry as RS
from momwire import _schedule
from momwire.bspline import BSplineSolver, _support_lookup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_crossing_serve_524 import A_WIRE, SOIL_A, WL7  # noqa: E402
from test_rotational_symmetry_1029 import solver as radial_solver  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore:crossing node"),
    pytest.mark.skipif(
        not (
            _bs._HAVE_BSPLINE_WINDOWED_CPLX_EPS_ACCEL
            and _bs._HAVE_BSPLINE_W_WINDOWED_CPLX_EPS_ACCEL
        ),
        reason="the windowed complex-eps assemblers are not built",
    ),
]

DEPTH = 0.15
_PACK = _schedule.pack


def mixed_deck():
    """Four buried radials junction-joined at a buried hub, each followed in
    wire order by a short detached wire 1 m up, so the buried subset is one
    run per radial and the above subset one run per parasite; a bent buried
    wire (two edges) also on the hub; the rise and the fed monopole. A
    B-spline basis lives on one wire (the hub couples through KCL), so the
    junction joins runs without any basis spanning them."""
    wires, npe = [], []
    radials, parasites = [], []
    for i in range(4):
        th = 2 * np.pi * i / 4 + 0.3
        c, s = np.cos(th), np.sin(th)
        radials.append(len(wires))
        wires.append(np.array([(5.0 * c, 5.0 * s, -DEPTH), (0.0, 0.0, -DEPTH)]))
        npe.append([10])
        parasites.append(len(wires))
        wires.append(
            np.array(
                [(3.0 * c - 0.5 * s, 3.0 * s + 0.5 * c, 1.0), (3.0 * c, 3.0 * s, 1.0)]
            )
        )
        npe.append([3])
    bent = len(wires)
    wires.append(
        np.array([(0.0, 0.0, -DEPTH), (-1.5, 0.4, -DEPTH), (-3.0, 2.0, -DEPTH)])
    )
    npe.append([4, 5])
    rise = len(wires)
    wires.append(np.array([(0.0, 0.0, -DEPTH), (0.0, 0.0, 0.0)]))
    npe.append([2])
    mono = len(wires)
    wires.append(np.array([(0.0, 0.0, 8.0), (0.0, 0.0, 0.0)]))
    npe.append([12])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=npe,
            junctions=[
                [(i, "end") for i in radials] + [(bent, "start"), (rise, "start")],
                [(rise, "end"), (mono, "end")],
            ],
            feeds=[(mono, 3.5, 1 + 0j)],
            wavelength=WL7,
            wire_radius=A_WIRE,
            ground_z=0.0,
            ground_eps=SOIL_A,
            ground_model="sommerfeld",
        )


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def _mask(supp, lo, hi):
    return np.nonzero(((supp >= lo) & (supp < hi)).any(axis=1))[0].astype(np.int64)


@pytest.fixture(scope="module")
def mixed():
    s = mixed_deck()
    geom = s._build_geometry()
    supp_seg, polys, *_ = s._build_basis_polynomials(geom)
    return s, geom, supp_seg, polys


def test_the_lookup_is_the_mask_on_every_window(mixed):
    s, geom, supp_seg, _polys = mixed
    supp = np.asarray(supp_seg, dtype=np.int64)
    n = int(geom["n_segs_total"])
    assert np.any(supp == 0) and n > 60  # padded slots name segment 0
    touching = _support_lookup(supp, n)
    for lo in range(n):
        for hi in range(lo, n + 1):
            got = touching(lo, hi)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(
                got, _mask(supp, lo, hi), err_msg=f"[{lo},{hi})"
            )
    # A compact remap: every other wire off the subset, its slots -1.
    seg_off = np.asarray(geom["seg_offsets"])
    sub = np.concatenate(
        [np.arange(seg_off[w], seg_off[w + 1]) for w in range(0, len(seg_off) - 1, 2)]
    )
    pos = np.full(n, -1, dtype=np.int64)
    pos[sub] = np.arange(sub.size)
    supp_k = pos[supp]
    assert np.any(supp_k < 0)
    touching = _support_lookup(supp_k, sub.size)
    for lo in range(sub.size):
        for hi in range(lo, sub.size + 1):
            np.testing.assert_array_equal(touching(lo, hi), _mask(supp_k, lo, hi))


def _spy_pack(monkeypatch, merge=None):
    """Record every `_schedule.pack` call; `merge` replaces it."""
    seen = []
    real = _PACK if merge is None else merge

    def spy(units, apart, chunk=None):
        spans = real(units, apart, chunk)
        seen.append((list(units), np.asarray(apart).copy(), spans))
        return spans

    monkeypatch.setattr(_schedule, "pack", spy)
    return seen


def _unpacked(units, apart, chunk=None):
    return list(units)


def _ignore_apart(units, apart, chunk=None):
    return _PACK(units, np.full(len(units), -1), None)


def _square(s, geom, supp_seg, polys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s._compute_Z_operator_buried(geom, supp_seg, polys)


def _short_chunks(monkeypatch, rows=5):
    """Every chunked fill's observer chunk `rows` high, so a run is cut."""
    monkeypatch.setattr(_schedule, "mb_rows", lambda budget_mb, row_bytes: rows)


@pytest.mark.parametrize("rows", [None, 5])
def test_the_packed_walk_is_the_unpacked_walk_bit_for_bit(mixed, monkeypatch, rows):
    s, geom, supp_seg, polys = mixed
    if rows is not None:
        _short_chunks(monkeypatch, rows)
    seen = _spy_pack(monkeypatch)
    z_packed = _square(s, geom, supp_seg, polys)
    packed = list(seen)
    seen.clear()
    monkeypatch.setattr(_schedule, "pack", _unpacked)
    z_unpacked = _square(s, geom, supp_seg, polys)
    assert np.array_equal(_bits(z_packed), _bits(z_unpacked))
    # The packed walk is not the unpacked one: some call merged runs, and
    # some call held a pair of units apart (a padded slot names segment 0;
    # under short chunks, a basis cut by a chunk boundary).
    assert packed, "the subset fill never reached _schedule.pack"
    assert any(len(spans) < len(units) for units, _a, spans in packed)
    assert any(np.any(apart >= 0) for _u, apart, _s in packed)
    if rows is not None:
        # Every observer span held to the chunk.
        obs = [sp for _u, _a, sp in packed if all(c1 - c0 <= rows for c0, c1 in sp)]
        assert obs


def test_the_row_compact_walk_is_the_unpacked_walk_bit_for_bit(monkeypatch):
    s = radial_solver(6)
    geom = s._build_geometry()
    supp_seg, polys, *_ = s._build_basis_polynomials(geom)
    rows = RS.observer_rows(s, geom)

    def fill():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return s._compute_Z_operator_buried(
                geom, supp_seg, polys, rows=rows, compact=True
            )

    seen = _spy_pack(monkeypatch)
    zc, R = fill()
    assert seen
    monkeypatch.setattr(_schedule, "pack", _unpacked)
    zc_u, R_u = fill()
    assert np.array_equal(R, R_u)
    assert np.array_equal(_bits(zc), _bits(zc_u))


def test_negative_control_merging_a_straddled_pair_moves_z(mixed, monkeypatch):
    """No B-spline basis spans two wires, so on this deck the units a basis
    straddles are the chunk-cut pieces of one run. Packed with `apart` and
    the chunk bound both ignored, each such basis's two adds become one sum."""
    s, geom, supp_seg, polys = mixed
    _short_chunks(monkeypatch)
    monkeypatch.setattr(_schedule, "pack", _unpacked)
    z_unpacked = _square(s, geom, supp_seg, polys)
    monkeypatch.setattr(_schedule, "pack", _ignore_apart)
    z_fused = _square(s, geom, supp_seg, polys)
    assert not np.array_equal(_bits(z_fused), _bits(z_unpacked))
    # ... by evaluation order alone.
    assert np.abs(z_fused - z_unpacked).max() <= 1e-12 * np.abs(z_unpacked).max()
