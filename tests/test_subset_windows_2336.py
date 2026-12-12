"""momwire#2336: the buried subset fill's basis lookup.

`_accumulate_Z_subset_chunked` made one window per (observer chunk x source
run), and every buried radial is its own run, so a radial field made ~N^2
windows, each rescanning every basis's support with a mask. It now finds a
window's bases through a segment-sorted index of the support slots
(`_support_lookup`), at a cost of the slots in the window.

The gate is equality of the set AND its order with the mask, for every
window of a mixed deck's support (padded slots included) and of a compact
remap with off-subset slots: the assemblers visit `m_idx` / `n_idx` in
order, so the same indices in another order would be a different walk.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import momwire.bspline as _bs
from momwire.bspline import BSplineSolver, _support_lookup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_crossing_serve_524 import A_WIRE, SOIL_A, WL7  # noqa: E402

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


def mixed_deck():
    """Four buried radials junction-joined at a buried hub, each followed in
    wire order by a short detached wire 1 m up, so the buried subset is one
    run per radial and the above subset one run per parasite; a bent buried
    wire (two edges) also on the hub; the rise and the fed monopole. The hub
    bases straddle every buried run, the parasites' bases none."""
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
