"""momwire#2187 lever 1: a consecutive source-radius run is written through a
slice.

The extended kernel's off-edge fill splits a block whose sources span several
tube radii into one C++ call per radius (`_ek_src_runs`, momwire#1368) and
writes each call's block into the whole one through its columns. Through an
index array that write is numpy's one-core element scatter; through a slice it
is a strided copy of whole rows. Every wire's segments are consecutive
columns, so a deck whose radii change only between wires has slices only.

Gates:

- the slice route and the index route fill the SAME Z, bit for bit, free
  space and over a PEC image ground (whose image fill takes the same split);
- the slice route is what ran (counted at the producer), so the equality is
  not an untaken branch agreeing with itself;
- a radius run that is not consecutive keeps its index array, and is still
  the same Z.
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire._bspline_kernels as bk
from momwire.deck import build_solver, parse

# A thick vertical and four thin radials: two radii, each one run of
# consecutive columns.
RADIALS = (
    "CM 2187 lever 1\nCE\n"
    "GW 1 9 0 0 0.3 0 0 10.5 0.0125\n"
    "GW 2 8 0 0 0.3 10 0 0.3 0.001\n"
    "GW 3 8 0 0 0.3 0 10 0.3 0.001\n"
    "GW 4 8 0 0 0.3 -10 0 0.3 0.001\n"
    "GW 5 8 0 0 0.3 0 -10 0.3 0.001\n"
)
# Thick, thin, thick: the thick run is columns 0..6 and 15..21.
SPLIT = (
    "CM 2187 lever 1, split run\nCE\n"
    "GW 1 7 0 0 0 0 0 5 0.01\n"
    "GW 2 8 0 0 5 0 0 10 0.001\n"
    "GW 3 7 0 0 10 0 0 15 0.01\n"
)
FREE = "GE 0\nEX 0 1 1 0 1 0\nFR 0 1 0 0 7.0 0\nXQ\nEN\n"
PEC = "GE 1\nGN 1\nEX 0 1 1 0 1 0\nFR 0 1 0 0 7.0 0\nXQ\nEN\n"
SPLIT_TAIL = "GE 0\nEX 0 2 4 0 1 0\nFR 0 1 0 0 14.0 0\nXQ\nEN\n"

_runs = bk._ek_src_runs


def _as_index_arrays(ek, a):
    """The pre-#2187 producer: every run as an index array."""
    runs = _runs(ek, a)
    if runs is None:
        return None
    return [
        (np.arange(c.start, c.stop) if isinstance(c, slice) else c, b) for c, b in runs
    ]


def _z(text):
    s = build_solver(parse(text), basis="bs2", extended_kernel=True).solver
    geom = s._build_geometry()
    supp_seg, polys, *_ = s._build_basis_polynomials(geom)
    return np.asarray(s._compute_Z_operator(geom, supp_seg, polys))


@pytest.mark.parametrize("tail", [FREE, PEC], ids=["free", "pec"])
def test_the_slice_route_fills_the_index_routes_z_bit_for_bit(tail, monkeypatch):
    before = bk.EK_SRC_RUN_SLICES
    z_slice = _z(RADIALS + tail)
    assert bk.EK_SRC_RUN_SLICES > before, "no source-radius run took the slice"
    monkeypatch.setattr(bk, "_ek_src_runs", _as_index_arrays)
    z_index = _z(RADIALS + tail)
    assert np.array_equal(z_slice, z_index)


def test_a_run_that_is_not_consecutive_keeps_its_index_array(monkeypatch):
    seen = []

    def spy(ek, a):
        runs = _runs(ek, a)
        if runs is not None:
            seen.extend(type(c) for c, _b in runs)
        return runs

    monkeypatch.setattr(bk, "_ek_src_runs", spy)
    z_new = _z(SPLIT + SPLIT_TAIL)
    assert np.ndarray in seen and slice in seen, seen
    monkeypatch.setattr(bk, "_ek_src_runs", _as_index_arrays)
    assert np.array_equal(z_new, _z(SPLIT + SPLIT_TAIL))
