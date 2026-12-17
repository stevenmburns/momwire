"""bs2's tiled window assembly on split moments (momwire#2256).

With `pair_reuse` on, each tile of a window's Z is assembled from the class
values (momwire#2166). The tile's moments are now written as real and
imaginary planes (`window_tile_split`) and assembled by the split lane
kernel (`assemble_Z_bspline_windowed_lanes_split`), which forms each real
quantity once per entry where the packed kernel formed it once per part.
Every entry's operations are the packed kernel's, so Z is the gathered
window's to the bit:

- on every degree, and on column lists that make the kernel's lane groups
  contiguous runs of J, runs patched at a wire's end, staged groups
  (shuffled, strided, reversed) and part-live groups;
- and the split kernel is the one that ran, by its own count, on the builds
  that compile it (`windowed_tiles_split`), the packed tile elsewhere.

Groups holding a wire's end basis -- whose missing wings name segment 0 with
zero polynomials -- read J in place with those lanes patched, rather than
staged; the rows here cross the reflector's end so that path runs.
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire.bspline as bs

from _reuse_seam import bs2

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(
        bs._acc is None
        or "split_tiles" not in dict(bs._acc.bspline_reuse_window_counts()),
        reason="bs2's split window assembly is not built",
    ),
]

LAM = 21.1
#: Whether this build's tiles run a lane kernel (else one source call fills
#: the window and the windowed reference loop runs on it), and whether that
#: kernel is the split one (the AVX2 and AVX-512 builds; the x86-64 baseline
#: keeps the packed tile).
LANES = bool(getattr(bs._acc, "windowed_lanes_1290", False))
SPLIT = bool(getattr(bs._acc, "windowed_tiles_split", False))


@pytest.fixture(autouse=True)
def _fresh():
    acc = bs._acc
    acc.bspline_reuse_cache_clear()
    acc.bspline_reuse_set_small_deck_segs(0)
    acc.bspline_reuse_set_window_probe(0)
    acc.bspline_reuse_set_cost_rule(False)
    yield
    acc.bspline_reuse_set_cost_rule(True)
    acc.bspline_reuse_set_small_deck_segs(-1)
    acc.bspline_reuse_cache_clear()


def _yagi(degree):
    """Reflector, driver and six identical directors: one radius, so
    reciprocal pairs share classes and the transposed copy is exercised."""
    Ld = 0.47 * LAM
    elems = [(1.05 * Ld, 22), (Ld, 21)] + [(0.95 * Ld, 20)] * 6
    wires = [
        np.array([[0.2 * LAM * i, -L / 2, 0.0], [0.2 * LAM * i, L / 2, 0.0]])
        for i, (L, _n) in enumerate(elems)
    ]
    return bs2(
        wires=wires,
        n_per_edge_per_wire=[[m] for _L, m in elems],
        feeds=[(1, None, 1.0 + 0j)],
        wavelength=LAM,
        wire_radius=0.006,
        degree=degree,
        pair_reuse=True,
        swept_mem_mb=1,
    )


def _columns(order, nb):
    idx = np.arange(nb, dtype=np.int64)
    if order == "shuffled":
        np.random.default_rng(2256).shuffle(idx)
    elif order == "strided":
        idx = np.concatenate([idx[::3], idx[1::3], idx[2::3]])
    elif order == "reversed":
        idx = idx[::-1].copy()
    elif order == "sparse":
        idx = idx[np.random.default_rng(7).random(nb) < 0.6]
    return np.ascontiguousarray(idx)


@pytest.mark.parametrize("order", ["all", "shuffled", "strided", "reversed", "sparse"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_a_split_window_is_the_gathered_windows_sum_to_the_bit(degree, order):
    s = _yagi(degree)
    geom = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(geom)
    plan = s._reuse_plan(geom)
    assert plan is not None, s.pair_reuse_declined
    ek = s._ek_spec(geom) if s.extended_kernel else None
    ladder = s._fill_ladder(s.k, geom["seg_l"], geom["seg_r"], ek)
    values = s._reuse_values(plan, geom, s.k, ladder, ek)
    supp = np.ascontiguousarray(supp, dtype=np.int64)
    polys = np.ascontiguousarray(polys, dtype=np.float64)
    tan = np.ascontiguousarray(geom["tangents"], dtype=np.float64)
    n = tan.shape[0]
    nb = supp.shape[0]
    # Rows across the reflector's end into the driver: a basis whose wings
    # leave the window, so a lane group's (a, b) is partly live.
    r0, r1 = 10, 37
    m_idx = np.nonzero(((supp >= r0) & (supp < r1)).any(axis=1))[0].astype(np.int64)
    n_idx = _columns(order, nb)
    args = (float(s.omega), float(s.eps), float(s.mu))
    rng = np.random.default_rng(degree)
    Z0 = np.asfortranarray(
        rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    )
    # The gathered route: the window written whole, the windowed kernel.
    J = np.empty((degree + 1, degree + 1, r1 - r0, n), dtype=np.complex128)
    plan.gather(values, r0, r1, J)
    ref = Z0.copy(order="F")
    bs._acc.assemble_Z_bspline_windowed(
        J, supp, polys, tan, m_idx, n_idx, r0, r1, 0, n, *args, ref, 0
    )
    got = Z0.copy(order="F")
    before = dict(bs._acc.bspline_reuse_window_counts())
    plan.assemble(
        values, r0, r1, None, None, None, supp, polys, tan, m_idx, n_idx, *args, got
    )
    after = dict(bs._acc.bspline_reuse_window_counts())
    if LANES:
        tiles = after["tiles"] - before["tiles"]
        assert tiles > 0
        assert after["split_tiles"] - before["split_tiles"] == (tiles if SPLIT else 0)
    assert got.tobytes() == ref.tobytes()
    assert not np.array_equal(got, Z0)
