"""momwire#2187 lever 2: the same-edge fixup is banded to the near pairs.

The chunked fill sweeps every pair with the off-edge rule and then adds, per
same-edge pair, `(A_st + A_reg) - J`: the same-edge routine's value less the
sweep's. Measured on longwire's 1,501-segment edge, that correction is 0.67 of
the entry at |j - i| = 0 and 1.3e-3 at 1, then a flat 3e-13..9e-13 of the
entry out to 1,024, and the floor is the routine's own error (against J at
order 32 the routine errs 3e-13..9e-13 there, the sweep's J 2.7e-13 at 2 and
2e-14..3e-15 from 8 out). So the fixup now adds it only within the pair_reuse
plan's same-edge near rule, |j - i| h < NEAR_LENGTHS max(h, a): |j - i| <= 3
on a wire thinner than its segments. `bspline.py`'s comment at
`_SAME_EDGE_NEAR_LENGTHS` has the derivation.

Gates:

- the band's rule is the plan's: the Python constant equals the compiled
  `reuse::NEAR_LENGTHS`, and the offsets it gives are the plan's band;
- a near pair's correction is the whole-edge route's, bit for bit, and every
  pair outside the band takes the sweep's value;
- the band moves Z and Z_in by less than the routine's own floor (bounds
  below), the banded route counted as having run;
- ADVERSARIAL: a band of 0 (the |j - i| = 1 correction dropped) moves Z_in
  by ~1e-4, far outside the bound, so the gate can see a band too narrow;
  a band of 1 still passes, which is the rule's two offsets of margin.
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire._bspline_kernels as bk
import momwire.bspline as bs
from momwire._accel import acc as _acc
from momwire._bspline_kernels import offset_reuse_scope
from momwire.bspline import BSplineSolver, _same_edge_band
from momwire.deck import build_solver, parse

C0 = 299792458.0
# longwire's segment (49 mm, a = 1 mm) at 14 MHz, on 600 segments: one
# uniform edge. A 16 MB budget puts its fill on the chunked route, where the
# fixup runs (the tensor route overwrites same-edge blocks instead).
WIRE = [np.array([(0.0, 0.0, 0.0), (29.5, 0.0, 0.0)])]
N_SEG = 600
KW = dict(
    wires=WIRE,
    n_per_edge_per_wire=[[N_SEG]],
    wavelength=C0 / 14e6,
    wire_radius=1e-3,
    feeds=[(0, 14.75, 1 + 0j)],
    degree=2,
    extended_kernel=True,
    swept_mem_mb=16,
)

# The bounds. Out of band each moment entry changes by the routine's floor,
# at most 9.2e-13 of the entry measured on longwire, so no Z entry can move
# more than ~1e-12 of the largest; measured 5.0e-15 here (8.6e-14 on
# longwire, 3.4e-14 on yagi10). Z_in is that perturbation through the solve:
# measured 7.0e-14 here, 2.0e-14 longwire, 1.6e-13 yagi10, 6.7e-14 on a
# long wire over Sommerfeld; pinned at 1e-11.
Z_BOUND = 1e-12
ZIN_BOUND = 1e-11


def _fill(near, monkeypatch):
    monkeypatch.setattr(bs, "_SAME_EDGE_NEAR_LENGTHS", near)
    s = BSplineSolver(**KW)
    geom = s._build_geometry()
    supp_seg, polys, *_ = s._build_basis_polynomials(geom)
    assert not s._dense_tensor_fits_budget(geom["n_segs_total"])
    Z = np.asarray(s._compute_Z_operator(geom, supp_seg, polys))
    zin = complex(BSplineSolver(**KW).compute_impedance()[0])
    return Z, zin


@pytest.fixture(scope="module")
def whole_edge():
    mp = pytest.MonkeyPatch()
    try:
        return _fill(float("inf"), mp)
    finally:
        mp.undo()


def _drift(got, want):
    Z, zin = got
    Zw, zw = want
    return np.abs(Z - Zw).max() / np.abs(Zw).max(), abs(zin - zw) / abs(zw)


def test_the_band_is_the_reuse_plans_same_edge_near_rule():
    if not hasattr(_acc, "bspline_reuse_near_lengths"):
        pytest.skip("the pair_reuse accelerator is not built")
    assert bs._SAME_EDGE_NEAR_LENGTHS == _acc.bspline_reuse_near_lengths


@pytest.mark.parametrize(
    ("h", "a", "want"),
    [
        (0.05, 1e-3, 3),  # thinner than its segments: |j - i| <= 3
        (0.05, 0.05, 3),  # a = h: the same
        (0.05, 0.1, 7),  # a = 2h: |j - i| h < 8h
        (0.05, 0.06, 4),  # a = 1.2h: |j - i| h < 4.8h
    ],
)
def test_the_band_offsets(h, a, want):
    arc = np.arange(41) * h
    assert _same_edge_band(arc, a) == want


def test_an_edge_the_band_spans_or_a_non_uniform_one_keeps_the_whole_fixup():
    assert _same_edge_band(np.arange(5) * 0.05, 1e-3) is None  # 4 segments
    assert _same_edge_band(np.arange(6) * 0.05, 1e-3) == 3  # 5 segments
    graded = np.cumsum(np.r_[0.0, np.geomspace(0.01, 0.05, 40)])
    assert _same_edge_band(graded, 1e-3) is None


@pytest.mark.parametrize("toeplitz", [False, True], ids=["dense-reg", "toeplitz-reg"])
def test_a_near_pairs_correction_is_the_whole_edge_routes(toeplitz, monkeypatch):
    """Spy the combine on both routes and lay each window back onto the
    edge: inside the band the two corrections are the same doubles, so the
    band changed which pairs are corrected and nothing about how. Both reg
    forms: the pairs' own nodes, and the Toeplitz form a reuse fill whose plan
    declined takes (`offset_reuse_scope`)."""
    band = _same_edge_band(np.arange(N_SEG + 1) * (29.5 / N_SEG), 1e-3)
    assert band == 3
    real = bs._same_edge_corr

    def collect(near):
        out = []

        def spy(A_st, A_reg, J):
            c = real(A_st, A_reg, J)
            out.append(np.array(c))
            return c

        monkeypatch.setattr(bs, "_same_edge_corr", spy)
        monkeypatch.setattr(bs, "_SAME_EDGE_NEAR_LENGTHS", near)
        s = BSplineSolver(**KW)
        geom = s._build_geometry()
        supp_seg, polys, *_ = s._build_basis_polynomials(geom)
        before = bk.REG_TOEPLITZ_EDGES
        with offset_reuse_scope(toeplitz):
            s._compute_Z_operator(geom, supp_seg, polys)
        assert (bk.REG_TOEPLITZ_EDGES > before) == toeplitz
        return out

    whole = np.concatenate(collect(float("inf")), axis=2)
    assert whole.shape[2:] == (N_SEG, N_SEG)
    r0 = 0
    rows = 0
    for c in collect(4.0):
        m, nb = c.shape[2], c.shape[3]
        c0 = max(0, r0 - band)
        assert nb == min(N_SEG, r0 + m + band) - c0
        i = np.arange(r0, r0 + m)[:, None]
        j = np.arange(c0, c0 + nb)[None, :]
        near = np.abs(i - j) <= band
        ref = whole[:, :, r0 : r0 + m, c0 : c0 + nb]
        assert np.array_equal(c[:, :, near], ref[:, :, near]), (r0, m)
        r0 += m
        rows += m
    assert rows == N_SEG


def test_the_band_moves_z_and_zin_under_the_routines_floor(whole_edge, monkeypatch):
    before = bs.SAME_EDGE_BANDED_EDGES
    dz, dzin = _drift(_fill(bs._SAME_EDGE_NEAR_LENGTHS, monkeypatch), whole_edge)
    assert bs.SAME_EDGE_BANDED_EDGES > before, "the banded fixup did not run"
    assert dz < Z_BOUND, f"max |dZ| / max |Z| = {dz:.2e}"
    assert dzin < ZIN_BOUND, f"|dZin| / |Zin| = {dzin:.2e}"


def test_a_band_of_one_still_passes_which_is_the_rules_margin(whole_edge, monkeypatch):
    # NEAR_LENGTHS 2: the pairs |j - i| <= 1 corrected, 2 and 3 not.
    dz, dzin = _drift(_fill(2.0, monkeypatch), whole_edge)
    assert dz < Z_BOUND and dzin < ZIN_BOUND, (dz, dzin)


@pytest.mark.parametrize("near", [0.0, 1.0], ids=["zero", "one-length"])
def test_adversarial_a_band_of_zero_is_caught(near, whole_edge, monkeypatch):
    """Both rules leave |j - i| = 1 out of the band: measured 9.7e-4 on Z and
    2.5e-4 on Z_in, eight orders over the bound."""
    dz, dzin = _drift(_fill(near, monkeypatch), whole_edge)
    assert dzin > 1e3 * ZIN_BOUND, f"a band of 0 moved Z_in only {dzin:.2e}"
    assert dz > 1e3 * Z_BOUND, f"a band of 0 moved Z only {dz:.2e}"


# The exe's twin (`_bspline_fill_core.cpp`, `same_edge_band_offsets`): the C++
# chunked fill against `_compute_Z_dense_chunked`, bit for bit, through the
# front-half hook's compare script. The deck's Z moves when the band is
# dropped (asserted), so the equality says the C++ fill bands as Python does.
TWIN_DECK = (
    "CM 2187 the exe's band\nCE\n"
    "GW 1 3 0 0 0 0 0 0.6 0.001\n"
    "GW 2 301 0 0 0.6 14.8 0 0.6 0.001\n"
    "GE 0\nEX 0 1 2 0 1 0\nFR 0 1 0 0 14.0 0\nXQ\nEN\n"
)


def test_the_exes_chunked_fill_bands_as_python_does(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    if not hasattr(_acc, "bspline_front_geometry"):
        pytest.skip("the bspline front hook is not built")
    import glob
    import os

    libs = os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs")
    if not glob.glob(os.path.join(libs, "libscipy_openblas64_*")):
        pytest.skip("the compare script needs numpy's bundled OpenBLAS")
    root = Path(__file__).resolve().parents[1]
    deck = tmp_path / "twin.nec"
    deck.write_text(TWIN_DECK)
    done = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/core_split/bspline_front_compare.py"),
            "--chunk-mb",
            "1",
            str(deck),
        ],
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "'Z-chunked-compared': 1" in done.stdout, done.stdout[-2000:]
    assert "mismatches 0" in done.stdout


def test_the_twin_deck_is_banded_and_its_z_moves(monkeypatch):
    s = build_solver(parse(TWIN_DECK), basis="bs2").solver
    s.swept_mem_mb = 1
    geom = s._build_geometry()
    supp_seg, polys, *_ = s._build_basis_polynomials(geom)
    before = bs.SAME_EDGE_BANDED_EDGES
    Z = np.asarray(s._compute_Z_dense_chunked(geom, s.k, supp_seg, polys))
    assert bs.SAME_EDGE_BANDED_EDGES > before
    monkeypatch.setattr(bs, "_SAME_EDGE_NEAR_LENGTHS", float("inf"))
    Zw = np.asarray(s._compute_Z_dense_chunked(geom, s.k, supp_seg, polys))
    assert not np.array_equal(Z, Zw)
