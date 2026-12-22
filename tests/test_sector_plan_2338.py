"""bs2's sector routes stop planning and serving the whole deck where the
kept rows do not need it (momwire#2338).

A sector route fills one sector's rows against every source. Four pieces of
its fill still walked the whole deck:

* the buried close pairs (`_add_close_pair_class`) formed every census pair
  and dropped the unkept rows at the scatter; they now form only the pairs
  that write a kept row (`_bspline_close_pairs.kept_pairs`);
* the crossing table's restricted serve asked every point of an unread far
  block whether the table was settled there, and handed the table every
  point of an unread direct spec; both now ask a tree of the block's
  bounding boxes first (`tree_settled`, `CrossingCheb::settled_range`), and
  form the points only where a box cannot answer;
* every far block's dense-or-ACA route counted every one of its rho before
  deciding; it now stops once the distinct ones seen decide it
  (`dense_beats_aca`'s early exit, square fills included);
* the restricted direct groups copied the whole memo's key planes per group,
  and the corner terms scanned an end's whole value vector once per end pair.

Each is bookkeeping: what is formed is the same arithmetic on the same
operands, so the kept rows must not move by a bit. The gates, and why each
is not green by construction:

* the rows are the square serve's, bit for bit, at the production seam
  (`_crossing_cheb_serve`, as tests/test_sector_rows_cheb_2320.py checks it),
  with every piece on;
* every piece ran: its counters move on r16, and the helper that says so
  fails with the piece switched off (the red control);
* the route's compact Z is the same bytes with each piece off and on, and
  the far blocks skipped are the same count either way (the extent tree
  answers `block_settled`'s question, never a different one).

The deck is invented: tests/data/symmetry_rows_2320/r16.nec (an 8 m vertical
over 16 radials sloping into the soil, 7 MHz).
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _aca, _bspline_close_pairs, _features, bspline
from momwire._accel import acc
from momwire.deck import build_solver, parse

DATA = Path(__file__).resolve().parent / "data"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "bspline_range_settled"),
        reason="needs the accelerator's #2338 hooks",
    ),
    pytest.mark.skipif(
        _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
        reason="numpy bundles no OpenBLAS: the Python table route serves the shipped way",
    ),
]
_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="bit identity is Linux's contract alone"
)

# the #2338 counters of the C++ serve (`bspline_serve_bookkeeping`)
_KEYS = (
    "far_skipped",
    "far_range_skipped",
    "far_point_checks",
    "direct_unread",
    "direct_range_skipped",
    "aca_early",
    "range_hits",
)


@pytest.fixture
def no_features(monkeypatch):
    """Every feature variable (and alias) unset, the route asked for."""
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside; this module's subject is the route's own machinery, so
    # it runs on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    monkeypatch.setenv(ROT, "1")
    return monkeypatch


def _route(monkeypatch):
    """`(compact Z sha256, C++ counters, close-pair counters)` of r16's
    sector route, every restricted fill's Z hashed at the production seam
    (`_compute_Z_operator`)."""
    zs = []
    orig = bspline.BSplineSolver._compute_Z_operator

    def grab(self, geom, supp_seg, polys, *a, rows=None, compact=False, **k):
        out = orig(self, geom, supp_seg, polys, *a, rows=rows, compact=compact, **k)
        if rows is not None:
            Z = out[0] if compact else out
            zs.append(hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest())
        return out

    monkeypatch.setattr(bspline.BSplineSolver, "_compute_Z_operator", grab)
    acc.bspline_serve_bookkeeping(True)
    for k in _bspline_close_pairs.KEPT_STATS:
        _bspline_close_pairs.KEPT_STATS[k] = 0
    text = (DATA / "symmetry_rows_2320" / "r16.nec").read_text()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = build_solver(parse(text), basis="bs2").solver
        solver.compute_port_solution()
    assert solver._rotational_map is not None
    assert solver._rotational_map.n_sectors == 16
    book = acc.bspline_serve_bookkeeping(True)
    assert len(zs) == 1, "the route filled no restricted Z"
    return zs[0], {k: book[k] for k in _KEYS}, dict(_bspline_close_pairs.KEPT_STATS)


def _assert_planned(book, cp):
    """Every #2338 piece ran: the extent tree settled unread far blocks and
    direct specs, the early exit decided far blocks, and the close pairs kept
    a strict subset of the census."""
    assert book["range_hits"] > 0, "no bounding box settled a sub-block"
    assert book["far_range_skipped"] > 0, "no unread far block was settled by the tree"
    assert book["direct_range_skipped"] > 0, "every unread direct spec was formed"
    assert book["aca_early"] > 0, "no far block's route was decided early"
    assert cp["calls"] > 0, "the close pairs kept every census pair"
    assert 0 < cp["kept"] < cp["pairs"]


def _switches(range_settled, early, kept_rows):
    """Set the three switches; returns a function that restores them."""
    old = (
        acc.bspline_range_settled(range_settled),
        acc.bspline_dense_beats_aca_early(early),
        _bspline_close_pairs.KEPT_ROWS,
    )
    _bspline_close_pairs.KEPT_ROWS = kept_rows

    def restore():
        acc.bspline_range_settled(old[0])
        acc.bspline_dense_beats_aca_early(old[1])
        _bspline_close_pairs.KEPT_ROWS = old[2]

    return restore


def test_every_piece_runs(no_features):
    _z, book, cp = _route(no_features)
    _assert_planned(book, cp)
    # the tree answers what `block_settled` would: no unread block was left
    # to ACA here, and every direct spec it skipped was an unread one
    assert book["far_skipped"] == book["far_range_skipped"]
    assert book["direct_range_skipped"] <= book["direct_unread"]


@pytest.mark.parametrize(
    "off",
    [
        pytest.param((False, True, True), id="extent-tree"),
        pytest.param((True, False, True), id="early-exit"),
        pytest.param((True, True, False), id="close-pairs"),
    ],
)
def test_the_check_fails_with_a_piece_off(no_features, off):
    """The red control: with any one piece switched off, `_assert_planned`
    fails on the same deck."""
    restore = _switches(*off)
    try:
        _z, book, cp = _route(no_features)
    finally:
        restore()
    with pytest.raises(AssertionError):
        _assert_planned(book, cp)


@_linux
def test_the_rows_do_not_move(no_features):
    """The route's compact Z is the same bytes with every piece off (the
    whole-deck fill as it was) and on, and the far blocks skipped are the
    same count."""
    restore = _switches(False, False, False)
    try:
        z_off, book_off, cp_off = _route(no_features)
    finally:
        restore()
    z_on, book_on, cp_on = _route(no_features)
    assert book_off["range_hits"] == 0 and book_off["aca_early"] == 0
    assert cp_off["calls"] == 0
    _assert_planned(book_on, cp_on)
    assert book_on["far_skipped"] == book_off["far_skipped"]
    assert z_on == z_off, "the kept rows moved"


@_linux
def test_the_rows_are_the_square_serves(no_features):
    """With every piece on, the restricted table serve's rows are the square
    serve's, bit for bit (tests/test_sector_rows_cheb_2320.py's check at the
    production seam)."""
    orig = bspline.BSplineSolver._crossing_cheb_serve
    seen = []

    def checked(self, ctx, a_idx, b_idx, Z, z_rows=None):
        if z_rows is None:
            return orig(self, ctx, a_idx, b_idx, Z)
        kept = np.flatnonzero(z_rows >= 0)
        sq = np.zeros((z_rows.size, z_rows.size), dtype=complex)
        sq[kept] = Z[z_rows[kept]]
        acc.bspline_serve_bookkeeping(True)
        served = orig(self, ctx, a_idx, b_idx, Z, z_rows=z_rows)
        book = acc.bspline_serve_bookkeeping(True)
        square = orig(self, ctx._replace(cross_keyed=False), a_idx, b_idx, sq)
        if served and square:
            seen.append(
                {
                    "same": bool(np.array_equal(Z[z_rows[kept]], sq[kept])),
                    "hits": book["range_hits"],
                }
            )
        return served

    no_features.setattr(bspline.BSplineSolver, "_crossing_cheb_serve", checked)
    text = (DATA / "symmetry_rows_2320" / "r16.nec").read_text()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build_solver(parse(text), basis="bs2").solver.compute_port_solution()
    assert len(seen) == 1 and seen[0]["hits"] > 0
    assert seen[0]["same"], "the restricted table's rows moved off the square serve's"
