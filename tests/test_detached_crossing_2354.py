"""momwire#2354: bs2's DETACHED buried decks take the crossing serve.

A detached deck has wires above and below the interface and no crossing
junction. Until momwire#2354 bs2 filled its two cross-medium blocks in the
field form, over the below->above transmitted grid; razor2p already took its
crossing assembly with no tent (momwire#1149 U1). bs2 now takes the crossing
serve with no crossing node -- `_crossing_fill`'s mixed-potential cross
blocks and self completions, and the `crossing_cheb` table above its size
scope -- in Python (`_below_interface.compute_Z_operator_buried`) and in the
executables' C++ fill (`fill_buried`) alike.

The radius rule is bs2's own, the one every bs2 pair takes
(`_bspline_kernels`): every evaluation at the radius of its observation
point. A multi-radius detached deck therefore fills each side's line tests
one radius group at a time (`_crossing_fill.above_line_groups` /
`below_line_groups`), with the wire-end point tests at one radius
(`BSplineSolver._detached_radii`).

Measured 2026-12-13 on Rocketlake (`scratch/2354/` in the momwire tree):

* the crossing form against the field form, whole Z: 3.7e-9 (the graded
  `test_razor_detached_1149.detached` deck and its two-radius twin),
  3.0e-8 / 3.2e-8 (`detached_hub`, three buried radii; with a second above
  radius), 1.35e-6 on the invented 32-radial deck (the field form takes no
  wire radius at all, and that deck's mast stands 0.3 m over a coaxial
  buried stub at 0.02 m radius);
* eps~ = 1 against bs2's own free-space fill: 1.1e-12 / 1.3e-12 on the
  two-radius deck either way round with the per-wire rule, 1.3e-9 / 1.6e-9
  with every cross block at wire 0's radius (the rule this replaced), so
  the collapse discriminates the rule.

Since the follow-up, a segment nearer the other medium than its own length
takes the field form's raised Gauss order on the crossing axes, per segment
(`_crossing_fill.near_plane_factor`, shared with razor2p): on
test_near_plane_collapse_1004's 2 mm pair bs2's eps~ = 1 cross quadrants
went 1.0e-1 -> 3.7e-9 against a converged free fill, razor2p's Z collapse
3.8e-3 -> 1.5e-10.

Every deck here is invented.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _aca, _below_interface, _crossing_fill, _sommerfeld_transmitted
from momwire import bspline
from momwire._accel import acc
from momwire.bspline import DEFAULT_N_QP_PAIR, BSplineSolver

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from test_razor_detached_1149 import _mixed, detached, detached_hub  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")

# An invented deck with two radii above (a vertical and a parasitic wire)
# and three below (a buried hub's stub and two radials), so both sides'
# line tests are grouped; no wire touches the plane and none crosses it.
THREE_RADII = (
    "CM invented: vertical and a parasitic wire at two radii over a buried hub at three\n"
    "CE\n"
    "GW 1,12,0.,0.,.2,0.,0.,8.,.004\n"
    "GW 2,9,1.,0.,.5,1.,0.,5.,.0015\n"
    "GW 3,3,0.,0.,-.2,0.,0.,-.05,.00025\n"
    "GW 4,8,0.,0.,-.2,4.,0.,-.2,.0005\n"
    "GW 5,8,0.,0.,-.2,0.,4.,-.2,.001\n"
    "GE -1,-1\nFR 0,1,0,0,7.1\nGN 2,0,0,0,13.,.005\nEX 0,1,2,0,1.,0.\nXQ 0\nEN\n"
)


def _hub3(m=1, **kw):
    """`detached_hub` plus a parasitic above wire at a second radius."""
    d = detached_hub(m, **kw)
    d["wires"] = list(d["wires"]) + [np.array([(1.0, 0.0, 0.5), (1.0, 0.0, 5.0)])]
    d["n_per_edge_per_wire"] = list(d["n_per_edge_per_wire"]) + [[9 * m]]
    d["wire_radius"] = list(d["wire_radius"]) + [0.0015]
    return d


def _z(deck, monkeypatch=None, field=False, **kw):
    """The 2-port Z (the inverse of `compute_y_matrix`), on the crossing serve
    or, with `field`, on the field form the test-only switch keeps."""
    if field:
        monkeypatch.setattr(_below_interface, "DETACHED_CROSSING", False)
    try:
        return np.linalg.inv(np.asarray(BSplineSolver(**deck, **kw).compute_y_matrix()))
    finally:
        if field:
            monkeypatch.setattr(_below_interface, "DETACHED_CROSSING", True)


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ----------------------------------------------------------------------
# the route
# ----------------------------------------------------------------------


def test_a_detached_deck_takes_the_crossing_serve(monkeypatch):
    """Through the real constructor: the cross blocks and the self completions
    are filled once each, and the transmitted grid is never asked for -- so
    this cannot pass on the field form."""
    calls = {"split": 0, "completions": 0}
    split, comp = (
        _crossing_fill.cross_complete_block_split,
        _crossing_fill.self_completions,
    )

    def s(*a, **k):
        calls["split"] += 1
        return split(*a, **k)

    def c(*a, **k):
        calls["completions"] += 1
        return comp(*a, **k)

    def no_grid(*a, **k):
        raise AssertionError("a detached deck asked for the transmitted grid")

    monkeypatch.setattr(_crossing_fill, "cross_complete_block_split", s)
    monkeypatch.setattr(_crossing_fill, "self_completions", c)
    monkeypatch.setattr(_sommerfeld_transmitted, "get_grid_below_above", no_grid)
    monkeypatch.setattr(bspline, "_CROSSING_CHEB_ROUTE", {})
    solver = BSplineSolver(**detached())
    assert solver._crossing_junctions() == ()
    assert solver._detached_radii() is None  # one radius: the shipped serve
    Z = _z(detached())
    assert np.all(np.isfinite(Z))
    # under the table's size scope, so the Python serve filled it; a numpy
    # with no bundled OpenBLAS (macOS) declines the table before sizing
    has_blas = _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is not None
    want = {"small": 1} if has_blas else {"no-blas": 1}
    assert bspline._CROSSING_CHEB_ROUTE == want
    assert calls == {"split": 1, "completions": 1}


@pytest.mark.skipif(
    acc is None
    or not getattr(acc, "crossing_cheb_bs2", False)
    or _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
    reason="needs the bs2 crossing_cheb core and numpy's bundled OpenBLAS",
)
def test_the_table_serves_a_detached_deck(monkeypatch):
    """A detached deck reaches the `crossing_cheb` table, by the rows it
    served: the deck is under the size scope, so the scope's test hook lowers
    the bound to reach it, as `test_crossing_cheb_bs2_1173` does."""
    monkeypatch.setattr(bspline, "_CROSSING_CHEB_ROUTE", {})
    prev = acc.crossing_cheb_set_min_node_pairs(1)
    try:
        acc.crossing_cheb_counts(True)
        Z_table = _z(_hub3())
        counts = acc.crossing_cheb_counts(True)
    finally:
        acc.crossing_cheb_set_min_node_pairs(prev)
    assert bspline._CROSSING_CHEB_ROUTE == {"table": 1}
    assert counts["fills"] == 1 and counts["table_rows"] > 0, counts
    # the table is not the exact fill, and sits well inside its drift of it
    Z_exact = _z(_hub3())
    assert not np.array_equal(Z_table, Z_exact)
    assert _rel(Z_table, Z_exact) < 1e-8


def test_the_detached_radii_name_each_sides_smallest():
    """Each side's smallest radius, on a deck whose radii differ; None on a
    one-radius deck and on a crossing deck (`_two_radius_crossing` owns it)."""
    from test_crossing_serve_524 import crossing_deck

    raw = THREE_RADII.encode("latin-1")
    kw = acc.bspline_front_geometry(raw)[0]["kwargs"] if acc is not None else None
    if kw is None:
        pytest.skip("needs the extension's deck front")
    s = BSplineSolver(**kw)
    assert s._detached_radii() == (0.0015, 0.00025)
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    ctx = s._crossing_context(g, supp, polys)
    assert ctx.detached and ctx.a_wire == 0.00025
    a_idx = np.flatnonzero(~s._below_segments(g))
    b_idx = np.flatnonzero(s._below_segments(g))
    assert [r for r, _ in _crossing_fill.above_line_groups(ctx, a_idx)] == [
        0.0015,
        0.004,
    ]
    assert [r for r, _ in _crossing_fill.below_line_groups(ctx, b_idx)] == [
        0.00025,
        0.0005,
        0.001,
    ]
    assert BSplineSolver(**detached())._detached_radii() is None
    assert (
        BSplineSolver(**crossing_deck(wire_radius=[0.001, 0.002]))._detached_radii()
        is None
    )


# ----------------------------------------------------------------------
# accuracy
# ----------------------------------------------------------------------


# Push lane: the field form builds its transmitted grid cold (~16 s a deck).
@pytest.mark.slow
@pytest.mark.parametrize(
    "mk, bar",
    [(detached, 1e-7), (_mixed, 1e-7), (_hub3, 2e-7)],
    ids=["graded", "two-radius", "five-radius"],
)
def test_the_crossing_form_converges_onto_the_field_form(monkeypatch, mk, bar):
    """The whole 2-port Z against the field form, an independent spelling
    that shares no cross-block code: measured 3.7e-9, 3.7e-9 and 3.2e-8."""
    Zc = _z(mk())
    Zf = _z(mk(), monkeypatch, field=True)
    assert _rel(Zc, Zf) < bar, _rel(Zc, Zf)


@pytest.mark.parametrize(
    "mk",
    [_mixed, lambda m=1, **kw: detached(m, wire_radius=[0.001, 0.00025], **kw)],
    ids=["mixed", "mixed_inv"],
)
def test_eps_one_collapses_onto_bs2s_free_space_fill(monkeypatch, mk):
    """At eps~ = 1 the interface vanishes: the detached deck is bs2's own
    free-space fill of the same wires at the same quadrature. The per-wire
    rule collapses to 1e-12; every cross block at wire 0's radius (the rule
    momwire#2354 replaced, `_detached_radii` off) misses by 1e-9, so this
    discriminates the radius rule."""
    common = dict(
        n_qp_pair=DEFAULT_N_QP_PAIR, pair_order_ladder=bspline.BURIED_PAIR_ORDER_LADDER
    )
    Z_free = _z(mk(ground=False), **common)
    assert _rel(_z(mk(eps=(1.0, 0.0))), Z_free) < 1e-10
    monkeypatch.setattr(BSplineSolver, "_detached_radii", lambda self: None)
    assert _rel(_z(mk(eps=(1.0, 0.0))), Z_free) > 1e-10


# ----------------------------------------------------------------------
# the near-plane raise (momwire#2354 follow-up)
# ----------------------------------------------------------------------


def _segments(gap, n=15, length=0.6):
    """test_near_plane_collapse_1004's pair as segment arrays: one wire at
    +gap, one at -gap, `n` segments each."""
    x = np.linspace(0.0, length, n + 1)
    out = []
    for z in (gap, -gap):
        p = np.stack([x, np.zeros_like(x), np.full_like(x, z)], axis=1)
        out.append((p[:-1], p[1:]))
    seg_l = np.concatenate([o[0] for o in out])
    seg_r = np.concatenate([o[1] for o in out])
    h = np.linalg.norm(seg_r - seg_l, axis=1)
    below = np.repeat([False, True], n)
    return seg_l, seg_r, h, below


def test_the_near_plane_factor_is_the_field_forms_rule_per_segment():
    """`near_plane_factor`: None with one medium or with the media a segment
    or more apart; past that `near_q_factor(d, h)` per segment of the
    distance d to the nearest centre across the plane, capped at 16, and 1
    on a segment touching the plane (its panels are graded already)."""
    seg_l, seg_r, h, below = _segments(0.5)
    assert _crossing_fill.near_plane_factor(seg_l, seg_r, h, below, 0.0) is None
    seg_l, seg_r, h, below = _segments(0.02)  # h / d = 0.04 / 0.04: one segment
    assert _crossing_fill.near_plane_factor(seg_l, seg_r, h, below, 0.0) is None
    seg_l, seg_r, h, _ = _segments(0.002)
    none_below = np.zeros(len(h), dtype=bool)
    assert _crossing_fill.near_plane_factor(seg_l, seg_r, h, none_below, 0.0) is None
    seg_l, seg_r, h, below = _segments(0.002)  # h / d = 0.04 / 0.004
    f = _crossing_fill.near_plane_factor(seg_l, seg_r, h, below, 0.0)
    assert f.dtype == np.int64 and set(f.tolist()) == {10}
    seg_l, seg_r, h, below = _segments(0.0005)  # h / d = 40, capped
    f = _crossing_fill.near_plane_factor(seg_l, seg_r, h, below, 0.0)
    assert set(f.tolist()) == {16}
    # a segment with an end on the plane keeps its graded panels
    seg_l, seg_r, h, below = _segments(0.002)
    seg_l[0, 2] = 0.0
    f = _crossing_fill.near_plane_factor(seg_l, seg_r, h, below, 0.0)
    # (the other above segments read the below wire's centres as before)
    assert f[0] == 1 and set(f[1:15].tolist()) == {10}


def test_a_crossing_deck_takes_no_raise():
    """A deck with a crossing node keeps the shipped axes, bit for bit: the
    raise is the detached decks' alone (`_near_plane_factor` None)."""
    from momwire.deck import build_solver, parse_nec2

    text = (
        ROOT / "fixtures" / "crossing_below_member_2192" / "stub_radials_ctrl.nec"
    ).read_text(encoding="latin-1")
    s = build_solver(parse_nec2(text), basis="bs2").solver
    assert s._crossing_junctions()
    assert s._near_plane_factor(s._build_geometry()) is None


_EPS1 = dict(ground_z=0.0, ground_eps=(1.0, 0.0), ground_model="sommerfeld")
# Invented decks whose media come nearer than a segment, and no node:
# test_near_plane_collapse_1004's pair at 2 mm, and a vertical 20 mm over a
# collinear buried stub (the 32-radial deck's feed region).
_NEAR = {
    "pair_2mm": (
        [
            np.array([(0.0, 0.0, 0.002), (0.6, 0.0, 0.002)]),
            np.array([(0.0, 0.0, -0.002), (0.6, 0.0, -0.002)]),
        ],
        [[15], [15]],
        1e-6,
        1e-2,
    ),
    "collinear_20mm": (
        [
            np.array([(0.0, 0.0, 0.02), (0.0, 0.0, 2.0)]),
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, -0.15)]),
        ],
        [[15], [3]],
        5e-4,
        5e-3,
    ),
}


def _near_G(wires, nper, ground, **kw):
    s = BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=nper,
        feeds=[(0, 0.3, 1 + 0j)],
        wavelength=299792458.0 / 7e6,
        wire_radius=0.001,
        **ground,
        **kw,
    )
    geom = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(geom)
    return s, s._compute_Z_operator(geom, supp, polys)


# Push lane: four buried and two free fills a deck, ~6 s.
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(_NEAR))
def test_the_raise_collapses_a_near_plane_deck_onto_the_converged_free_fill(
    monkeypatch, name
):
    """At eps~ = 1 the cross quadrants must be bs2's free-space blocks over
    the same pairs; graded against a CONVERGED free fill (n_qp_pair = 64),
    since at 2 mm the default one is itself 1.0e-2 off. Measured 2026-12-13:
    the pair 1.0e-1 -> 3.7e-9 with the raise, the collinear gap
    7.1e-3 -> 2.3e-4 (its factor is 2: h / d = 1.2). Pinning the factor
    away is the before, so the gate discriminates the raise."""
    import test_near_plane_collapse_1004 as NP

    wires, nper, bar_on, bar_off = _NEAR[name]
    s, G_on = _near_G(wires, nper, _EPS1)
    assert s._near_plane_factor(s._build_geometry()) is not None
    is_a = NP.above_mask_bs(s)
    _, G64 = _near_G(wires, nper, {}, n_qp_pair=64)
    on = NP.cross_residuals(G_on, G64, is_a)[0]
    monkeypatch.setattr(BSplineSolver, "_near_plane_factor", lambda self, geom: None)
    off = NP.cross_residuals(_near_G(wires, nper, _EPS1)[1], G64, is_a)[0]
    assert on < bar_on, (on, off)
    assert off > bar_off, (on, off)


# ----------------------------------------------------------------------
# the executables' fill
# ----------------------------------------------------------------------


@pytest.mark.skipif(
    acc is None or not hasattr(acc, "bspline_buried_stages"),
    reason="needs the extension's buried stages hook",
)
@pytest.mark.parametrize(
    "deck",
    [
        ROOT / "fixtures" / "transmitted_mixed" / "m1_vertical_screen.nec",
        ROOT / "fixtures" / "transmitted_mixed" / "m3_two_radii.nec",
        THREE_RADII,
    ],
    ids=["one-radius", "two-radius", "five-radius"],
)
def test_the_executables_fill_is_pythons(deck):
    """`fill_buried` (the bs2 executables' C++ fill, the crossing serve
    included, loading off) against `compute_Z_operator_buried`, bit for
    bit: one radius, two (each side one), and five (both sides grouped)."""
    from test_bspline_buried_stages_1517 import _blas_complex

    raw = deck.read_bytes() if isinstance(deck, Path) else deck.encode("latin-1")
    entry = acc.bspline_front_geometry(raw)[0]
    st = acc.bspline_buried_stages(raw, _blas_complex(), True)[0]
    assert "stopped" not in st, st.get("stopped")
    s = BSplineSolver(**entry["kwargs"])
    s._apply_loading = lambda Z, **_k: Z
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Zp = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    Zc = np.asarray(st["Z"], dtype=np.complex128).reshape(Zp.shape)
    assert np.array_equal(Zp.view(np.uint64), Zc.view(np.uint64))


# ----------------------------------------------------------------------
# sinusoidal-Galerkin keeps its route
# ----------------------------------------------------------------------


# Push lane: SG builds the transmitted grid cold (~16 s).
@pytest.mark.slow
def test_sg_keeps_the_field_form(monkeypatch):
    """SG fills its detached decks through its own mixed route
    (`SinusoidalSolver._assemble_Z_mixed`), which momwire#2354 did not move:
    it still reads the transmitted grid."""
    from momwire import SinusoidalGalerkinSolver

    asked = []
    grid = _sommerfeld_transmitted.get_grid_below_above

    def counted(*a, **k):
        asked.append(1)
        return grid(*a, **k)

    monkeypatch.setattr(_sommerfeld_transmitted, "get_grid_below_above", counted)
    d = detached()
    d["feeds"] = d["feeds"][:1]
    z = SinusoidalGalerkinSolver(**d).compute_impedance()
    assert np.all(np.isfinite(np.asarray(z[0] if isinstance(z, tuple) else z)))
    assert asked
