"""momwire#2237: the opt-in `snap_congruent` makes wires that are rotated
copies of one another, to within the deck's print precision, exact copies
before anything reads the geometry (`_snap_congruent`).

A radial field printed as EZNEC prints it (7 significant figures, %G) is
congruent only to that rounding, so the bs2 buried fill's keyed cross
triples (`cross_triple_reuse`, 2^-40) merge nothing and decline. Snapped,
the same deck keys as one written to full precision. Pinned here, on
invented decks:

* the switch binds from its keyword and its variable; its registry row;
* on a 7-figure field every radial wire moves, by less than the bar, onto an
  exact rotation of one profile at exactly 2*pi*s/N, and the wire ends the
  junction rule joins are joined the same way (the crossing points stay
  shared to the bit); turned so that no radial prints exactly, each radial
  is also put back in its own vertical plane (the mirror step);
* left as written, byte for byte: the asymmetric control, one radial 10x
  the bar out of place, a full-precision deck, a C2 head already exact, and
  a snap that would part a junction (refused, and counted);
* through the drop-in: off runs nothing; on, the snap's counters say it ran
  and the keyed fill makes about half the classes it made unsnapped, Zin
  within the declared drift of the unsnapped deck's; turned, it makes the
  full-precision deck's class count.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _below_interface as bi
from momwire import _crossing_fill as cf
from momwire import _features as F
from momwire import _snap_congruent as sc
from momwire.bspline import BSplineSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve

ENV = "MOMWIRE_X_SNAP_CONGRUENT"
ENV_REUSE = "MOMWIRE_X_CROSS_TRIPLE_REUSE"


def _g7(v):
    """A coordinate as EZNEC prints it: 7 significant figures, %G style,
    trailing zeros and a leading zero dropped."""
    s = f"{float(v):.7G}"
    if "E" not in s:
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
    return s


def _field(n=8, print_=_g7, scale=lambda i: 1.0, phase=0.0):
    """An invented vertical over `n` radials sloping from 0.25 m into the soil
    at 6 m and on to 0.2 m deep at 12 m, as polylines whose radial
    coordinates went through `print_`; radial i is scaled by `scale(i)`, and
    the field turned by `phase` (rad)."""
    wires = [np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 10.0]])]
    for i in range(n):
        f = scale(i)
        a = 2 * math.pi * i / n + phase
        c, s = math.cos(a), math.sin(a)
        x6, y6, x12, y12 = (
            float(print_(v)) for v in (6 * f * c, 6 * f * s, 12 * f * c, 12 * f * s)
        )
        wires.append(np.array([[0.0, 0.0, 0.25], [x6, y6, 0.0]]))
        wires.append(np.array([[x6, y6, 0.0], [x12, y12, -0.2]]))
    return wires


def _deck(n=8, stretch=0.0, phase=0.0, print_=_g7):
    """`_field` as a NEC-5 deck through the bs2 drop-in."""
    lines = ["CM invented: vertical over sloped radials, 7-figure print", "CE"]
    lines.append("GW 1 10 0 0 .25 0 0 10 .02")
    tag = 2
    for i in range(n):
        f = 1.0 + stretch * i
        a = 2 * math.pi * i / n + phase
        c, s = math.cos(a), math.sin(a)
        x6, y6, x12, y12 = (
            print_(v) for v in (6 * f * c, 6 * f * s, 12 * f * c, 12 * f * s)
        )
        lines.append(f"GW {tag} 6 0 0 .25 {x6} {y6} 0 .001")
        lines.append(f"GW {tag + 1} 10 {x6} {y6} 0 {x12} {y12} -.2 .001")
        tag += 2
    lines += ["GE -1", "GN 2 0 0 0 13 .005", "FR 0 1 0 0 7.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


@pytest.fixture
def stats(monkeypatch):
    fresh = dict.fromkeys(sc.SNAP_STATS, 0)
    monkeypatch.setattr(sc, "SNAP_STATS", fresh)
    return fresh


def _same_bytes(a, b):
    return len(a) == len(b) and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b)
    )


def test_the_solver_binds_the_switch(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)

    def make(**kw):
        wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
        return BSplineSolver(
            wires=wire, n_per_edge_per_wire=[[21]], wire_radius=1e-3, **kw
        )

    off = make()
    assert not off._snap_congruent and off.snapped_congruent is None
    assert make(snap_congruent=True)._snap_congruent
    monkeypatch.setenv(ENV, "1")
    assert make()._snap_congruent
    assert not make(snap_congruent=False)._snap_congruent
    f = F.FEATURES["snap_congruent"]
    assert f.reach == 1 and f.kind == "python" and f.solvers == ("bspline",)
    assert not f.default and not f.offer
    # inside the last-digits line (AK's LAST_DIGITS_DRIFT, 1e-6)
    assert f.drift < 1e-6


def test_a_7_figure_field_becomes_exact_copies(stats):
    deck = _field(8)
    got = sc.snap(deck, ground_z=0.0)
    extent = max(float(np.max(np.abs(p))) for p in deck)
    assert got.wires == 16 and got.refused is None
    assert 0.0 < got.max_move <= sc.TOL_REL * extent
    assert stats["snapped_decks"] == 1 and stats["wires"] == 16
    assert stats["orbits"] == 2
    out = [np.asarray(p) for p in got.polylines]
    # the vertical is the axis and stays as written
    assert out[0].tobytes() == deck[0].tobytes()
    for leg in (1, 2):  # air legs, buried legs
        ref = out[leg]
        for i in range(1, 8):
            back = sc._turn(out[leg + 2 * i], sc._cs((8 - i) % 8, 8))
            assert float(np.max(np.abs(back - ref))) <= 4 * np.spacing(12.0)
    # the radials' crossing points are still one point each, to the bit
    for i in range(8):
        assert out[1 + 2 * i][-1].tobytes() == out[2 + 2 * i][0].tobytes()
    assert sc._partition(out) == sc._partition(deck)


def test_a_turned_field_is_made_mirror_symmetric_too(stats):
    """Turned 7 deg, no radial prints exactly, and the rotation mean leans
    off each radial's plane by its print rounding; the snap makes every
    snapped radial lie in one vertical plane through the axis again, to
    roundoff, so its mirror-image pairs are the same triples. With the
    mirror step off (`_SNAP_MIRROR`) they lean by ~1e-7 rad."""

    def lean(polys):
        worst = 0.0
        for leg in polys[1:]:
            az = np.arctan2(leg[:, 1], leg[:, 0])
            far = np.hypot(leg[:, 0], leg[:, 1]) > 1.0
            worst = max(worst, float(np.ptp(np.unwrap(az[far | (leg[:, 2] < 0)]))))
        return worst

    deck = _field(8, phase=math.radians(7.0))
    got = sc.snap(deck, ground_z=0.0)
    assert got.wires == 16
    assert lean([np.asarray(p) for p in got.polylines]) <= 1e-14
    sc._SNAP_MIRROR = False
    try:
        rot_only = sc.snap(deck, ground_z=0.0)
    finally:
        sc._SNAP_MIRROR = True
    assert lean([np.asarray(p) for p in rot_only.polylines]) > 1e-9


@pytest.mark.parametrize(
    "deck",
    [
        _field(8, scale=lambda i: 1.0 + 0.01 * i),
        # one radial 10x the bar out of place at its outer end
        _field(8, scale=lambda i: 1.0 + 10 * sc.TOL_REL * (i == 3)),
        _field(8, print_=repr),
    ],
    ids=["asymmetric", "one_radial_10x_off", "full_precision"],
)
def test_what_is_not_a_print_rounded_set_stays_as_written(stats, deck):
    got = sc.snap(deck, ground_z=0.0)
    assert got.wires == 0 and got.orbits == ()
    assert _same_bytes(got.polylines, deck)
    assert stats["wires"] == 0 and stats["snapped_decks"] == 0


def test_a_c2_head_already_exact_is_not_moved(stats):
    """A zig-zag head mirrored through the axis (a rotation by pi), printed to
    six decimals of exact values: the snap's pi rotation is exact, so its
    copies are the deck's to the bit, and only the radials move."""
    deck = _field(8)
    for sgn in (1.0, -1.0):
        x0, z0 = 0.0, 10.0
        for k in range(4):
            x1, z1 = sgn * 0.8 * (k + 1), (10.6 if k % 2 == 0 else 10.0)
            deck.append(np.array([[x0, 0.0, z0], [x1, 0.0, z1]]))
            x0, z0 = x1, z1
    got = sc.snap(deck, ground_z=0.0)
    assert got.wires == 16
    assert _same_bytes(got.polylines[17:], deck[17:])


def test_a_snap_that_would_part_a_junction_is_refused(stats):
    """A wire hangs off radial 3's outer end, which the snap would move by
    ~1e-6 m and the hanging wire would not follow: the junction rule (1e-9 m)
    would part them, so the axis is left as written, and counted."""
    deck = _field(8)
    end = deck[2 + 2 * 3][-1]
    deck.append(np.array([end, end + np.array([0.3, 0.0, -0.5])]))
    got = sc.snap(deck, ground_z=0.0)
    assert got.wires == 0 and "join" in got.refused
    assert _same_bytes(got.polylines, deck)
    assert stats["refused"] == 1 and stats["wires"] == 0


def _serve(deck, monkeypatch, *, snap=False, reuse=False):
    for env, on in ((ENV, snap), (ENV_REUSE, reuse)):
        if on:
            monkeypatch.setenv(env, "1")
        else:
            monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    monkeypatch.setattr(sc, "SNAP_STATS", dict.fromkeys(sc.SNAP_STATS, 0))
    got = []
    fill = bi.compute_Z_operator_buried

    def spy(*a, **k):
        out = fill(*a, **k)
        got.append(out)
        return out

    monkeypatch.setattr(bi, "compute_Z_operator_buried", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rd = serve(parse_nec5(deck), basis="bspline")
    monkeypatch.setattr(bi, "compute_Z_operator_buried", fill)
    (Z,) = got
    Z = Z[0] if isinstance(Z, tuple) else Z
    return (
        np.array(Z),
        complex(rd.sources[0].impedance),
        dict(cf._ROUTES),
        dict(cf._TRIPLE_KEY_STATS),
        dict(sc.SNAP_STATS),
    )


def test_off_runs_no_snap(monkeypatch):
    _Z, _zin, _routes, _st, snap = _serve(_deck(4), monkeypatch)
    assert not any(snap.values())


def test_the_snapped_deck_keys_as_a_full_precision_one(monkeypatch):
    """Unsnapped, the 7-figure deck's key merges only the radials its print
    left exact (on the axes); snapped, the snap's counters say it ran and the
    keyed fill makes about half the classes, every radial a copy, with Zin
    within the declared drift of the unsnapped deck's."""
    deck = _deck(8)
    _Z0, zin0, _r0, st0, snap0 = _serve(deck, monkeypatch, reuse=True)
    assert snap0["decks"] == 0
    _Z1, zin1, r1, st, snap = _serve(deck, monkeypatch, snap=True, reuse=True)
    assert snap["snapped_decks"] >= 1 and snap["wires"] == 16
    assert r1["keyed_main_splits"] >= 1 and r1["keyed_declined"] == 0
    assert st["merged"] > 0 and st["classes"] < 0.6 * st0["classes"]
    assert abs(zin1 - zin0) / abs(zin0) <= F.FEATURES["snap_congruent"].drift


def test_a_turned_snapped_deck_has_the_full_precision_class_count(monkeypatch):
    """Turned 7 deg: snapped, the 7-figure deck keys to the classes of the
    same field written at full precision (within 1 %), mirror pairs
    included."""
    turn = math.radians(7.0)
    _Z, _zin, _r, st17, _n = _serve(
        _deck(8, phase=turn, print_=repr), monkeypatch, reuse=True
    )
    _Z, _zin, _r, st, snap = _serve(
        _deck(8, phase=turn), monkeypatch, snap=True, reuse=True
    )
    assert snap["wires"] == 16
    assert abs(st["classes"] - st17["classes"]) <= 0.01 * st17["classes"]


def test_the_asymmetric_deck_snapped_is_the_deck_to_the_bit(monkeypatch):
    deck = _deck(4, stretch=0.01)
    Z0, zin0, _r0, _s0, _n0 = _serve(deck, monkeypatch)
    Z1, zin1, _r1, _s1, snap = _serve(deck, monkeypatch, snap=True)
    assert snap["decks"] >= 1 and snap["wires"] == 0
    assert Z1.tobytes() == Z0.tobytes() and zin1 == zin0
