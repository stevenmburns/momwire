"""momwire#2238 step 2: the sub-structure split.

`_substructure` splits a deck into R, its cheapest C_N-invariant
sub-structure about a vertical axis, and T, the rest, and solves R by
harmonic block factorisation and T through a Schur complement. Free space,
bs2 (over a ground and buried since step 3: `test_symmetry_ground_2238.py`).

The decks are invented (`scratch/2238-substructure/decks.py` holds the same
families at measuring size): a mast over N radials under (a) a flat zig-zag
head in one vertical plane, (b) one off-axis counterpoise, (c) a top hat
(C_4, so T is itself invariant; the rotation reading serves that deck
whole, so it reaches the split only under "prefer").

Every agreement gate is the split against the dense solve of the SAME deck,
the dense side built with rotational_symmetry=False and the split's run
counter read across it. The split is off by default (`SUBSTRUCTURE =
"off"`); every test here runs under "fallback" unless it says otherwise.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, SinusoidalSolver
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs
from momwire import _substructure as ss
from momwire._rotational_symmetry import RotationalSymmetryRefused

pytestmark = pytest.mark.reach(4)

WL = 4.0
# The split's own bar against dense: momwire#2238 step 2 asks for 1e-10.
TOL = 1e-10


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def field(n, *, arm=1.0, mast=1.0, n_arm=8, n_mast=6, slope=0.0):
    wires = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, mast)])]
    npe = [[n_mast]]
    for i in range(n):
        th = 2 * math.pi * i / n
        wires.append(
            np.array(
                [
                    (0.0, 0.0, 0.0),
                    (_c(arm * math.cos(th)), _c(arm * math.sin(th)), -slope),
                ]
            )
        )
        npe.append([n_arm])
    return wires, npe, [(0, 0.05, 1 + 0j)]


def headed(n, *, a=0.25, b=0.1, **kw):
    wires, npe, feeds = field(n, **kw)
    z = float(wires[0][-1][2])
    right = np.array(
        [(0, 0, z), (a, 0, z + b), (a / 3, 0, z + 2 * b), (a, 0, z + 3 * b)]
    )
    right = right.astype(float)
    left = right.copy()
    left[:, 0] = -left[:, 0]
    wires += [right, left, np.array([left[-1], right[-1]])]
    npe += [[3, 3, 3], [3, 3, 3], [5]]
    return wires, npe, feeds


def counterpoise(n, *, length=1.4, **kw):
    wires, npe, feeds = field(n, **kw)
    th = math.pi / n
    wires.append(
        np.array(
            [(0.0, 0.0, 0.0), (length * math.cos(th), length * math.sin(th), -0.1)]
        )
    )
    npe.append([11])
    return wires, npe, feeds


def hatted(n, *, n_hat=4, hat=0.3, **kw):
    wires, npe, feeds = field(n, **kw)
    z = float(wires[0][-1][2])
    for i in range(n_hat):
        th = math.pi / n_hat + 2 * math.pi * i / n_hat
        wires.append(
            np.array(
                [(0.0, 0.0, z), (_c(hat * math.cos(th)), _c(hat * math.sin(th)), z)]
            )
        )
        npe.append([3])
    return wires, npe, feeds


def build(deck, *, rot=True, cls=BSplineSolver, **extra):
    wires, npe, feeds = deck
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=WL,
        wire_radius=0.002,
        rotational_symmetry=rot,
    )
    if cls is BSplineSolver:
        kw["degree"] = 2
    kw.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**kw)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(autouse=True)
def fallback(monkeypatch):
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "fallback")
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


def dense(deck):
    """The dense solve, proven not to have gone through the split."""
    d = build(deck, rot=False)
    assert d._rotational_map is None
    before = ss.RUNS["bs2"]
    z, c = d.compute_impedance()
    p = d.compute_port_solution()
    assert ss.RUNS["bs2"] == before, "the dense solve went through the split"
    return z, c, p


def split(deck):
    s = build(deck)
    assert s._rotational_map is not None and s._rotational_map.split is not None
    before = ss.RUNS["bs2"]
    z, c = s.compute_impedance()
    assert ss.RUNS["bs2"] == before + 1, "the split did not run"
    return s, z, c


# ----------------------------------------------------------------------
# Reading R and T
# ----------------------------------------------------------------------


def test_the_headed_deck_splits_into_the_radial_field_and_the_rest():
    s = build(headed(8))
    smap = s._rotational_map
    assert smap.n_sectors == 8
    assert {w for sec in smap.sectors for w in sec} == set(range(1, 9))
    # T: the mast, both arms and the bar
    assert smap.axial == (0, 9, 10, 11)
    assert smap.split.r_segs == 64 and smap.split.t_segs == 6 + 9 + 9 + 5


def test_the_reading_takes_the_cheapest_fill_not_the_coarsest_rotation():
    """The planar head is C2-invariant apart from its bar, so C2 takes the
    arms into R as well; the fill that costs is R/N + T, and the radials'
    own N is cheaper."""
    deck = headed(16)
    s = build(deck)
    assert s._rotational_map.n_sectors == 16
    assert s._rotational_map.split.fill_segs == 8 + 6 + 9 + 9 + 5


def test_off_by_default_the_headed_deck_is_refused_as_today(monkeypatch):
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "off")
    rs._SECTOR_MAP_CACHE.clear()
    with pytest.raises(RotationalSymmetryRefused) as exc:
        build(headed(8))
    assert "sub-structure" not in str(exc.value)


def test_the_default_is_off():
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from momwire import _substructure as s; print(s.SUBSTRUCTURE)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "off"


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_refused_when_r_would_have_fewer_than_two_sectors():
    # a mast and one radial and one counterpoise of different lengths
    wires, npe, feeds = field(1)
    wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 1.3, 0.0)]))
    npe.append([9])
    with pytest.raises(RotationalSymmetryRefused, match="fewer than 2 sectors"):
        build((wires, npe, feeds))


def test_refused_when_t_is_larger_than_r():
    wires, npe, feeds = counterpoise(2)
    npe[-1] = [40]
    with pytest.raises(
        RotationalSymmetryRefused, match=r"\(T, 46 segments\) is larger"
    ):
        build((wires, npe, feeds))


def test_served_over_a_pec_ground_since_step_3():
    """Step 2 refused every ground; step 3 (`SPLIT_GROUNDS`) serves PEC,
    and the answer is the dense solve's. The other grounds and buried decks
    are `test_symmetry_ground_2238.py`'s."""
    wires, npe, feeds = counterpoise(8)
    deck = ([w + np.array([0.0, 0.0, 0.5]) for w in wires], npe, feeds)
    s = build(deck, ground_z=0.0)
    assert s._rotational_map.split is not None
    d = build(deck, rot=False, ground_z=0.0)
    before = ss.RUNS["bs2"]
    z, c = s.compute_impedance()
    assert ss.RUNS["bs2"] == before + 1
    zd, cd = d.compute_impedance()
    assert ss.RUNS["bs2"] == before + 1
    assert rel(z, zd) <= TOL
    assert rel(c, cd) <= TOL


def test_refused_when_a_sector_of_r_is_meshed_differently():
    wires, npe, feeds = counterpoise(8)
    npe[3] = [9]
    with pytest.raises(RotationalSymmetryRefused, match="meshed"):
        build((wires, npe, feeds))


def test_refused_when_the_copies_meet_only_at_the_loose_bar():
    # two radials whose far ends miss each other's image by 1e-7 m: a pair
    # at TOL_REL, none at EXACT_REL
    wires, npe, feeds = counterpoise(2, length=0.5)
    npe[-1] = [3]
    wires[2] = wires[2] + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1e-7]])
    with pytest.raises(RotationalSymmetryRefused, match="symmetric idealisation"):
        build((wires, npe, feeds))


def test_a_radial_moved_1_mm_leaves_r_and_the_answer_is_the_decks():
    """momwire#2238's adversarial probe: one radial 1 mm long. It is no
    longer anyone's image, so it joins T at a coarser N (or is refused),
    and the answer is that deck's own, never the symmetric one."""
    wires, npe, feeds = counterpoise(8)
    wires[3] = wires[3].copy()
    wires[3][-1] *= 1.0 + 1e-3 / float(np.linalg.norm(wires[3][-1]))
    d = (wires, npe, feeds)
    s, zs, cs = split(d)
    smap = s._rotational_map
    assert 3 in smap.axial and smap.n_sectors < 8
    zd, cd, _pd = dense(d)
    assert rel(zs, zd) <= TOL and rel(cs, cd) <= TOL


def test_refused_when_t_meets_r_off_the_axis():
    """A wire of T joined to one radial's tip: that radial's mesh is no
    longer its siblings' (a junctioned end keeps a basis a free end drops),
    so Z_RR is not block-circulant, and the split says so rather than
    solving it."""
    wires, npe, feeds = field(8)
    tip = wires[1][-1]
    wires.append(np.array([tip, tip + np.array([0.0, 0.0, 0.4])]))
    npe.append([4])
    with pytest.raises(RotationalSymmetryRefused, match="junctioned at its end"):
        build((wires, npe, feeds))


def test_refused_on_the_point_matched_family():
    with pytest.raises(RotationalSymmetryRefused, match="bs2 only"):
        build(counterpoise(8), cls=SinusoidalSolver)


# ----------------------------------------------------------------------
# Agreement against dense
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("slope", [0.0, 0.3])
@pytest.mark.parametrize("deck", ["headed", "counterpoise"])
def test_split_matches_dense(deck, n, slope):
    d = {"headed": headed, "counterpoise": counterpoise}[deck](n, slope=slope)
    s, zs, cs = split(d)
    zd, cd, pd = dense(d)
    assert rel(zs, zd) <= TOL
    assert rel(cs, cd) <= TOL
    ps = s.compute_port_solution()
    assert rel(ps.y, pd.y) <= TOL
    assert rel(ps.coeffs, pd.coeffs) <= TOL
    # the transpose read of Z(R, T) is roundoff
    assert s.rotational_symmetry_stats["transpose_spread"] < 1e-12


def test_split_matches_dense_on_an_invariant_t_under_prefer(monkeypatch):
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "prefer")
    rs._SECTOR_MAP_CACHE.clear()
    d = hatted(16)
    s, zs, cs = split(d)
    assert s._rotational_map.n_sectors == 16
    zd, cd, _pd = dense(d)
    assert rel(zs, zd) <= TOL
    assert rel(cs, cd) <= TOL


def test_split_matches_dense_with_a_radial_drawn_backwards():
    wires, npe, feeds = counterpoise(8)
    wires[4] = wires[4][::-1].copy()
    d = (wires, npe, feeds)
    s, zs, cs = split(d)
    assert s._rotational_map.reversed
    zd, cd, _pd = dense(d)
    assert rel(zs, zd) <= TOL
    assert rel(cs, cd) <= TOL


def test_the_agreement_gate_fails_without_the_schur_term(monkeypatch):
    """Negative control: S = Z_TT alone (the coupling through R dropped)
    must fail the gate the agreement tests pass."""
    d = counterpoise(8)
    zd, cd, _pd = dense(d)
    monkeypatch.setattr(ss, "_schur", lambda z_tt, W, A: z_tt.copy())
    _s, zs, cs = split(d)
    assert rel(zs, zd) > 1e-3
    assert rel(cs, cd) > 1e-3


# ----------------------------------------------------------------------
# Decks the harmonic route serves are untouched
# ----------------------------------------------------------------------


def _screen():
    return field(8)


def _cage():
    wires, npe, feeds = hatted(8, n_hat=8)
    return wires, npe, feeds


@pytest.mark.parametrize("deck", [_screen, _cage])
@pytest.mark.parametrize("mode", ["fallback"])
def test_served_decks_are_byte_identical(monkeypatch, deck, mode):
    d = deck()
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "off")
    rs._SECTOR_MAP_CACHE.clear()
    off = build(d)
    z0, c0 = off.compute_impedance()
    p0 = off.compute_port_solution()
    monkeypatch.setattr(ss, "SUBSTRUCTURE", mode)
    rs._SECTOR_MAP_CACHE.clear()
    on = build(d)
    assert on._rotational_map.split is None
    assert on._rotational_map == off._rotational_map
    before = ss.RUNS["bs2"]
    z1, c1 = on.compute_impedance()
    p1 = on.compute_port_solution()
    assert ss.RUNS["bs2"] == before
    assert np.asarray(z0).tobytes() == np.asarray(z1).tobytes()
    assert c0.tobytes() == c1.tobytes()
    assert p0.y.tobytes() == p1.y.tobytes()
    assert p0.coeffs.tobytes() == p1.coeffs.tobytes()


def test_mirrors_still_take_the_decks_they_serve(monkeypatch):
    """With both switches on, the mirror route keeps the headed deck: it is
    exact in its irreps, and the split is read last."""
    monkeypatch.setattr(ms, "MIRRORS", "fallback")
    rs._SECTOR_MAP_CACHE.clear()
    s = build(headed(8))
    assert s._rotational_map.group is not None
    assert s._rotational_map.split is None


# ----------------------------------------------------------------------
# R and T must carry one radius and one jacket (the transpose read)
# ----------------------------------------------------------------------


def _mixed(deck, prop):
    """`build` keywords giving T (the mast and the head) a property R (the
    radials) does not have."""
    wires, _npe, _feeds = deck
    smap_t = {0, *range(len(wires) - 3, len(wires))}
    nw = len(wires)
    if prop == "radius":
        return {"wire_radius": [0.003 if w in smap_t else 0.002 for w in range(nw)]}
    if prop == "jacket":
        return {
            "insulation_radius": [0.006 if w in smap_t else None for w in range(nw)],
            "insulation_eps_r": [2.3 if w in smap_t else None for w in range(nw)],
        }
    return {"wire_conductivity": [3.5e7 if w in smap_t else 5.8e7 for w in range(nw)]}


@pytest.mark.parametrize(
    ("prop", "words"),
    [("radius", "conductor radius 3 mm against 2 mm"), ("jacket", "jacket radius")],
)
def test_refused_when_r_and_t_differ_in_radius_or_jacket(prop, words):
    """The fill regularises each observer row with its own wire's radius
    (and jacket), so Z(R, T) is not Z(T, R)^T across such a pair, and the
    split reads it that way."""
    d = headed(8)
    with pytest.raises(RotationalSymmetryRefused, match=words) as exc:
        build(d, **_mixed(d, prop))
    assert "one radius and one jacket" in str(exc.value)


def test_a_conductivity_difference_keeps_z_symmetric_and_is_served():
    d = headed(8)
    extra = _mixed(d, "conductivity")
    s = build(d, **extra)
    assert s._rotational_map.split is not None
    before = ss.RUNS["bs2"]
    zs, cs = s.compute_impedance()
    assert ss.RUNS["bs2"] == before + 1
    zd, cd = build(d, rot=False, **extra).compute_impedance()
    assert rel(zs, zd) <= TOL
    assert rel(cs, cd) <= TOL
    assert s.rotational_symmetry_stats["transpose_spread"] < 1e-12


def test_without_the_reciprocity_check_a_thicker_mast_misses_dense(monkeypatch):
    """Negative control for the refusal: the split read anyway on a mast
    1.5x the radials' radius misses the dense solve far outside the bar,
    and its own transpose_spread says so."""
    d = headed(8)
    extra = _mixed(d, "radius")
    zd, cd = build(d, rot=False, **extra).compute_impedance()
    monkeypatch.setattr(ss, "_check_reciprocal", lambda *a: None)
    s = build(d, **extra)
    zs, cs = s.compute_impedance()
    assert rel(zs, zd) > 1e-7
    assert s.rotational_symmetry_stats["transpose_spread"] > 1e-6
