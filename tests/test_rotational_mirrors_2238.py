"""momwire#2238 step 1: vertical mirror planes in the sector route.

The rotation reading (`_rotational_symmetry`, #1029 / #1897) serves a deck
that is N copies of one sector about a vertical axis. `_mirror_symmetry`
reads the deck's largest group of rotations about a vertical axis and
reflections in vertical planes through it (C_N, C_Nv, C_s, C_2v) and solves
it in a symmetry-adapted basis, one block per irrep, solving only the irreps
the excitation touches.

The decks are invented (`scratch/2238-mirrors/decks.py` holds the same ones
at measuring size):

* (a) a mast over 16 radials -- C16v, which the rotation reading serves as
  C16; through the mirrors only under `MIRRORS = "prefer"`;
* (b) the same with a flat zig-zag head in the x-z plane, closed by a bar
  over the axis: C2v, and refused by the rotation reading (the bar is its
  own image under C2, run backwards);
* (c) #1897's 4-fold cage, C4v;
* (d) off-axis feeds on (b) and (c), which touch several irreps.

Every gate is the route against the dense solve of the SAME deck, at the
sector route's bars (#1029's G1): |dZ|/|Z| <= 1e-9, currents <= 1e-8.

The route is off by default (`MIRRORS = "off"`); every test here runs under
"fallback" unless it says otherwise.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, SinusoidalSolver
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs
from momwire._rotational_symmetry import RotationalSymmetryRefused

pytestmark = pytest.mark.reach(4)

WL = 2.0
Z_TOL = 1e-9
C_TOL = 1e-8
GROUNDS = {"free": {}, "pec": dict(ground_z=0.0)}
SOMM = dict(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld")
FAMILIES = (BSplineSolver, SinusoidalSolver)


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def radials(n=16, *, z0=0.0, arm=0.5, mast=0.48):
    wires = [np.array([(0.0, 0.0, z0), (0.0, 0.0, z0 + mast)])]
    npe = [[12]]
    for i in range(n):
        th = 2 * math.pi * i / n
        wires.append(
            np.array(
                [(0.0, 0.0, z0), (_c(arm * math.cos(th)), _c(arm * math.sin(th)), z0)]
            )
        )
        npe.append([7])
    return wires, npe, [(0, 0.02, 1 + 0j)]


def headed(n=16, *, z0=0.0, a=0.2, b=0.08):
    """(b): `radials` plus a zig-zag head in the x-z plane on the mast top:
    two arms (wires n+1, n+2), mirror images in x, and a bar (wire n+3)
    joining their far ends over the axis."""
    wires, npe, feeds = radials(n, z0=z0)
    x0, y0, z = wires[0][-1]
    right = np.array(
        [
            (x0, y0, z),
            (x0 + a, y0, z + b),
            (x0 + a / 3, y0, z + 2 * b),
            (x0 + a, y0, z + 3 * b),
        ]
    )
    left = right.copy()
    left[:, 0] = -left[:, 0]
    wires += [right, left, np.array([left[-1], right[-1]])]
    npe += [[4, 4, 4], [4, 4, 4], [7]]
    return wires, npe, feeds


def cage(n=4, *, lift=0.0):
    H, FOOT, R = 0.5, 0.05, 0.08
    z0, z1, z2 = lift, lift + FOOT, lift + H
    foot = [
        (_c(R * math.cos(2 * math.pi * i / n)), _c(R * math.sin(2 * math.pi * i / n)))
        for i in range(n)
    ]
    wires = [
        np.array([(0.0, 0.0, z0), (0.0, 0.0, z1)]),
        np.array([(0.0, 0.0, z1), (0.0, 0.0, z2)]),
    ]
    npe = [[3], [10]]
    for x, y in foot:
        wires.append(np.array([(x, y, z1), (x, y, z2)]))
        npe.append([8])
    for i in range(n):
        (ax, ay), (bx, by) = foot[i], foot[(i + 1) % n]
        wires.append(np.array([(ax, ay, z2), (bx, by, z2)]))
        npe.append([3])
    for x, y in foot:
        wires.append(np.array([(0.0, 0.0, z1), (x, y, z1)]))
        npe.append([3])
    return wires, npe, [(0, 0.025, 1 + 0j)]


def build(cls, wires, npe, feeds, *, rot=True, ground="free", extra=None):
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
    kw.update(GROUNDS[ground] if extra is None else extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**kw)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(autouse=True)
def fallback(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "fallback")
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


@pytest.fixture
def prefer(monkeypatch):
    """Route a deck the rotation reading serves through its mirror group."""
    monkeypatch.setattr(ms, "MIRRORS", "prefer")


def agree(cls, deck, *, ground="free", feeds=None):
    """Route and dense on one deck: `(route solver, dZ, dc)`, the route's
    run counted so a gate can tell it ran."""
    wires, npe, f = deck
    feeds = f if feeds is None else feeds
    s = build(cls, wires, npe, feeds, ground=ground)
    d = build(cls, wires, npe, feeds, rot=False, ground=ground)
    assert s._rotational_map is not None and s._rotational_map.group is not None
    before = ms.RUNS[_family(cls)]
    zs, cs = s.compute_impedance()
    assert ms.RUNS[_family(cls)] == before + 1, "the mirror route did not run"
    zd, cd = d.compute_impedance()
    return s, rel(zs, zd), rel(cs, cd)


def _family(cls):
    return "bs2" if cls is BSplineSolver else "sinusoidal"


# ----------------------------------------------------------------------
# Reading the group
# ----------------------------------------------------------------------


def test_the_headed_deck_reads_as_c2v_and_the_rotation_reading_refuses_it():
    wires, npe, feeds = headed()
    s = build(BSplineSolver, wires, npe, feeds)
    g = s._rotational_map.group
    assert g.name == "C2v" and g.order == 4
    # the mast is fixed by every element; nothing else is
    assert s._rotational_map.axial == (0,)
    # The rotation reading alone refuses the same deck.
    rs._SECTOR_MAP_CACHE.clear()
    with pytest.raises(RotationalSymmetryRefused):
        rs._rotation_map(rs._SectorInputs(s), rs.TOL_REL)


def test_off_by_default_the_headed_deck_is_refused_as_today(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "off")
    rs._SECTOR_MAP_CACHE.clear()
    with pytest.raises(RotationalSymmetryRefused, match="rotational symmetry: "):
        build(BSplineSolver, *headed())
    assert ms.MIRRORS == "off"


def test_the_default_is_off():
    """Nothing moves unasked: the default leaves every reading as before."""
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import momwire._mirror_symmetry as m; print(m.MIRRORS)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "off"


def test_radial_and_cage_decks_keep_the_rotation_reading_under_fallback():
    """With every default, a deck the rotation reading serves is served by
    it, as before: no group on the map, so the harmonic route runs."""
    for deck in (radials(), cage()):
        s = build(BSplineSolver, *deck)
        assert s._rotational_map.group is None
        assert s._rotational_map.n_sectors in (16, 4)


def test_prefer_mirrors_reads_the_full_dihedral_group(prefer):
    assert build(BSplineSolver, *radials())._rotational_map.group.name == "C16v"
    assert build(BSplineSolver, *cage())._rotational_map.group.name == "C4v"


def test_the_adapted_basis_is_orthonormal_and_complete():
    """Every irrep partner's columns together are a unitary change of basis,
    fixed unknowns included: the bar's middle basis, which C2 and one mirror
    carry onto MINUS itself, lands only in the irreps whose character is -1
    there."""
    wires, npe, feeds = headed()
    s = build(SinusoidalSolver, wires, npe, feeds)
    g = s._rotational_map.group
    geom = s._build_geometry()
    n = int(geom["n_segs"])
    first = np.asarray(geom["wire_first"])
    stop = np.append(first[1:], n)
    wd = [np.arange(first[w], stop[w]) for w in range(first.size)]
    act = ms.dof_action(g, wd, n)
    filled = np.zeros(n, bool)
    for w in g.rep_wires():
        filled[wd[w]] = True
    ad = ms.adapted_basis(g, act, filled)
    cols = [U.toarray() for i in range(len(ad.irreps)) for _p, U in ms.partners(ad, i)]
    Q = np.hstack(cols)
    assert Q.shape == (n, n)
    assert np.max(np.abs(Q.conj().T @ Q - np.eye(n))) < 1e-12
    # the bar: an odd segment count, so one segment is its own image reversed
    bar = wd[len(wires) - 1]
    mid = int(bar[bar.size // 2])
    names = [
        ad.irreps[i].name for i in range(len(ad.irreps)) for _p in ms.partners(ad, i)
    ]
    carried = {names[k] for k, U in enumerate(cols) if np.max(np.abs(U[mid])) > 1e-12}
    chars = {ir.name: ir.D[:, 0, 0].real for ir in ad.irreps}
    for name in carried:
        # every element fixing the middle segment does so with sign -1
        fixing = [i for i in range(g.order) if act.perm[i, mid] == mid]
        assert all(chars[name][i] == act.sign[i, mid] for i in fixing)


def test_the_dense_operator_commutes_with_the_dof_action():
    """R(g)^T Z R(g) == Z for every element, on the dense bs2 fill: the dof
    action (reversed wires' bases read backwards, sign flipped) is the
    operator's own symmetry."""
    wires, npe, feeds = headed(8)
    s = build(BSplineSolver, wires, npe, feeds, rot=False)
    geom = s._build_geometry()
    supp_seg, polys, _kcl, _knots, wbg = s._build_basis_polynomials(geom)
    n = supp_seg.shape[0]
    Z = s._compute_Z_operator(geom, supp_seg, polys)
    rs._SECTOR_MAP_CACHE.clear()
    g = ms.find_group([np.asarray(w, float) for w in wires], 1e-9)
    assert g.name == "C2v"
    wd = [np.array([int(l2g[i]) for i in range(len(k))]) for k, l2g in wbg]
    act = ms.dof_action(g, wd, n)
    scale = float(np.max(np.abs(Z)))
    for i in range(g.order):
        p, sg = act.perm[i], act.sign[i]
        ZR = Z[np.ix_(p, p)] * sg[:, None] * sg[None, :]
        assert float(np.max(np.abs(ZR - Z))) / scale < 1e-9


# ----------------------------------------------------------------------
# Agreement with the dense solve
# ----------------------------------------------------------------------


@pytest.mark.parametrize("cls", FAMILIES)
@pytest.mark.parametrize("ground", ["free", "pec"])
def test_b_headed_deck_axial_feed_solves_a1_only(cls, ground):
    z0 = 0.3 if ground == "pec" else 0.0
    s, dz, dc = agree(cls, headed(z0=z0), ground=ground)
    st = s.rotational_symmetry_stats
    assert st["group"] == "C2v"
    assert st["solved"] == ["A1"]
    assert set(st["skipped"]) == {"A2", "B1", "B2"}
    assert st["left_out_max"] <= 1e-15
    assert st["blocks"]["A1"] < st["n"] / 2
    assert dz <= Z_TOL and dc <= C_TOL


@pytest.mark.parametrize("cls", FAMILIES)
@pytest.mark.parametrize("ground", ["free", "pec"])
def test_a_and_c_through_the_mirrors(cls, ground, prefer):
    z0 = 0.3 if ground == "pec" else 0.0
    for deck, name in ((radials(z0=z0), "C16v"), (cage(lift=z0), "C4v")):
        s, dz, dc = agree(cls, deck, ground=ground)
        st = s.rotational_symmetry_stats
        assert st["group"] == name
        assert st["solved"] == ["A1"]
        assert dz <= Z_TOL and dc <= C_TOL


@pytest.mark.parametrize("cls", FAMILIES)
@pytest.mark.parametrize(
    "wire,arc,want",
    [
        (1, 0.1, {"A1", "B1"}),  # the 0 deg radial: in the x-z mirror
        (5, 0.1, {"A1", "B2"}),  # the 90 deg radial: in the y-z mirror
        (2, 0.1, {"A1", "A2", "B1", "B2"}),  # 22.5 deg: a regular orbit
        (17, 0.05, {"A1", "B1"}),  # the right head arm, in the x-z plane
        # the bar, off its middle: even under the x-z mirror, and C2 carries
        # it onto itself reversed, so both C2 characters
        (19, 0.1, {"A1", "B1"}),
    ],
)
def test_d_off_axis_feeds_touch_several_irreps(cls, wire, arc, want):
    wires, npe, _f = headed()
    s, dz, dc = agree(cls, (wires, npe, None), feeds=[(wire, arc, 1 + 0j)])
    st = s.rotational_symmetry_stats
    assert set(st["solved"]) <= want and len(st["solved"]) >= 2
    assert st["left_out_max"] <= 1e-15
    assert dz <= Z_TOL and dc <= C_TOL


@pytest.mark.parametrize("cls", FAMILIES)
def test_d_a_lone_port_on_the_cage_uses_the_e_irrep(cls, prefer):
    s, dz, dc = agree(cls, cage(), feeds=[(2, 0.2, 1 + 0j)])
    st = s.rotational_symmetry_stats
    assert "E1" in st["solved"]
    assert dz <= Z_TOL and dc <= C_TOL


@pytest.mark.parametrize("cls", FAMILIES)
def test_the_port_solution_agrees_with_every_port_off_the_axis(cls):
    wires, npe, _f = headed()
    feeds = [(0, 0.02, 1 + 0j), (2, 0.1, 0j), (17, 0.05, 0j), (19, 0.1, 0j)]
    s = build(cls, wires, npe, feeds)
    d = build(cls, wires, npe, feeds, rot=False)
    ps, pd = s.compute_port_solution(), d.compute_port_solution()
    assert rel(ps.y, pd.y) <= Z_TOL
    assert rel(ps.coeffs, pd.coeffs) <= C_TOL
    assert set(s.rotational_symmetry_stats["solved"]) == {"A1", "A2", "B1", "B2"}


def test_the_fill_report_names_the_group_and_its_blocks():
    s = build(BSplineSolver, *headed())
    s.compute_impedance()
    sector = s.fill_report()["sector"]
    assert sector["group"] == "C2v"
    assert list(sector["irreps"]) == ["A1"]
    assert sector["blocks"] == [sector["irreps"]["A1"]]
    assert sector["wire_sector"][0] == -1  # the mast, fixed by every element


# ----------------------------------------------------------------------
# What it must never do
# ----------------------------------------------------------------------


def _moved(wires, w, dx):
    wires = [x.copy() for x in wires]
    wires[w][-1] += np.asarray(dx)
    return wires


@pytest.mark.parametrize("cls", FAMILIES)
def test_a_head_wire_moved_1_mm_breaking_every_mirror_is_refused(cls):
    """The right arm's tip moved 1 mm diagonally: no element maps the deck
    onto itself any more, so the route refuses, by the rotation reading's
    sentence, before any fill."""
    wires, npe, feeds = headed()
    n = len(wires)
    w = _moved(wires, n - 3, (0.001, 0.001, 0.0))
    w[n - 1] = w[n - 1].copy()
    w[n - 1][-1] = w[n - 3][-1]  # the bar follows, so the head stays closed
    with pytest.raises(RotationalSymmetryRefused, match="rotational symmetry: "):
        build(cls, w, npe, feeds)


@pytest.mark.parametrize("cls", FAMILIES)
def test_a_radial_lengthened_1_mm_is_solved_at_the_smaller_group(cls):
    """The 0 deg radial 1 mm longer: the x-z mirror survives and nothing
    else does. The route reads Cs, agrees with the dense solve of THE MOVED
    DECK, and that answer is not the symmetric one."""
    wires, npe, feeds = headed()
    w = _moved(wires, 1, (0.001, 0.0, 0.0))
    s, dz, dc = agree(cls, (w, npe, feeds))
    assert s._rotational_map.group.name == "Cs"
    assert dz <= Z_TOL and dc <= C_TOL
    z_moved = s.compute_impedance()[0]
    z_sym = build(cls, wires, npe, feeds).compute_impedance()[0]
    assert abs(z_moved - z_sym) / abs(z_sym) > 1e-6


@pytest.mark.parametrize("cls", FAMILIES)
def test_a_flipped_sign_on_a_mirror_fixed_wire_is_caught(cls, monkeypatch):
    """Tamper with the projector: the right head arm lies in the x-z mirror,
    which fixes each of its unknowns with sign +1; flip that to -1 (the
    convention of a wire the mirror reverses). The arm's unknowns then leave
    A1, and the agreement gate must catch it."""
    real = ms.dof_action

    def tampered(group, wire_dofs, n):
        act = real(group, wire_dofs, n)
        sign = act.sign.copy()
        arm = wire_dofs[len(wire_dofs) - 3]
        for i in range(1, group.order):
            fixed = arm[act.perm[i, arm] == arm]
            sign[i, fixed] = -sign[i, fixed]
        return ms.DofAction(act.perm, sign)

    monkeypatch.setattr(ms, "dof_action", tampered)
    try:
        _s, dz, dc = agree(cls, headed())
    except RotationalSymmetryRefused as exc:
        # bs2: the tampered action no longer carries the KCL rows onto
        # themselves, and the constraint check refuses before the fill.
        assert "junction constraints do not map onto themselves" in str(exc)
        return
    assert dz > 1e-6 or dc > 1e-6


def test_a_deck_with_no_group_keeps_the_rotation_readings_refusal():
    """momwire#1338's mast and one radial: every element of its one mirror
    fixes every wire, so there is nothing to solve by and the refusal is the
    one it always was."""
    wires = [
        np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 13.0)]),
        np.array([(0.0, 0.0, 3.0), (10.0, 0.0, 3.0)]),
    ]
    with pytest.raises(RotationalSymmetryRefused, match="N >= 2 sectors"):
        BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=[[11], [7]],
            wire_radius=1e-3,
            junctions=[((0, "start"), (1, "start"))],
            rotational_symmetry=True,
        )


@pytest.mark.parametrize("cls", FAMILIES)
def test_over_sommerfeld_the_headed_deck_is_served_since_step_3(cls):
    """Step 1 served free space and PEC only; step 3 (`MIRROR_GROUNDS`)
    serves the Sommerfeld ground too, and the answer is the dense solve's.
    Buried decks and the other grounds are `test_symmetry_ground_2238.py`'s."""
    wires, npe, feeds = headed(z0=0.3)
    s = build(cls, wires, npe, feeds, extra=SOMM)
    assert s._rotational_map.group.name == "C2v"
    d = build(cls, wires, npe, feeds, rot=False, extra=SOMM)
    before = ms.RUNS[_family(cls)]
    z, c = s.compute_impedance()
    assert ms.RUNS[_family(cls)] == before + 1
    zd, cd = d.compute_impedance()
    assert ms.RUNS[_family(cls)] == before + 1
    assert rel(z, zd) <= Z_TOL
    assert rel(c, cd) <= C_TOL


@pytest.mark.parametrize("cls", FAMILIES)
def test_the_swept_entry_takes_the_mirror_route(cls):
    wires, npe, feeds = headed()
    s = build(cls, wires, npe, feeds)
    d = build(cls, wires, npe, feeds, rot=False)
    ks = 2 * np.pi / np.array([1.9, 2.0, 2.1])
    before = ms.RUNS[_family(cls)]
    z_route = np.asarray(s.compute_impedance_swept(ks))
    assert ms.RUNS[_family(cls)] == before + 3
    assert rel(z_route, np.asarray(d.compute_impedance_swept(ks))) <= Z_TOL
