"""momwire#2238 step 3: the symmetry route over a ground and buried.

Steps 1 and 2 served free space (and PEC, for the mirror route) only. A
horizontal ground is carried onto itself by every rotation about a vertical
axis and every reflection in a vertical plane, so the mirror group
(`_mirror_symmetry`) and the split's C_N sub-structure (`_substructure`) are
symmetries of the ground's fills too: the image, the Sommerfeld remainder
and, on a buried deck, the cross-medium family. The route's one row-compact
fill restricts each of them to the representative rows.

The decks are invented (`scratch/2238-ground/decks.py` holds them at
measuring size): a mast over 4 radials under a flat zig-zag head in the x-z
plane (C2v; the split reads R = the radials, T = mast and head), elevated
over PEC, a reflection-coefficient and a Sommerfeld ground, and buried (each
radial an air wire down to the surface and a buried wire on from there, a
crossing junction between them).

Every agreement gate is the route against the dense solve of the SAME deck
(rotational_symmetry=False, the route's run counter read across it), at the
sector route's bars (#1029's G1): |dZ|/|Z| <= 1e-9, currents <= 1e-8. On a
buried deck the dense fill itself is not exactly equivariant: the crossing
fill's far blocks go through a 1e-7 ACA pass whose pivots follow the wire
order, which puts the route 1e-11 .. 1e-10 from dense there (1e-13 with
MOMWIRE_CROSSING_FORCE_DENSE=1; `scratch/2238-ground/README.md`).

Both switches stay off by default; each test sets the one it reads.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver, bspline
from momwire import _aca
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs
from momwire import _substructure as ss
from momwire._rotational_symmetry import RotationalSymmetryRefused

pytestmark = pytest.mark.reach(4)

WL = 12.0
Z_TOL = 1e-9
C_TOL = 1e-8
SOIL = (13.0, 0.005)
GROUNDS = {
    "pec": dict(ground_z=0.0),
    "refl-coef": dict(ground_z=0.0, ground_eps=SOIL, ground_model="refl-coef"),
    "sommerfeld": dict(ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld"),
    "buried": dict(ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld"),
}
SWITCHES = {"mirror": ("fallback", "off"), "split": ("off", "fallback")}


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def _ray(th, r, z):
    return (_c(r * math.cos(th)), _c(r * math.sin(th)), z)


def deck(ground, *, n=4, feedline=False, longer=0.0, head_off=0.0):
    """`BSplineSolver` keywords: the mast, n radials, the head; `longer`
    lengthens radial 0 by that many metres, `head_off` moves the right
    arm's far vertex that far off the head's plane."""
    hub = 0.3 if ground == "buried" else 0.8
    wires = [np.array([(0.0, 0.0, hub), (0.0, 0.0, hub + 2.5)])]
    npe = [[8]]
    below = []
    for i in range(n):
        th = 2 * math.pi * i / n
        reach = 2.5 + (longer if i == 0 else 0.0)
        if ground == "buried":
            wires.append(np.array([(0.0, 0.0, hub), _ray(th, 0.6, 0.0)]))
            npe.append([3])
            below.append(np.array([_ray(th, 0.6, 0.0), _ray(th, reach, -0.1)]))
        else:
            wires.append(np.array([(0.0, 0.0, hub), _ray(th, reach, 0.3)]))
            npe.append([7])
    for w in below:
        wires.append(w)
        npe.append([6])
    x0, y0, z = (float(t) for t in wires[0][-1])
    right = np.array(
        [
            (x0, y0, z),
            (x0 + 0.6, y0, z + 0.2),
            (x0 + 0.2, y0, z + 0.4),
            (x0 + 0.6, y0, z + 0.6),
        ]
    )
    left = right.copy()
    left[:, 0] = 2 * x0 - left[:, 0]
    right[-1, 1] += head_off
    wires += [right, left, np.array([left[-1], right[-1]])]
    npe += [[2, 2, 2], [2, 2, 2], [4]]
    if feedline:
        wires.append(np.array([(0.0, 0.0, hub), _ray(math.radians(5.0), 3.0, 0.2)]))
        npe.append([4])
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=[(0, 0.1, 1 + 0j)],
        wavelength=WL,
        wire_radius=0.002,
        degree=2,
        **GROUNDS[ground],
    )


def build(kw, *, rot=True, cls=BSplineSolver, **extra):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(rotational_symmetry=rot, **kw, **extra)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def runs():
    return ms.RUNS["bs2"] + ss.RUNS["bs2"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "off")
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "off")
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


def switch(monkeypatch, route):
    mirrors, split = SWITCHES[route]
    monkeypatch.setattr(ms, "MIRRORS", mirrors)
    monkeypatch.setattr(ss, "SUBSTRUCTURE", split)
    rs._SECTOR_MAP_CACHE.clear()


def dense(kw, **extra):
    """The dense solve, proven not to have gone through either route."""
    d = build(kw, rot=False, **extra)
    assert d._rotational_map is None
    before = runs()
    z, c = d.compute_impedance()
    p = d.compute_port_solution()
    assert runs() == before, "the dense solve went through a route"
    return z, c, p


# ----------------------------------------------------------------------
# Against the dense solve
# ----------------------------------------------------------------------


@pytest.mark.parametrize("ground", list(GROUNDS))
@pytest.mark.parametrize("route", list(SWITCHES))
def test_the_headed_deck_matches_dense(monkeypatch, ground, route):
    kw = deck(ground)
    zd, cd, pd = dense(kw)
    switch(monkeypatch, route)
    s = build(kw)
    smap = s._rotational_map
    if route == "mirror":
        assert smap.group is not None and smap.group.name == "C2v"
    else:
        assert smap.split is not None and smap.n_sectors == 4
    before = runs()
    z, c = s.compute_impedance()
    p = s.compute_port_solution()
    assert runs() == before + 2
    assert rel(z, zd) <= Z_TOL
    assert rel(c, cd) <= C_TOL
    assert rel(p.y, pd.y) <= Z_TOL
    assert rel(p.coeffs, pd.coeffs) <= C_TOL
    if route == "mirror":
        assert s.rotational_symmetry_stats["solved"] == ["A1"]
    else:
        # The transpose read stands on the ground operator's reciprocity.
        assert s.rotational_symmetry_stats["transpose_spread"] <= 1e-12


@pytest.mark.parametrize("ground", ["sommerfeld", "buried"])
def test_a_feed_line_off_one_side_is_split(monkeypatch, ground):
    """G trivial: the mirror route has nothing to use, the split does."""
    kw = deck(ground, feedline=True)
    zd, cd, _pd = dense(kw)
    switch(monkeypatch, "split")
    s = build(kw)
    assert s._rotational_map.split is not None
    z, c = s.compute_impedance()
    assert rel(z, zd) <= Z_TOL
    assert rel(c, cd) <= C_TOL


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(
            True,
            id="table",
            # the table route needs numpy's own OpenBLAS (`bspline._CROSSING_CHEB_BLAS`)
            marks=pytest.mark.skipif(
                _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
                reason="numpy bundles no OpenBLAS: the table route does not serve",
            ),
        ),
        pytest.param(False, id="no-table"),
    ],
)
def test_the_route_composes_with_pair_reuse(monkeypatch, table):
    """Under pair_reuse the route agrees with the dense solve, which keys
    its cross family (eight radials: at four it repeats too little to key).
    The route's crossing is the unkeyed table's where the table serves
    (momwire#2322: a restricted fill reads no class map), counted as
    "table_rows"; with the table off it is the shipped serve's, which keys
    the cross family on the restricted rows."""
    kw = deck("buried", n=8)
    d = build(kw, rot=False, pair_reuse=True, crossing_cheb=table)
    zd, cd = d.compute_impedance()
    assert d._fill_cross_keyed is not None
    switch(monkeypatch, "mirror")
    s = build(kw, pair_reuse=True, crossing_cheb=table)
    before, routes = runs(), dict(bspline._CROSSING_CHEB_ROUTE)
    z, c = s.compute_impedance()
    assert runs() == before + 1
    rows = bspline._CROSSING_CHEB_ROUTE.get("table_rows", 0) - routes.get(
        "table_rows", 0
    )
    if table:
        assert rows == 1
        assert s._fill_cross_keyed is None
        assert s.pair_reuse_declined == bspline.BURIED_REUSE_UNREAD
    else:
        assert rows == 0
        assert s._fill_cross_keyed is not None and s._fill_cross_keyed["keyed"] >= 1
        assert s.pair_reuse_declined is None
    assert rel(z, zd) <= Z_TOL
    assert rel(c, cd) <= C_TOL


# ----------------------------------------------------------------------
# The adversarial probes
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "ground",
    # buried: three eight-radial buried solves, ~9 s
    ["sommerfeld", pytest.param("buried", marks=pytest.mark.slow)],
)
@pytest.mark.parametrize("route", list(SWITCHES))
def test_a_radial_1mm_longer_never_gets_the_symmetric_answer(
    monkeypatch, ground, route
):
    """The moved deck is solved at its own, smaller symmetry (the mirror
    route at Cs, the split at a smaller N): it matches the dense solve of
    the MOVED deck, and the symmetric deck's Z is far outside that. Eight
    radials, so the split still finds an R no smaller than its T."""
    z_sym = dense(deck(ground, n=8))[0]
    kw = deck(ground, n=8, longer=1e-3)
    zd = dense(kw)[0]
    switch(monkeypatch, route)
    s = build(kw)
    smap = s._rotational_map
    if route == "mirror":
        assert smap.group.name == "Cs"
    else:
        assert smap.split is not None and smap.n_sectors < 8
    z = s.compute_impedance()[0]
    agree = abs(z - zd) / abs(zd)
    assert agree <= Z_TOL
    assert abs(z - z_sym) / abs(z_sym) > 1e3 * max(agree, 1e-13)


@pytest.mark.parametrize("ground", ["sommerfeld", "buried"])
def test_a_head_arm_moved_1mm_is_refused_by_the_mirror_route(monkeypatch, ground):
    switch(monkeypatch, "mirror")
    with pytest.raises(RotationalSymmetryRefused, match="rotational symmetry: "):
        build(deck(ground, head_off=1e-3))


def _mirror_deck(tilt_deg):
    """Three wires from one node 4 m up, symmetric only in the plane through
    the node at `tilt_deg` from the horizontal: no ground shares it."""
    node = np.array([0.0, 0.0, 4.0])
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    ends = [
        np.array([2.0, 0.0, 2.0]),
        np.array([2.0, 0.0, -2.0]),
        2.0 * np.array([math.cos(1.1), math.sin(1.1), 0.0]),
    ]
    return dict(
        wires=[np.array([node, node + turn @ e]) for e in ends],
        n_per_edge_per_wire=[[8], [8], [8]],
        feeds=[(2, 0.5, 1 + 0j)],
        wavelength=WL,
        wire_radius=0.002,
        degree=2,
        **GROUNDS["sommerfeld"],
    )


@pytest.mark.parametrize("tilt", [0.0, 30.0])
@pytest.mark.parametrize("route", list(SWITCHES))
def test_a_mirror_the_ground_does_not_share_is_refused(monkeypatch, tilt, route):
    """A horizontal or tilted mirror plane is a symmetry of the wires and
    not of the ground; the route reads vertical planes and vertical axes
    only, so it finds nothing to use and refuses."""
    switch(monkeypatch, route)
    with pytest.raises(RotationalSymmetryRefused, match="rotational symmetry: "):
        build(_mirror_deck(tilt))


class _TerrainSolver(BSplineSolver):
    """A family whose ground the route does not know (the seam
    `_rotational_ground_kind` exists for)."""

    def _rotational_ground_kind(self):
        return "terrain"


@pytest.mark.parametrize(
    ("route", "words"),
    [
        ("mirror", "mirror route: the deck is over a 'terrain' ground"),
        ("split", "sub-structure split: the deck is over a 'terrain' ground"),
    ],
)
def test_an_unknown_ground_is_refused_by_name(monkeypatch, route, words):
    switch(monkeypatch, route)
    with pytest.raises(RotationalSymmetryRefused, match=words):
        build(deck("sommerfeld"), cls=_TerrainSolver)


# ----------------------------------------------------------------------
# The switches off
# ----------------------------------------------------------------------


@pytest.mark.parametrize("ground", ["sommerfeld", "buried"])
def test_switches_off_keep_the_rotation_refusal(ground):
    """Both switches off (the default): the headed deck over a ground is
    refused by the rotation reading as before step 3, before any fill."""
    assert ms.MIRRORS == "off" and ss.SUBSTRUCTURE == "off"
    before = runs()
    with pytest.raises(RotationalSymmetryRefused, match="rotational symmetry: "):
        build(deck(ground))
    assert runs() == before
