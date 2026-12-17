"""momwire#2340: an exact reading at a LOWER order no longer hides the full
order (Steve, 12-11: option 1, "take the higher order").

The sector route reads a deck at `EXACT_REL` (1e-9 of its extent) first and
solves a deck that passes there as given. A deck can pass at a lower order
than its own: radials about the ORIGIN, typed at a fixed number of decimals,
are exact negations and swaps of one another, so the 90-degree rotation maps
the printed digits onto themselves exactly while the 2*pi/N one misses by
the rounding. Before #2340 such a deck read as 4 sectors and the looser
reading that finds N never ran. Now a deck that passes exactly at N is read
again at `TOL_REL`, and a multiple of N found there is taken, solved as the
symmetric idealisation and advised as a loose-read deck always was. The
mirror reading (`_mirror_symmetry.read`) does the same with its group.

What is held here, every deck invented:

- the typed screen reads 4 sectors (C4v) at `EXACT_REL` and 16 (C16v) at
  `TOL_REL`, and both routes now take 16 / C16v, idealised and advised;
- what the route solves is the idealised model: its Z is that model's dense
  Z to the route's bar (|dZ|/|Z| <= 1e-9);
- a deck whose exact order is its full order keeps the exact map, bit for
  bit: the same map object fields, no idealisation, no advisory;
- a deck whose higher-order model `_idealised` refuses keeps its exact
  lower-order map (0.100.1's alternating-gap screen, exact at N = 2).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs

N = 16
WL = 4.0
Z_TOL = 1e-9
# The mirror route's tests carry its reach, as test_rotational_mirrors_2238.
MIRRORS = pytest.mark.reach(4)


def screen(n=N, *, decimals=7, arm=1.0, mast=1.2):
    """A mast on the z axis over `n` radials of length `arm`, every radial
    tip written at `decimals` decimals (None: full precision)."""
    wires = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, mast)])]
    npe = [[9]]
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = arm * math.cos(a), arm * math.sin(a)
        if decimals is not None:
            x, y = round(x, decimals), round(y, decimals)
        wires.append(np.array([(0.0, 0.0, 0.0), (x + 0.0, y + 0.0, 0.0)]))
        npe.append([5])
    return wires, npe


def build(wires, npe, *, rot=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=npe,
            degree=2,
            wavelength=WL,
            wire_radius=0.002,
            feeds=[(0, 0.1, 1 + 0j)],
            rotational_symmetry=rot,
        )


def inputs(wires, npe):
    return rs._SectorInputs(build(wires, npe, rot=False))


def rel(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "off")
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


def test_the_typed_screen_is_exact_only_at_a_quarter_of_its_order():
    """The premise: the exact reading alone finds 4 sectors and C4v; the
    loose one finds 16 and C16v."""
    inp = inputs(*screen())
    assert rs._read(inp, rs.EXACT_REL, diagnose=False).n_sectors == 4
    assert rs._read(inp, rs.TOL_REL).n_sectors == N
    extent = 1.2
    assert ms.find_group(inp.wires_polylines, rs.EXACT_REL * extent).name == "C4v"
    assert ms.find_group(inp.wires_polylines, rs.TOL_REL * extent).name == "C16v"


def test_the_rotation_reading_takes_the_higher_order():
    smap = rs._rotation_map(inputs(*screen()), rs.TOL_REL)
    assert smap.n_sectors == N
    assert smap.symmetric is not None
    dist, _w = smap.mismatch
    assert rs.EXACT_REL * smap.extent < dist <= rs.TOL_REL * smap.extent
    assert smap.tol == pytest.approx(rs.TOL_REL * smap.extent)


@MIRRORS
def test_the_mirror_reading_takes_the_larger_group():
    smap = ms.read(inputs(*screen()), rs.TOL_REL)
    assert smap.group.name == f"C{N}v" and smap.n_sectors == 2 * N
    assert smap.symmetric is not None
    dist, _w = smap.mismatch
    assert rs.EXACT_REL * smap.extent < dist <= rs.TOL_REL * smap.extent
    # The model is exactly C16v-symmetric: every element carries every wire
    # onto its image.
    g = smap.group
    centre = np.array([g.axis[0], g.axis[1], 0.0])
    for e, perm, flip in zip(g.elements, g.wire_perm, g.wire_flip):
        M = ms._xy_matrix(e, g.n_rot, g.mirror)
        for w, pl in enumerate(smap.symmetric):
            img = (pl - centre) @ M.T + centre
            want = smap.symmetric[perm[w]]
            if flip[w]:
                want = want[::-1]
            assert float(np.max(np.abs(img - want))) <= 1e-14


def test_the_rotation_route_solves_the_16_fold_model():
    wires, npe = screen()
    with pytest.warns(rs.RotationalSymmetryIdealised) as rec:
        route = _route(wires, npe)
    (advice,) = {
        str(w.message) for w in rec if w.category is rs.RotationalSymmetryIdealised
    }
    assert advice.startswith(
        f"rotational symmetry: solved the deck as exactly {N}-fold symmetric; "
    )
    smap = route._rotational_map
    assert smap.n_sectors == N and smap.group is None
    assert route.rotational_symmetry_idealised == advice
    model = build([np.array(p) for p in smap.symmetric], npe, rot=False)
    z_route = route.compute_impedance()[0]
    assert rel(z_route, model.compute_impedance()[0]) <= Z_TOL
    # ...and the model is the typed deck to the rounding's second order.
    deck = build(wires, npe, rot=False)
    assert rel(z_route, deck.compute_impedance()[0]) <= 1e-6


@MIRRORS
def test_the_mirror_route_solves_the_c16v_model(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "prefer")
    wires, npe = screen()
    with pytest.warns(rs.RotationalSymmetryIdealised) as rec:
        route = _route(wires, npe)
    (advice,) = {
        str(w.message) for w in rec if w.category is rs.RotationalSymmetryIdealised
    }
    assert advice.startswith(
        f"rotational symmetry: solved the deck as exactly C{N}v-symmetric; "
    )
    smap = route._rotational_map
    assert smap.group is not None and smap.group.name == f"C{N}v"
    model = build([np.array(p) for p in smap.symmetric], npe, rot=False)
    runs = ms.RUNS["bs2"]
    z_route = route.compute_impedance()[0]
    assert ms.RUNS["bs2"] == runs + 1
    assert rel(z_route, model.compute_impedance()[0]) <= Z_TOL


def _route(wires, npe):
    """The route's solver, its warnings left to the caller."""
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=npe,
        degree=2,
        wavelength=WL,
        wire_radius=0.002,
        feeds=[(0, 0.1, 1 + 0j)],
        rotational_symmetry=True,
    )


@pytest.mark.parametrize(
    "mirrors", ["off", pytest.param("prefer", marks=pytest.mark.reach(4))]
)
def test_a_deck_exact_at_its_full_order_keeps_its_exact_map(monkeypatch, mirrors):
    """Full precision: the exact reading already finds 16 (C16v), so the map
    is the exact reading's, field for field, with no model and no advisory."""
    monkeypatch.setattr(ms, "MIRRORS", mirrors)
    inp = inputs(*screen(decimals=None))
    smap = rs._sector_map(inp, rs.TOL_REL)
    if mirrors == "off":
        exact = rs._read(inp, rs.EXACT_REL, diagnose=False)
        assert smap.n_sectors == N
    else:
        polylines = [np.asarray(p, dtype=float) for p in inp.wires_polylines]
        extent = max(float(np.max(np.abs(p))) for p in polylines)
        group = ms.find_group(polylines, rs.EXACT_REL * extent)
        exact = ms._group_map(inp, group, polylines, rs.EXACT_REL * extent, extent)
        assert smap.group.name == f"C{N}v"
    assert smap == exact
    assert smap.symmetric is None and smap.mismatch is None
    assert smap.tol == pytest.approx(rs.EXACT_REL * smap.extent)
    with warnings.catch_warnings():
        warnings.simplefilter("error", rs.RotationalSymmetryIdealised)
        route = _route(*screen(decimals=None))
    assert route.rotational_symmetry_idealised is None


def test_a_higher_order_model_that_is_refused_keeps_the_exact_map():
    """Four radials with a free stub beyond each tip, the stub gaps +-5e-8 m
    alternating: EXACTLY 2-fold symmetric, 4-fold at 1e-6. The 4-fold mean
    of the gaps is 0, which would weld every stub to its radial, so the
    4-fold model is refused and the deck keeps its exact N = 2, as given."""
    d = 5e-8
    wires = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)])]
    npe = [[9]]
    for s in range(4):
        a = math.pi / 2 * s
        u = np.array([math.cos(a), math.sin(a), 0.0])
        wires.append(np.array([(0.0, 0.0, 0.0), u]))
        npe.append([6])
    for s, gap in enumerate((d, -d, d, -d)):
        a = math.pi / 2 * s
        u = np.array([math.cos(a), math.sin(a), 0.0])
        wires.append(np.array([(1.0 + gap) * u, 1.5 * u]))
        npe.append([3])
    inp = inputs(wires, npe)
    assert rs._read(inp, rs.TOL_REL).n_sectors == 4
    with pytest.raises(rs.RotationalSymmetryRefused, match="connectivity"):
        rs._idealised(inp, rs._read(inp, rs.TOL_REL))
    smap = rs._rotation_map(inp, rs.TOL_REL)
    assert smap == rs._read(inp, rs.EXACT_REL, diagnose=False)
    assert smap.n_sectors == 2 and smap.symmetric is None
