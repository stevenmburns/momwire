"""momwire#2407: the sector routes serve the exact ring kernel.

The rotational sector routes (the harmonic reading, the mirror group, the
split) fill restricted observer rows. The exact ring kernel's correction
(`BSplineSolver._add_exact_kernel_correction`) is a sum over each coaxial
group's pairs of a term that depends on the pair's geometry along its line
alone, so it can be put on any set of observer rows: its `restrict` cuts each
group window to the requested segments and assembles at the restriction's
rows. Congruent sectors take congruent corrections, so the harmonic algebra
the restricted fill stands on is kept, and the route answers what the dense
solve with the kernel answers, to rounding.

Before, the route refused `exact_kernel=True`, resolved "auto" False (so a
deck whose short segments engage "auto" answered off the dense solve, 3e-2
on deck C below), and a `feed_break` break that engages "auto" stepped the
deck aside to the dense solve.

What this file holds:

* the restricted rows ARE the dense rows with the kernel on, compact and
  square, above ground and buried, the C++ and the numpy assembler;
* sector against dense, kernel on, at `SECTOR_VS_DENSE` on three decks: a
  buried screen whose buried break engages "auto" (feed_break on), an
  elevated ground plane whose break is under 20 radii (feed_break on), and
  a fat-mast ground plane whose short segments engage it (feed_break off);
* the mirror group and the split, `exact_kernel=True`, at the partial
  route's own bars.

The decks are invented.
"""

import math
import warnings

import numpy as np
import pytest

import momwire.bspline as bspline
from momwire import BSplineSolver
from momwire import _features as F
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs
from momwire import _substructure as ss

C0 = 299792458.0
F_HZ = 14e6
# The sector route against dense, max |dY| / max |Y|, as
# tests/test_feed_break_routes_2407.py holds it (measured here: 2e-15 to
# 2.3e-13 with the kernel on, Rocketlake avx2).
SECTOR_VS_DENSE = 1e-11
# A restricted row against the dense row, max |dZ| / max |Z|: the same
# addends, the dedup caches' class representatives aside.
ROWS_VS_DENSE = 1e-13


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


def _eps(er, sigma):
    return complex(er, -sigma / (2 * math.pi * F_HZ * 8.854187817e-12))


def buried_screen(n_rad=8, **kw):
    """`n_rad` buried radials (6 m, 0.15 m deep) on a buried riser of three
    5 cm segments fed at its centre (8.3 radii, so no segment is short; the
    break is buried, so "auto" asks it), a 10 m mast above, a = 6 mm."""
    depth = 0.15
    wires = []
    for i in range(n_rad):
        th = 2 * math.pi * i / n_rad
        tip = (6.0 * math.cos(th), 6.0 * math.sin(th), -depth)
        wires.append(np.array([(0.0, 0.0, -depth), tip]))
    wires.append(np.array([(0.0, 0.0, -depth), (0.0, 0.0, 0.0)]))
    wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)]))
    r = n_rad
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[12]] * n_rad + [[3], [20]],
        wavelength=C0 / F_HZ,
        wire_radius=0.006,
        junctions=[
            [(i, "start") for i in range(n_rad)] + [(r, "start")],
            [(r, "end"), (r + 1, "start")],
        ],
        feeds=[(r, depth / 2, 1 + 0j)],
        ground_z=0.0,
        ground_eps=_eps(13.0, 0.005),
        ground_model="sommerfeld",
        **kw,
    )


def ground_plane(a, feed_arc, ground, **kw):
    """A 5 m mast at 1 m over eight 5 m radials, the mast at 40 segments."""
    wires = [np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 6.0)])]
    for i in range(8):
        t = 2 * math.pi * i / 8
        wires.append(
            np.array([(0.0, 0.0, 1.0), (5 * math.cos(t), 5 * math.sin(t), 1.0)])
        )
    out = dict(
        wires=wires,
        n_per_edge_per_wire=[[40]] + [[20]] * 8,
        wire_radius=a,
        wavelength=C0 / F_HZ,
        junctions=[[(0, "start")] + [(i + 1, "start") for i in range(8)]],
        feeds=[(0, feed_arc, 1 + 0j)],
        **kw,
    )
    if ground:
        out.update(
            ground_z=0.0, ground_eps=_eps(13.0, 0.005), ground_model="sommerfeld"
        )
    return out


DECKS = {
    # the buried break engages "auto"
    "buried break": lambda **kw: buried_screen(feed_break=True, **kw),
    # a = 5 mm, the fed segment's halves 12.5 radii: under 20, so asked
    "short break": lambda **kw: ground_plane(
        0.005, 0.3125, True, feed_break=True, **kw
    ),
    # a = 50 mm at 0.125 m segments, 2.5 radii; fed on a knot, no break
    "short segments": lambda **kw: ground_plane(
        0.05, 0.25, False, feed_break=False, **kw
    ),
}


def _solver(kw, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", rs.RotationalSymmetryDeclined)
        return BSplineSolver(**kw, **more)


def _y(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(s.compute_y_matrix())


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("ek", ["auto", True])
@pytest.mark.parametrize("deck", list(DECKS))
def test_the_sector_route_answers_the_dense_kernel(deck, ek):
    dense = _solver(DECKS[deck](exact_kernel=ek))
    assert dense.exact_kernel is True
    s = _solver(DECKS[deck](exact_kernel=ek), rotational_symmetry=True)
    assert s._rotational_map is not None
    assert s.rotational_symmetry_declined is None
    assert s.exact_kernel is True
    assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE
    if ek == "auto" and deck != "short segments":
        # the break is what engages it
        off = _solver(DECKS[deck](exact_kernel=ek) | {"feed_break": False})
        assert off.exact_kernel is False


def _rows_and_dense(kw, compact):
    s = _solver(kw, rotational_symmetry=True)
    geom = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(geom)
    rows = rs.observer_rows(s, geom)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = s._compute_Z_operator(geom, supp, polys, rows=rows, compact=compact)
        Z = s._compute_Z_operator(geom, supp, polys)
    return s, out, Z


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("deck", ["buried break", "short break"])
def test_the_restricted_rows_are_the_dense_rows(deck, compact):
    s, out, Z = _rows_and_dense(DECKS[deck](exact_kernel=True), compact)
    assert s.exact_kernel is True
    if compact:
        Zr, R = out
        assert _rel(Zr, Z[R]) <= ROWS_VS_DENSE
    else:
        held = np.flatnonzero(np.any(out != 0, axis=1))
        assert held.size and _rel(out[held], Z[held]) <= ROWS_VS_DENSE
        # and the kernel moved them: the rows are not the kernel-free ones
    off = _rows_and_dense(DECKS[deck](exact_kernel=False), compact)[1]
    on_rows = out[0] if compact else out
    off_rows = off[0] if compact else off
    assert _rel(on_rows, off_rows) > 1e-6


@pytest.mark.parametrize("accel", [True, False])
def test_the_numpy_assembler_takes_the_restriction(monkeypatch, accel):
    """The correction alone, on a zero Z: restricted (compact) against the
    unrestricted correction's rows, through the C++ windowed assembler and
    its numpy twin."""
    s = _solver(DECKS["short break"](exact_kernel=True), rotational_symmetry=True)
    geom = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(geom)
    rows = rs.observer_rows(s, geom)
    restrict = bspline._ObserverRows(
        rows, supp, polys, geom["n_segs_total"], compact=True
    )
    if not accel:
        monkeypatch.setattr(bspline, "_HAVE_BSPLINE_WINDOWED_ASSEMBLE_ACCEL", False)
    n = supp.shape[0]
    full = np.zeros((n, n), dtype=np.complex128, order="F")
    s._add_exact_kernel_correction(full, geom, supp, polys, s.k)
    part = np.zeros((restrict.basis_rows.size, n), dtype=np.complex128)
    s._add_exact_kernel_correction(part, geom, supp, polys, s.k, restrict=restrict)
    assert np.max(np.abs(full[restrict.basis_rows])) > 0
    assert _rel(part, full[restrict.basis_rows]) <= ROWS_VS_DENSE


# -- the mirror group and the split ------------------------------------------


@pytest.fixture
def readings(monkeypatch):
    monkeypatch.setattr(ms, "MIRRORS", "off")
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "off")


def _headed(ground, thick_mast=False):
    from test_symmetry_ground_2238 import deck

    kw = deck(ground)
    if thick_mast:
        nw = len(kw["wires"])
        head = {0, nw - 3, nw - 2, nw - 1}
        kw["wire_radius"] = [0.003 if w in head else 0.002 for w in range(nw)]
    return kw


@pytest.mark.parametrize(
    ("ground", "thick", "reading"),
    [
        ("sommerfeld", False, "split"),
        ("buried", False, "split"),
        ("sommerfeld", True, "mirror"),
        ("buried", True, "mirror"),
    ],
)
@pytest.mark.parametrize("bend", [False, True])
def test_the_partial_readings_answer_the_dense_kernel(
    readings, ground, thick, reading, bend
):
    # `bend_exact_kernel` on too: its correction is reciprocal (momwire#2503),
    # so the block the split reads by transpose is the filled one.
    kw = dict(_headed(ground, thick), bend_exact_kernel=bend)
    dense = _solver(kw, exact_kernel=True)
    s = _solver(kw, exact_kernel=True, partial_rotational_symmetry=True)
    smap = s._rotational_map
    assert smap is not None and s.exact_kernel is True
    got = "mirror" if smap.group is not None else "split" if smap.split else None
    assert got == reading
    # the partial route's own bars (tests/test_partial_rotational_symmetry_2238.py)
    assert _rel(_y(s), _y(dense)) <= 1e-9
    if ground == "sommerfeld":
        assert (s.bend_exact_kernel_pairs > 0) is bend
    if reading == "split":
        assert s.rotational_symmetry_stats["transpose_spread"] <= 1e-12
    off = _solver(kw, exact_kernel=False, partial_rotational_symmetry=True)
    assert _rel(_y(off), _y(s)) > 1e-9  # the kernel reached the route
