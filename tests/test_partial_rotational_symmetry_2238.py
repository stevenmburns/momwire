"""momwire#2238: `partial_rotational_symmetry`, the user-facing switch for
the mirror groups and the sub-structure split.

On, the sector route reads a deck three ways -- N rotated sectors (the
harmonic route of `rotational_symmetry`), its group of rotations and
vertical mirrors, and the split of a C_N part R from the rest T -- and takes
the reading whose fill is smallest, a tie to the harmonic reading, then the
split, then the mirror group (`_rotational_symmetry.select`). The setting rides on each solver
(`_rotational_readings`), never on the module switches, so one solver's
reading cannot leak into another's, and the sector-map cache keys it.

Held here:

- off (the default), every deck reads as before: `rotational_symmetry`
  alone takes no mirror and no split, bit for bit;
- on, every served reading equals the dense solve of the same deck, over
  every ground the route serves, buried included, with the route counters
  read across both sides;
- the selection rule, the keyword's insistence and the variable's decline;
- the decks the rotation reading refuses in the older test files
  (1338, 0_100_1, 1912, 1929, 2111) stay refused with the switch off
  (those files pin that) and are served with it on, equal to dense;
- a mast thicker than its radials (the case the split refuses, because it
  reads Z(R, T) through reciprocity, which mixed radii break) is served by
  the mirror group, equal to dense;
- the printout's served note names the reading.

Every deck is invented.
"""

from __future__ import annotations

import math
import threading
import warnings

import numpy as np
import pytest
from test_rotational_sinusoidal_1912 import build as build_sin
from test_rotational_sinusoidal_1912 import cage, screen
from test_rotational_symmetry_dropin_1338 import _arm
from test_rotational_tolerance_0_100_1 import full, radial_deck, typed
from test_rotational_wire_names_2111 import sleeve_deck
from test_sector_map_once_1929 import DECK as DECK_1929
from test_substructure_split_2238 import counterpoise, field, headed
from test_symmetry_ground_2238 import deck as ground_deck

from momwire import BSplineSolver, SinusoidalSolver
from momwire import _features as F
from momwire import _fill_report
from momwire import _mirror_symmetry as ms
from momwire import _rotational_symmetry as rs
from momwire import _served
from momwire import _substructure as ss
from momwire.deck import build_solver, parse
from momwire.dropin.nec5 import _shell

pytestmark = pytest.mark.reach(1)

NAME = "partial_rotational_symmetry"
ENV = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
WL = 4.0
# The sector route's bars against dense (momwire#1029, #2238 step 3).
Z_TOL = 1e-9
C_TOL = 1e-8


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ms, "MIRRORS", "off")
    monkeypatch.setattr(ss, "SUBSTRUCTURE", "off")
    rs._SECTOR_MAP_CACHE.clear()
    yield
    rs._SECTOR_MAP_CACHE.clear()


def runs():
    return ms.RUNS["bs2"] + ms.RUNS["sinusoidal"] + ss.RUNS["bs2"]


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def free(d, **extra):
    """`BSplineSolver` keywords for a `(wires, npe, feeds)` deck in free
    space at `WL`."""
    wires, npe, feeds = d
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=WL,
        wire_radius=0.002,
        degree=2,
        **extra,
    )


def make(kw, cls=BSplineSolver, **flags):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**kw, **flags)


def dense(kw, cls=BSplineSolver):
    d = make(kw, cls, rotational_symmetry=False, partial_rotational_symmetry=False)
    assert d._rotational_map is None
    before = runs()
    z, c = d.compute_impedance()
    p = d.compute_port_solution()
    assert runs() == before, "the dense solve went through a route"
    return z, c, p


def served(kw, cls=BSplineSolver, **flags):
    """The solver under the switch, its answers, and the reading it took;
    the route counter proves a mirror or split solve ran (the harmonic route
    is proven by its map)."""
    s = make(kw, cls, partial_rotational_symmetry=True, **flags)
    smap = s._rotational_map
    assert smap is not None, "the switch did not take the route"
    reading = (
        "mirror"
        if smap.group is not None
        else "split"
        if smap.split is not None
        else "harmonic"
    )
    before = runs()
    z, c = s.compute_impedance()
    p = s.compute_port_solution()
    assert runs() == before + (0 if reading == "harmonic" else 2)
    return s, reading, z, c, p


def assert_matches(kw, cls=BSplineSolver):
    zd, cd, pd = dense(kw, cls)
    s, reading, z, c, p = served(kw, cls)
    assert rel(z, zd) <= Z_TOL
    assert rel(c, cd) <= C_TOL
    assert rel(p.y, pd.y) <= Z_TOL
    assert rel(p.coeffs, pd.coeffs) <= C_TOL
    return s, reading


# ----------------------------------------------------------------------
# The registry
# ----------------------------------------------------------------------


def test_the_registry_entry():
    f = F.FEATURES[NAME]
    assert (f.kind, f.reach, f.env, f.kwarg) == ("python", 1, ENV, NAME)
    assert f.default is False and f.pragma is False
    assert f.drift <= F.DEFAULT_DRIFT_MAX
    assert f.label and f.summary
    assert set(f.solvers) == {"bspline", "razor", "sinusoidal"}
    assert not F.enabled(NAME, None, solver="bspline")


# ----------------------------------------------------------------------
# Off: today's route, bit for bit
# ----------------------------------------------------------------------


def test_off_the_headed_deck_is_refused_as_today():
    kw = free(headed(8))
    with pytest.raises(rs.RotationalSymmetryRefused) as a:
        make(kw, rotational_symmetry=True)
    rs._SECTOR_MAP_CACHE.clear()
    with pytest.raises(rs.RotationalSymmetryRefused) as b:
        make(kw, rotational_symmetry=True, partial_rotational_symmetry=False)
    assert str(a.value) == str(b.value)
    assert "sub-structure" not in str(a.value) and "mirror" not in str(a.value)


@pytest.mark.parametrize("partial", [None, False])
def test_off_rotational_symmetry_alone_is_todays_route_bit_for_bit(partial):
    kw = free(field(8))
    base = make(kw, rotational_symmetry=True)
    z0, c0 = base.compute_impedance()
    s = make(kw, rotational_symmetry=True, partial_rotational_symmetry=partial)
    assert s._rotational_readings is None
    assert s.partial_rotational_symmetry is False
    assert s._rotational_map == base._rotational_map
    assert s._rotational_map.group is None and s._rotational_map.split is None
    z1, c1 = s.compute_impedance()
    assert np.asarray(z0).tobytes() == np.asarray(z1).tobytes()
    assert c0.tobytes() == c1.tobytes()


# ----------------------------------------------------------------------
# On: every served reading equals dense
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("shape", ["headed", "counterpoise"])
def test_free_space_matches_dense(shape, n):
    d = {"headed": headed, "counterpoise": counterpoise}[shape](n)
    _s, reading = assert_matches(free(d))
    assert reading == "split"


@pytest.mark.parametrize("ground", ["pec", "refl-coef", "sommerfeld", "buried"])
@pytest.mark.parametrize("feedline", [False, True])
def test_over_and_under_ground_matches_dense(ground, feedline):
    s, reading = assert_matches(ground_deck(ground, feedline=feedline))
    assert reading == "split"
    assert s.rotational_symmetry_stats["transpose_spread"] <= 1e-12


@pytest.mark.parametrize("ground", ["refl-coef", "sommerfeld"])
def test_the_sinusoidal_family_takes_the_mirror_group(ground):
    """The split is bs2's alone; the point-matched family reads the headed
    deck through its mirror group."""
    kw = ground_deck(ground)
    kw.pop("degree")
    _s, reading = assert_matches(kw, SinusoidalSolver)
    assert reading == "mirror"


@pytest.mark.parametrize("ground", ["sommerfeld", "buried"])
def test_a_mast_thicker_than_its_radials_is_served_by_the_mirror_group(ground):
    """momwire#2238 Part A, invented: the split reads Z(R, T) as Z(T, R)^T,
    and a mast of another radius breaks that symmetry, so the split refuses
    and the deck's C2v group serves it, exactly."""
    kw = ground_deck(ground)
    nw = len(kw["wires"])
    head = {0, nw - 3, nw - 2, nw - 1}
    kw["wire_radius"] = [0.003 if w in head else 0.002 for w in range(nw)]
    with pytest.raises(rs.RotationalSymmetryRefused, match="one radius"):
        ss.read(rs._SectorInputs(make(kw, rotational_symmetry=False)), rs.TOL_REL)
    s, reading = assert_matches(kw)
    assert reading == "mirror" and s._rotational_map.group.name == "C2v"


def test_a_radial_moved_1_mm_gets_the_moved_decks_answer():
    """The adversarial probe: one radial 1 mm long. Whatever reading serves
    it, the answer is that deck's own dense one."""
    kw = ground_deck("buried", longer=1e-3)
    s, _reading = assert_matches(kw)
    smap = s._rotational_map
    assert smap.group is None or smap.group.name == "Cs"


@pytest.mark.parametrize("tilt", [0.0, 30.0])
def test_a_mirror_the_ground_does_not_share_is_refused(tilt):
    """Three wires from one node, symmetric only in a horizontal (or tilted)
    plane: no reading uses an element the ground does not share."""
    t = math.radians(tilt)
    c, sn = math.cos(t), math.sin(t)

    def rot(p):
        x, y, z = p
        return (x * c + z * sn, y, -x * sn + z * c + 1.5)

    node = rot((0.0, 0.0, 0.0))
    wires = [
        np.array([node, rot((1.0, 0.0, 0.3))]),
        np.array([node, rot((1.0, 0.0, -0.3))]),
        np.array([node, rot((-0.7, 0.4, 0.0))]),
    ]
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=[[6], [6], [5]],
        feeds=[(2, 0.2, 1 + 0j)],
        wavelength=WL,
        wire_radius=0.002,
        degree=2,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )
    with pytest.raises(rs.RotationalSymmetryRefused):
        make(kw, partial_rotational_symmetry=True)


# ----------------------------------------------------------------------
# The selection rule
# ----------------------------------------------------------------------


def _readings(kw, cls=BSplineSolver):
    inputs = rs._SectorInputs(make(kw, cls, rotational_symmetry=False))
    out = {}
    for name, read in (
        ("harmonic", rs._rotation_map),
        ("mirror", ms.read),
        ("split", ss.read),
    ):
        try:
            smap = read(inputs, rs.TOL_REL)
        except rs.RotationalSymmetryRefused:
            continue
        if smap is not None:
            out[name] = rs.fill_segments(inputs, smap)
    return out


@pytest.mark.parametrize(
    ("d", "radius", "want", "fills"),
    [
        # the head in T: R/N + T beats C2v's representatives
        (headed(8), None, "split", {"mirror", "split"}),
        # a plain screen: every reading fills sector 0 and the mast; the tie
        # goes to the harmonic reading, today's route
        (field(8), None, "harmonic", {"harmonic", "mirror", "split"}),
        # the same screen with a thicker mast: no split, and the tie between
        # the other two goes to the harmonic reading
        (field(8), 0.003, "harmonic", {"harmonic", "mirror"}),
    ],
)
def test_the_smallest_fill_is_taken_a_tie_to_the_harmonic_reading(
    d, radius, want, fills
):
    kw = free(d)
    if radius is not None:
        kw["wire_radius"] = [radius] + [0.002] * (len(d[0]) - 1)
    found = _readings(kw)
    assert set(found) == fills
    s = make(kw, partial_rotational_symmetry=True)
    smap = s._rotational_map
    took = (
        "mirror"
        if smap.group is not None
        else "split"
        if smap.split is not None
        else "harmonic"
    )
    assert took == want
    assert found[took] == min(found.values())
    pairs = s.fill_report()["sector"]
    assert pairs["n_sectors"] == smap.n_sectors


# ----------------------------------------------------------------------
# Per solver: the keyword, the variable, the cache, threads
# ----------------------------------------------------------------------


def test_the_keyword_insists_even_with_rotational_symmetry_false():
    kw = free(headed(8))
    s = make(kw, rotational_symmetry=False, partial_rotational_symmetry=True)
    assert s._rotational_map.split is not None


def _lopsided():
    """A mast and two arms of different lengths and azimuths: no reading."""
    wires = [
        np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]),
        np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]),
        np.array([(0.0, 0.0, 0.0), (-0.3, 1.2, 0.0)]),
    ]
    return free((wires, [[6], [6], [7]], [(0, 0.05, 1 + 0j)]))


def test_the_keyword_refuses_a_deck_no_reading_serves():
    with pytest.raises(rs.RotationalSymmetryRefused):
        make(_lopsided(), partial_rotational_symmetry=True)


def test_the_variable_tries_and_declines_naming_itself(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    with pytest.warns(rs.RotationalSymmetryDeclined, match=f"^{ENV}: solved densely"):
        s = BSplineSolver(**_lopsided())
    assert s._rotational_map is None and s.rotational_symmetry is False
    assert s.rotational_symmetry_declined.startswith("rotational symmetry: ")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(**free(headed(8)))
    assert s._rotational_map.split is not None


def test_a_request_can_say_no_to_the_variable(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    kw = free(headed(8))
    off = make(kw, partial_rotational_symmetry=False)
    assert off._rotational_map is None and off._rotational_readings is None
    assert make(kw, rotational_symmetry=False)._rotational_map is None
    # rotational_symmetry=True with the partial keyword off is today's route
    with pytest.raises(rs.RotationalSymmetryRefused):
        make(kw, rotational_symmetry=True, partial_rotational_symmetry=False)


def test_a_cached_map_never_serves_the_other_setting():
    kw = free(headed(8))
    on = make(kw, partial_rotational_symmetry=True)
    assert on._rotational_map.split is not None
    with pytest.raises(rs.RotationalSymmetryRefused):
        make(kw, rotational_symmetry=True)
    again = make(kw, partial_rotational_symmetry=True)
    assert again._rotational_map is on._rotational_map
    # and the module switches still steer only the solvers without it
    ss.SUBSTRUCTURE = "fallback"
    try:
        rs._SECTOR_MAP_CACHE.clear()
        assert make(kw, rotational_symmetry=True)._rotational_map.split is not None
        assert make(kw, partial_rotational_symmetry=True)._rotational_map.split
    finally:
        ss.SUBSTRUCTURE = "off"


def test_threads_each_get_their_own_setting():
    kw = free(headed(8))
    out, errors = [], []

    def work(partial):
        try:
            for _ in range(5):
                if partial:
                    s = make(kw, partial_rotational_symmetry=True)
                    out.append(("on", s._rotational_map.split is not None))
                else:
                    try:
                        make(kw, rotational_symmetry=True)
                        out.append(("off", False))
                    except rs.RotationalSymmetryRefused:
                        out.append(("off", True))
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i % 2 == 0,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(out) == 30 and all(ok for _k, ok in out)


# ----------------------------------------------------------------------
# The older files' refusals: pinned there with the switch off, served here
# ----------------------------------------------------------------------


def _deck_y(text, monkeypatch, *, on, basis="bs2"):
    """A deck's port admittance through the deck importer, the variable on
    or off, and whether the route took it."""
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside (`BSplineSolver._feed_break_engages_exact_kernel`); the
    # route's own machinery is pinned here on the flag-off basis
    # (tests/test_feed_break_routes_2407.py holds the step aside).
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    if on:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    rs._SECTOR_MAP_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = build_solver(parse(text, dialect="nec2"), basis=basis).solver
        return np.asarray(s.compute_port_solution().y), s._rotational_map is not None


@pytest.mark.parametrize(
    ("text", "basis"),
    [
        # test_rotational_tolerance_0_100_1's radial moved 1.5e-5 of the
        # extent, written at full precision: radial 3 joins T
        (radial_deck(full, bump=1.5e-5), "bs2"),
        # test_sector_map_once_1929: one radial a millimetre longer
        (DECK_1929.replace("0 -0.45 -0.15", "0 -0.451 -0.15"), "sinusoidal"),
        # test_rotational_wire_names_2111: a load on one sleeve
        (sleeve_deck(loads=(8,)), "bs2"),
        (sleeve_deck(loads=(8,)), "sinusoidal"),
    ],
)
def test_declined_decks_are_served_equal_to_dense(monkeypatch, text, basis):
    y_off, mapped_off = _deck_y(text, monkeypatch, on=False, basis=basis)
    y_on, mapped_on = _deck_y(text, monkeypatch, on=True, basis=basis)
    assert not mapped_off and mapped_on
    assert rel(y_on, y_off) <= Z_TOL


def test_a_hand_typed_screen_moved_1e_5_stays_declined(monkeypatch):
    """The same move at seven digits: the screen meets its copies only at
    the loose bar, which the mirror and split readings do not idealise."""
    y_off, _m = _deck_y(radial_deck(typed, bump=1.5e-5), monkeypatch, on=False)
    y_on, mapped_on = _deck_y(radial_deck(typed, bump=1.5e-5), monkeypatch, on=True)
    assert not mapped_on
    assert y_on.tobytes() == y_off.tobytes()


def test_one_arm_is_refused_in_the_rotation_readings_words(monkeypatch):
    """test_rotational_symmetry_dropin_1338's single arm has nothing to
    split and no group to use: the keyword refuses and the variable
    declines, both in the rotation reading's words."""
    kw = _arm(feeds=[(0, 0.5, 1 + 0j)], wavelength=40.0)
    with pytest.raises(rs.RotationalSymmetryRefused, match="N >= 2 sectors"):
        make(kw, partial_rotational_symmetry=True)
    monkeypatch.setenv(ENV, "1")
    with pytest.warns(rs.RotationalSymmetryDeclined, match="N >= 2 sectors"):
        s = BSplineSolver(**kw)
    assert s._rotational_map is None


def test_one_longer_radial_on_the_point_matched_screen_is_served():
    """test_rotational_sinusoidal_1912's second refusal: one radial longer.
    The mirror through it serves the deck."""
    w, npe, feeds = screen()
    w[2] = np.array([(0.0, 0.0, 0.3), (0.0, 0.55, 0.3)])
    with pytest.raises(rs.RotationalSymmetryRefused):
        build_sin(w, npe, feeds)
    rs._SECTOR_MAP_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        on = build_sin(w, npe, feeds, rot=None, partial_rotational_symmetry=True)
        off = build_sin(w, npe, feeds, rot=False)
    assert on._rotational_map.group is not None
    before = runs()
    z, c = on.compute_impedance()
    assert runs() == before + 1
    zd, cd = off.compute_impedance()
    assert rel(z, zd) <= Z_TOL and rel(c, cd) <= C_TOL


def test_a_lone_off_axis_port_on_the_cage_is_served():
    """test_rotational_sinusoidal_1912's refusal: a port on one cage
    vertical. The mirror group's irreps take an off-axis port."""
    w, npe = cage()
    with pytest.raises(rs.RotationalSymmetryRefused, match="rotated images"):
        build_sin(w, npe, [(2, 0.2, 1 + 0j)])
    rs._SECTOR_MAP_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        on = build_sin(
            w, npe, [(2, 0.2, 1 + 0j)], rot=None, partial_rotational_symmetry=True
        )
        off = build_sin(w, npe, [(2, 0.2, 1 + 0j)], rot=False)
    assert on._rotational_map is not None
    before = runs()
    y = on.compute_port_solution().y
    assert runs() == before + 1
    assert rel(y, off.compute_port_solution().y) <= Z_TOL


# ----------------------------------------------------------------------
# What the printout and the fill report say
# ----------------------------------------------------------------------


def test_the_fill_report_names_the_split():
    s = make(free(headed(8)), partial_rotational_symmetry=True)
    s.compute_impedance()
    sector = s.fill_report()["sector"]
    assert sector["split"] == {
        "r_segs": s._rotational_map.split.r_segs,
        "t_segs": s._rotational_map.split.t_segs,
    }
    assert "split" not in _fill_report.refused_report("x")["sector"]


def test_the_note_names_the_reading_once():
    kw = free(headed(8))
    with _served.scope():
        make(kw, partial_rotational_symmetry=True).compute_impedance()
        both = _served.notes(["rotational_symmetry", NAME])
    assert both == [f"{_served.PREFIX}{NAME} used (split, 8 sectors)"]
    with _served.scope():
        make(free(field(8)), rotational_symmetry=True).compute_impedance()
        alone = _served.notes(["rotational_symmetry"])
    assert alone == [f"{_served.PREFIX}rotational_symmetry used (8 sectors)"]


def test_line_2_names_the_switch_and_the_note_says_what_served(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    out = _shell.render(sleeve_deck(loads=(8,)), basis="bs2", dialect="nec5")
    lines = out.split("\n")
    # tried, never served: line 2 names the switch (cut to the line's width)
    assert f"+{NAME}" in lines[1]
    notes = [ln for ln in lines[2:6] if ln.startswith(_served.PREFIX)]
    assert len(notes) == 1 and notes[0].startswith(f"{_served.PREFIX}{NAME} used")
    assert notes[0].endswith("sectors)")
