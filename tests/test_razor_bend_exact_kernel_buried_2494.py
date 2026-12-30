"""momwire#2494 on buried wires: razor2p's `bend_exact_kernel` in each
medium's own fill, the #2498 follow-up.

The coaxial exact kernel corrects each medium's own fill of a buried deck
(momwire#1619 above, #2498 below), so the bend correction runs there too,
with that fill's constants: the below fill at Re(k_m), the charge term under
eps_m, the base on the reduced kernel the below fill uses; a crossing
tent's knot observer keeps the fill's kernel (`chop`). A pair spanning the
interface lies in no medium's own fill and keeps the fill's kernel, named
and warned for where it is fat.

The twin. NEC-5 (licensed, run as a black box; printed output only) on
invented decks (tests/data/razor_bend_exact_kernel_buried_2494/), a = 1 cm
at 50 MHz, 0.3 m deep, soil eps_r 5 and 13, sigma 5 mS/m, |dZin|/|Zin|
off -> on, Rocketlake, 2026-12-26:

  circular loop R 0.25 m, N 36/108/324 (h/a 4.4 .. 0.48)
    eps_r 5:  .586/1.454/1.464 % -> .044/.031/.033 %
    eps_r 13: .551/.849/1.139 % -> .380/.368/.357 %
  square loop 0.4 m, 5/15/45/135 per side (h/a 8 .. 0.30)
    eps_r 5:  .070/.037/.104/.043 % -> .070/.046/.130/.104 %
    eps_r 13: .381/.319/.296/.306 % -> .381/.310/.289/.269 %
  V (arms 120 degrees apart), eps_r 5 / 13: no worse at any rung
    (worst on .024 % / .368 %)
  L (90 degrees), eps_r 5 / 13: moves by .01 % or less, either way
    (the free-space L moves the same way: .001 -> .016 % at N 135)
  inverted L over a detached buried loop (both media corrected):
    closer at N 15/45, .000/.002 -> .011 % at N 135

The eps_r 13 floor (~0.3 %) is on the straight-armed decks with the feature
off as well; it is not a bend effect. A dense bend is what the feature is
for, and there it holds the twin; a single corner moves Zin by under 0.1 %,
either way (`test_a_corner_moves_zin_by_under_0p05_percent`).

Re-scored 2026-12-30 against the patched NEC-5 build (the #2523 fix): all
seven references above read the same to the printed digit. The eps_r 5
square loop's rung N 405 (h/a 0.10): off .036 %, on .095 %, so the corner's
.06 % is a converged difference, not a same-mesh one. It is the base
kernel's: buried wires keep the reduced kernel (`extended_kernel` is above
ground only, momwire#1614), and razor2p on the reduced kernel does the same
in free space (the loop at 50 sqrt(5) MHz: off .014 %, on .140 % at N 405,
where on the extended kernel it is .273 % -> .084 %). At eps_r 1 the buried
route is the free-space reduced-kernel route to the printed digit, on and
off, so the medium fill itself adds nothing. On a once-bent wire in the
eps_r 5 soil (two 0.4 m arms, N 135 each) the bend angle decides the sign:
up to 60 degrees of deflection on is closer, from 90 degrees off is.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _bend_exact_kernel as B
from momwire import razor as _razor
from momwire.dropin.nec5._shell import render
from momwire.razor import BendExactKernelDeclined, RazorSolver

pytestmark = pytest.mark.reach(1)

ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
DATA = Path(__file__).resolve().parent / "data" / "razor_bend_exact_kernel_buried_2494"
# 2498's twin bar at each mesh.
TWIN = 5e-3


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _refs():
    out = {}
    for line in (DATA / "nec5_ref.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, re_, im_ = line.split()
        out[name] = complex(float(re_), float(im_))
    return out


REFS = _refs()


def _zin(printout):
    lines = printout.splitlines()
    i = next(j for j, s in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in s)
    for s in lines[i + 1 :]:
        p = s.split()
        if len(p) >= 11 and p[0].isdigit():
            return complex(float(p[-5]), float(p[-4]))
    raise AssertionError("no input impedance row")


def _render(name, on, monkeypatch):
    monkeypatch.setenv(ENV, "1" if on else "0")
    B.clear_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = _zin(render((DATA / f"{name}.nec").read_text(), basis="razor2p"))
    return z, dict(B.STATS)


def _err(z, name):
    return abs(z - REFS[name]) / abs(REFS[name])


# -- the twin -------------------------------------------------------------------------

DENSE = ["circ_e5_n36", "circ_e5_n108", "circ_e13_n36", "circ_e13_n108"]


@pytest.mark.parametrize("name", DENSE)
def test_a_buried_circular_loop_twins_nec5_with_it_on(name, monkeypatch):
    """Every segment a bend: on, within TWIN of NEC-5 and at most 0.7 of the
    off route's distance (measured .03-.38 % against .55-1.45 %)."""
    z_off, st_off = _render(name, False, monkeypatch)
    z_on, st_on = _render(name, True, monkeypatch)
    assert st_off["pairs"] == 0
    assert st_on["corrections"] == 1 and st_on["pairs"] > 0
    e_off, e_on = _err(z_off, name), _err(z_on, name)
    assert e_on <= TWIN, (name, z_on, REFS[name])
    assert e_on <= 0.7 * e_off, (name, e_on, e_off)


CORNERS = ["loop_e5_n45", "loop_e13_n45", "V_e5_n45"]


@pytest.mark.parametrize("name", CORNERS)
def test_a_corner_moves_zin_by_under_0p05_percent(name, monkeypatch):
    """A polygon's few corners: the distance to NEC-5 moves by under 0.05 %
    of |Z|, either way (measured: the eps_r 5 square loop .104 -> .130 %,
    the others closer)."""
    z_off, _ = _render(name, False, monkeypatch)
    z_on, st = _render(name, True, monkeypatch)
    assert st["pairs"] > 0 and z_on != z_off
    assert abs(_err(z_on, name) - _err(z_off, name)) < 5e-4


# -- the solver -----------------------------------------------------------------------


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _solver(**kw):
    base = dict(
        wire_radius=0.01,
        wavelength=4.0,
        ground_z=0.0,
        ground_eps=(13.0, 5e-3),
        ground_model="sommerfeld",
        nec5_quadrature=True,
        exact_kernel=True,
    )
    base.update(kw)
    return _quiet(lambda: RazorSolver(**base))


def _zin_of(s):
    return _quiet(lambda: complex(np.ravel(s.compute_impedance()[0])[0]))


# An inverted L clear of the plane over a detached buried radial with a bend.
DETACHED = dict(
    wires=[
        [(0.0, 0.0, 0.02), (0.0, 0.0, 0.5), (0.3, 0.0, 0.5)],
        [(0.0, 0.0, -0.1), (0.4, 0.0, -0.1), (0.4, 0.3, -0.1)],
    ],
    n_per_edge_per_wire=[[24, 15], [40, 30]],
    feeds=[(0, 0.1, 1 + 0j)],
)
# A crossing: the vertical meets a buried L at a knot in the plane, so the
# pair across that knot spans the interface.
CROSSING = dict(
    wires=[
        [(0.0, 0.0, 0.4), (0.0, 0.0, 0.0)],
        [(0.0, 0.0, 0.0), (0.3, 0.0, -0.05), (0.3, 0.3, -0.05)],
    ],
    n_per_edge_per_wire=[[40], [30, 30]],
    feeds=[(0, 0.2, 1 + 0j)],
)


def test_the_below_fill_takes_the_correction(monkeypatch):
    """The disabled-path probe: on a detached deck bent in both media the
    correction runs once per medium's own fill and moves Z; silently, since
    nothing is declined."""
    monkeypatch.setattr(_razor, "_RAZOR_CXX", False)
    B.clear_stats()
    on = _solver(**DETACHED, bend_exact_kernel=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BendExactKernelDeclined)
        z_on = _zin_of(on)
    assert B.STATS["corrections"] == 2
    assert on.bend_exact_kernel_pairs == B.STATS["pairs"] > 0
    assert on.bend_exact_kernel_declined is None
    z_off = _zin_of(_solver(**DETACHED, bend_exact_kernel=False))
    assert z_on != z_off


def test_the_cxx_front_route_declines_a_bent_buried_deck_to_python(monkeypatch):
    """The core has no bent-pair correction: on, the front route names it and
    the Python fill serves it; off, the core keeps the deck."""
    monkeypatch.setattr(_razor, "_RAZOR_CXX", True)
    on = _solver(**DETACHED, bend_exact_kernel=True)
    off = _solver(**DETACHED, bend_exact_kernel=False)
    assert on._cxx_front_refusal() == "bend-exact-kernel"
    assert off._cxx_front_refusal() != "bend-exact-kernel"
    z_cx = _zin_of(on)
    monkeypatch.setattr(_razor, "_RAZOR_CXX", False)
    assert _zin_of(_solver(**DETACHED, bend_exact_kernel=True)) == z_cx


def test_a_straight_buried_deck_is_the_off_answer_bit_for_bit(monkeypatch):
    """No bent pair in any medium's fill: nothing changes, and the C++ front
    route keeps the deck."""
    kw = dict(
        DETACHED,
        wires=[
            [(0.0, 0.0, 0.02), (0.0, 0.0, 0.5)],
            [(0.0, 0.0, -0.1), (0.4, 0.0, -0.1)],
        ],
        n_per_edge_per_wire=[[24], [40]],
    )
    for cxx in (False, True):
        monkeypatch.setattr(_razor, "_RAZOR_CXX", cxx)
        on = _solver(**kw, bend_exact_kernel=True)
        if cxx:
            assert on._cxx_front_refusal() != "bend-exact-kernel"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BendExactKernelDeclined)
            z_on = _zin_of(on)
        assert on.bend_exact_kernel_pairs == 0
        assert on.bend_exact_kernel_declined is None
        assert z_on == _zin_of(_solver(**kw, bend_exact_kernel=False))


def test_a_pair_spanning_the_interface_is_declined_by_name(monkeypatch):
    """At a crossing knot the bent pair across the plane keeps the fill's
    kernel: named, warned once, while the buried L's corner is corrected."""
    monkeypatch.setattr(_razor, "_RAZOR_CXX", False)
    on = _solver(**CROSSING, bend_exact_kernel=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        z_on = complex(np.ravel(on.compute_impedance()[0])[0])
    hits = [w for w in seen if issubclass(w.category, BendExactKernelDeclined)]
    assert len(hits) == 1 and "interface" in str(hits[0].message)
    assert "interface" in on.bend_exact_kernel_declined
    assert on.bend_exact_kernel_pairs > 0
    assert on._bend_unserved_pairs() > 0
    assert z_on != _zin_of(_solver(**CROSSING, bend_exact_kernel=False))


def test_only_interface_pairs_keep_the_core_and_still_warn(monkeypatch):
    """A crossing whose only bent pairs span the plane: no medium fill has a
    pair, so the front route keeps the deck, and says what it declined."""
    kw = dict(
        CROSSING,
        wires=[CROSSING["wires"][0], [(0.0, 0.0, 0.0), (0.3, 0.0, -0.05)]],
        n_per_edge_per_wire=[[40], [30]],
    )
    monkeypatch.setattr(_razor, "_RAZOR_CXX", True)
    on = _solver(**kw, bend_exact_kernel=True)
    assert all(p.n_pairs == 0 for p in on._bend_medium_plans())
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert on._cxx_front_refusal() != "bend-exact-kernel"
    assert any(issubclass(w.category, BendExactKernelDeclined) for w in seen)
    assert "interface" in on.bend_exact_kernel_declined


def test_an_unserved_below_fill_declines_the_buried_pairs(monkeypatch):
    """Where the below fill takes no coaxial correction, neither does it take
    this one: its bent pairs are named, the above fill's still corrected."""
    monkeypatch.setattr(_razor, "_RAZOR_CXX", False)
    monkeypatch.setattr(RazorSolver, "_serves_exact_kernel_below_buried", False)
    B.clear_stats()
    on = _solver(**DETACHED, bend_exact_kernel=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        z_on = complex(np.ravel(on.compute_impedance()[0])[0])
    assert B.STATS["corrections"] == 1
    assert "below fill" in on.bend_exact_kernel_declined
    assert on.bend_exact_kernel_pairs > 0
    assert any(issubclass(w.category, BendExactKernelDeclined) for w in seen)
    assert z_on != _zin_of(_solver(**DETACHED, bend_exact_kernel=False))


def test_a_chopped_row_s_knot_endpoint_takes_no_term():
    """On a medium's sub-geometry a crossing tent's ghost wing names the T2
    endpoint the fill moved to the knot; its observer keeps the fill's
    kernel, so the plan's T2 sign there is 0 (the coaxial plan's rule)."""
    s = _solver(**CROSSING, bend_exact_kernel=True)
    geom = s._build_geometry()
    for side in ("above", "below"):
        sub, _rows, chop = s._medium_geometry(geom, side)
        assert chop
        pts, tans, wts = s._testing_paths(sub)
        on_cent = bool(s.nec5_quadrature and pts.shape[1] == 2)
        rows = sorted(int(m) for m in chop)
        _obs, _seg, (_o, r_m, _w, _t, r_s) = B._observers(
            sub, pts, tans, wts, on_cent, rows
        )
        _obs, _seg, (_o, _m, _w, _t, r_s0) = B._observers(sub, pts, tans, wts, on_cent)
        n_basis = sub["wing_seg"].shape[0]
        for m in rows:
            ghost = int(np.flatnonzero(sub["wing_sigma"][m] == 0.0)[0])
            # the T2 entries are the first 2 * n_basis, wing 0 then wing 1
            i = ghost * n_basis + m
            assert r_m[i] == m and r_s[i] == 0.0 and r_s0[i] != 0.0
            live = (1 - ghost) * n_basis + m
            assert r_s[live] == r_s0[live] != 0.0
