"""razor2p's sector routes serve an apex: a two-end junction on the axis with
no axial member (momwire#1251).

An inverted V whose top sits on the axis, with nothing else meeting there,
is a junction of two ends and one tent. The half-turn swaps the arms, so
the tent's through-current maps onto MINUS itself: an orbit of one dof with
character -1, which lives only in the harmonic where the half-turn acts as
-1. The harmonic reading has no slot for such a dof, so the rotation reads
a deck that has one as the cyclic group C_N on `_mirror_symmetry`'s signed
tent action (`_razor_sector._cyclic_group`), where the sign is carried like
any other; the mirror group reads it as it is. Either way the apex's row
needs both arms' segments, which the fill then holds
(`_razor_sector._apex_tents`). A junction of three or more ends with no
axial member stays declined (test_razor_sector_hubs_1251).

The gates, and why each is not green by construction:

* the route = the dense solve to 1e-9 on port Z and every coefficient,
  mast listed first and last, buried-crossing and elevated radials, under
  both variables; and the route counted as SERVING: the mirror reading's
  run, the apex counted, no decline, the crossing table's restricted serve
  on the buried decks (a declined route solves densely and agrees to the
  bit, so agreement alone is no gate);
* the action read off the tents: the apex tent is fixed by every element,
  with sign -1 on the half-turn and +1 on the mirror holding the V;
* a deck with no apex keeps the harmonic reading, the path it always took;
* the NEC-5 drop-in prints the dense Z on an apex deck.

Every deck is invented (`_deck`).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _features, _razor_sector, razor
from momwire._accel import acc
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
BAR = 1e-9

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(acc is None, reason="needs the accelerator"),
]


def _deck(family, n, *, order="first", apex=True):
    """Invented. A vertical over `n` radials -- `buried`: from 0.2 m, each
    radial 1.5 m down to the soil and then sloping to 0.2 m deep at 10 m;
    `elev`: from 1 m, horizontal 10 m radials at 1 m -- whose top, with
    `apex`, carries a small triangle: two 0.2 m arms out along x, and from
    their tips an inverted V of one-segment wires up to an apex on the axis
    0.2 m above the mast. `order` lists the mast's GW card first or last
    (its tag stays 1, so the feed does not move). 7 MHz, Sommerfeld soil."""
    z0, top = (0.2, 8.0) if family == "buried" else (1.0, 9.0)
    gw, t = [], 2
    for i in range(n):
        a = 2 * math.pi * i / n
        c, s = math.cos(a), math.sin(a)
        if family == "buried":
            gw.append(f"GW {t},4,0,0,{z0},{1.5 * c:.8f},{1.5 * s:.8f},0,0.001")
            gw.append(
                f"GW {t + 1},14,{1.5 * c:.8f},{1.5 * s:.8f},0,"
                f"{10 * c:.8f},{10 * s:.8f},-0.2,0.001"
            )
            t += 2
        else:
            gw.append(f"GW {t},14,0,0,{z0},{10 * c:.8f},{10 * s:.8f},{z0},0.001")
            t += 1
    if apex:
        for sx in (1, -1):
            gw.append(f"GW {t},1,0,0,{top},{0.2 * sx},0,{top},0.0025")
            gw.append(f"GW {t + 1},1,{0.2 * sx},0,{top},0,0,{top + 0.2},0.0025")
            t += 2
    mast = f"GW 1,24,0,0,{z0},0,0,{top},0.0125"
    gw.insert(0 if order == "first" else len(gw), mast)
    return "\n".join(
        ["CM invented: a vertical topped by an inverted V (momwire#1251)", "CE"]
        + gw
        + ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0."]
        + ["XQ", "EN", ""]
    )


@pytest.fixture
def no_features(monkeypatch):
    """Every feature variable unset, and the cost rule set aside so the
    small buried decks take the route they would decline as slower."""
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(razor, "_SECTOR_MIN_TABLE_SEGMENTS", 0)
    return monkeypatch


def _solve(monkeypatch, text):
    """`(solver, port Z, coefficients, printout, runs)` of razor2p's drop-in
    solve of `text`; `runs` the route's counters and, under "table", the
    crossing table's routes, each as this solve moved them."""
    got = {}
    solver_for, port_solution = _serve._solver_for, _serve._port_solution

    def solver_seen(*a, **k):
        got["s"] = solver_for(*a, **k)
        return got["s"]

    def y_seen(solver, shared):
        r = port_solution(solver, shared)
        got["y"], got["x"] = np.array(r.y), np.array(r.coeffs)
        return r

    monkeypatch.setattr(_serve, "_solver_for", solver_seen)
    monkeypatch.setattr(_serve, "_port_solution", y_seen)
    runs = dict(_razor_sector.RUNS)
    table = dict(razor._CROSSING_CHEB_ROUTE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = render(text, basis="razor2p")
    monkeypatch.setattr(_serve, "_solver_for", solver_for)
    monkeypatch.setattr(_serve, "_port_solution", port_solution)
    moved = {k: v - runs[k] for k, v in _razor_sector.RUNS.items()}
    moved["table"] = {
        k: v - table.get(k, 0)
        for k, v in razor._CROSSING_CHEB_ROUTE.items()
        if v != table.get(k, 0)
    }
    return got["s"], np.linalg.inv(got["y"]), got["x"], out, moved


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# (family, n, variable, the group the route solves on); 32 is the slow lane's
_P1, _SLOW = pytest.mark.reach(1), pytest.mark.slow
CASES = [
    pytest.param("buried", 4, ROT, "C2", id="buried4-rot"),
    pytest.param("elev", 4, PARTIAL, "C2", id="elev4-partial", marks=_P1),
    pytest.param("buried", 16, ROT, "C2", id="buried16-rot"),
    pytest.param("buried", 16, PARTIAL, "C2v", id="buried16-partial", marks=_P1),
    pytest.param("elev", 16, PARTIAL, "C2v", id="elev16-partial", marks=_P1),
    pytest.param("elev", 32, ROT, "C2", id="elev32-rot", marks=_SLOW),
    pytest.param(
        "buried", 32, PARTIAL, "C2v", id="buried32-partial", marks=[_P1, _SLOW]
    ),
]


@pytest.mark.parametrize("order", ["first", "last"])
@pytest.mark.parametrize("family, n, var, group", CASES)
def test_an_apex_is_served(no_features, family, n, var, group, order):
    text = _deck(family, n, order=order)
    _s, z_ref, x_ref, _out, _runs = _solve(no_features, text)
    no_features.setenv(var, "1")
    solver, z, x, _out, runs = _solve(no_features, text)
    assert solver.rotational_symmetry_declined is None
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_stats["group"] == group
    assert runs["mirror"] == 1 and runs["harmonic"] == 0
    assert runs["apex"] == 1
    # the mast-top hub (mast end and the two arms) moves with the mast last
    assert runs["hubs"] == (2 if order == "last" else 0)
    assert runs["table"] == ({"table_rows": 1} if family == "buried" else {})
    assert _rel(z, z_ref) < BAR
    assert _rel(x, x_ref) < BAR


@pytest.mark.parametrize(
    "var, signs",
    [(ROT, {(0, 0): 1.0, (1, 0): -1.0}), (PARTIAL, None)],
    ids=["rot", "partial"],
)
def test_the_apex_maps_onto_minus_itself(no_features, var, signs):
    """The action read off the tents: every element fixes the apex's tent;
    the half-turn reverses it, and under C2v the mirror holding the V keeps
    it while the one across it reverses it."""
    no_features.setenv(var, "1")
    solver = _solve(no_features, _deck("elev", 16))[0]
    smap = solver._rotational_map
    geom = _razor_sector.Hubs(solver, smap, solver._build_geometry()).geom
    group = _razor_sector._group_of(smap, geom)
    r = _razor_sector.reading(solver, smap, solver._build_geometry())
    assert isinstance(r, _razor_sector.Mirror) and len(r.apex) == 1
    m, wires = r.apex[0]
    assert len(wires) == 1  # the arm outside the representatives
    assert np.all(r.act.perm[:, m] == m)
    got = {el: float(r.act.sign[i, m]) for i, el in enumerate(group.elements)}
    if signs is not None:
        assert got == signs
    else:
        assert sorted(got.values()) == [-1.0, -1.0, 1.0, 1.0]
        assert got[(0, 0)] == 1.0 and got[(1, 0)] == -1.0
    assert r.filled[m]


@pytest.mark.parametrize("order", ["first", "last"])
def test_no_apex_keeps_the_harmonic_reading(no_features, order):
    """A deck with no apex never meets the cyclic group: its reading is the
    harmonic one, the path it always took."""
    no_features.setenv(ROT, "1")
    solver, _z, _x, _out, runs = _solve(
        no_features, _deck("buried", 16, order=order, apex=False)
    )
    smap = solver._rotational_map
    geom = _razor_sector.Hubs(solver, smap, solver._build_geometry()).geom
    assert _razor_sector._group_of(smap, geom) is None
    assert runs["harmonic"] == 1 and runs["mirror"] == 0 and runs["apex"] == 0


def _z_lines(out):
    lines = out.splitlines()
    i = next(k for k, ln in enumerate(lines) if "INPUT PARAMETERS" in ln)
    return lines[i : i + 8]


def test_the_drop_in_prints_the_dense_z(no_features):
    """`MOMWIRE_X_ROTATIONAL_SYMMETRY=1` through the NEC-5 drop-in on an apex
    deck, mast listed last: the route serves and prints the dense Z."""
    text = _deck("buried", 16, order="last")
    _s, _z, _x, out_ref, _runs = _solve(no_features, text)
    no_features.setenv(ROT, "1")
    solver, _z, _x, out, runs = _solve(no_features, text)
    assert solver._rotational_map is not None and runs["apex"] == 1
    line2 = out.splitlines()[1]
    assert "+rotational_symmetry" in line2 or "+..." in line2, line2
    assert _z_lines(out) == _z_lines(out_ref)


def _ring_deck(n):
    """Invented: the buried family's vertical over `n` radials with no apex,
    plus a free n-sided horizontal loop at 6 m, connected to nothing: its
    corners are two-end junctions between neighbouring sectors' wires."""
    text = _deck("buried", n, apex=False)
    head, tail = text.split("GE -1", 1)
    gw, t = [], 2 * n + 2
    for i in range(n):
        a0, a1 = 2 * math.pi * (i + 0.5) / n, 2 * math.pi * (i + 1.5) / n
        gw.append(
            f"GW {t},6,{math.cos(a0):.8f},{math.sin(a0):.8f},6.0,"
            f"{math.cos(a1):.8f},{math.sin(a1):.8f},6.0,0.002"
        )
        t += 1
    return head + "\n".join(gw) + "\nGE -1" + tail


def test_a_ring_corner_is_no_apex(no_features):
    """Under N > 2 sectors a ring's corner joins two sectors' wires but no
    rotation carries it onto itself: no apex, and the route declines it as
    the harmonic reading always has (the tent sits in two sectors)."""
    no_features.setenv(ROT, "1")
    solver, _z, _x, _out, runs = _solve(no_features, _ring_deck(16))
    assert runs["apex"] == 0 and runs["mirror"] == 0 and runs["harmonic"] == 0
    assert "in no sector or in two" in solver.rotational_symmetry_declined
