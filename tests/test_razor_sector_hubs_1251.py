"""razor2p's sector routes serve a hub listed from a radial (momwire#1251).

A junction's K-1 through-currents run from its first listed end. With the
radials listed before the mast, that end is a sector wire and no rotation
permutes the hub's tents. When the hub has an axial member the route
re-references the hub to it (`_razor_sector.Hubs`): the same function space,
a change of basis on the hub's dofs, x = C y, rows C^T Z C, the deck's own
convention restored for every readout. A hub with no axial member stays
declined: re-spelling it is momwire#1251's open decision.

The gates, and why each is not green by construction:

* the algebra: C is an involution, `to_route` is C^T, and the route's dense
  fill on its own tents is C^T Z C of the deck's (the testing paths are
  additive along their wings) -- measured, not assumed;
* the route = the dense solve to 1e-9 on port Z and on every coefficient,
  with the mast listed last and in the middle, buried-crossing and elevated
  radials, harmonic and mirror readings; and the route counted as SERVING
  (its run, the hubs it moved, no decline, the crossing table's restricted
  serve) -- a declined route would solve densely and agree to the bit,
  which is why agreement alone is no gate;
* the mast listed first moves no hub: the route's geometry is the deck's
  own object, so that path is the one it always was;
* a hub with no axial member declines, naming momwire#1251;
* the NEC-5 drop-in prints the dense Z on a mast-last deck.

Every deck is invented (`_deck`).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _features, _razor_sector, _rotational_symmetry, razor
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


def _deck(family, n, *, hat=False, order="first"):
    """Invented. `buried`: an 8 m vertical from 0.2 m over `n` radials, each
    1.5 m down to the soil and then sloping to 0.2 m deep at 10 m. `elev`:
    a vertical from 1 m over `n` horizontal 10 m radials at 1 m. `hat` adds
    a flat two-arm head on the mast's top (C2v under partial). `order` puts
    the mast's GW card first, in the middle of the radials, or last; its
    tag stays 1, so the feed does not move. 7 MHz over Sommerfeld soil."""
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
    if hat:
        gw.append(f"GW {t},8,0,0,{top},3.0,0,{top},0.0025")
        gw.append(f"GW {t + 1},8,0,0,{top},-3.0,0,{top},0.0025")
    at = {"first": 0, "middle": len(gw) // 2, "last": len(gw)}[order]
    gw.insert(at, f"GW 1,24,0,0,{z0},0,0,{top},0.0125")
    return "\n".join(
        ["CM invented: a vertical over radials (momwire#1251)", "CE", *gw]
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
    """`(solver, port Z, coefficients, printout, route runs)` of razor2p's
    drop-in solve of `text`."""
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
    runs.update({("table", k): v for k, v in razor._CROSSING_CHEB_ROUTE.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = render(text, basis="razor2p")
    monkeypatch.setattr(_serve, "_solver_for", solver_for)
    monkeypatch.setattr(_serve, "_port_solution", port_solution)
    moved = {k: v - runs[k] for k, v in _razor_sector.RUNS.items()}
    # the crossing table's routes this solve took (`_CROSSING_CHEB_ROUTE`)
    moved["table"] = {
        k: v - runs.get(("table", k), 0)
        for k, v in razor._CROSSING_CHEB_ROUTE.items()
        if v != runs.get(("table", k), 0)
    }
    return got["s"], np.linalg.inv(got["y"]), got["x"], out, moved


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _solver(monkeypatch, text):
    return _solve(monkeypatch, text)[0]


@pytest.mark.parametrize(
    "family, hat", [("elev", False), ("buried", True)], ids=["elev4", "buried4h"]
)
def test_the_route_fills_c_transpose_z_c(no_features, family, hat):
    """The re-reference is a change of basis: C an involution, `to_route`
    its transpose, and the dense fill on the route's tents C^T Z C of the
    deck's to round-off -- every hub moved, the top one too under a hat."""
    s = _solver(no_features, _deck(family, 4, hat=hat, order="last"))
    geom = s._build_geometry()
    hubs = _razor_sector.Hubs(s, _rotational_symmetry.sector_map(s), geom)
    assert len(hubs.hubs) == (2 if hat else 1)
    n = geom["n_basis_total"]
    C = hubs.to_deck(np.eye(n))
    assert not np.array_equal(C, np.eye(n))
    assert np.array_equal(C @ C, np.eye(n))
    assert np.array_equal(hubs.to_route(np.eye(n)), C.T)
    Zt = s._assemble_Z(geom, s.k)
    Zu = s._assemble_Z(hubs.geom, s.k)
    # 1e-16 elevated; ~7e-12 buried, where the crossing terms are not
    # exactly linear in the testing path -- far under the 1e-9 answer bar
    assert _rel(Zu, C.T @ Zt @ C) < 1e-10
    assert _rel(Zu, Zt) > 1e-3  # the fill did see other tents


# (family, n, hat, variable, reading); the 32-radial ones are the slow lane's
_P1, _SLOW = pytest.mark.reach(1), pytest.mark.slow
CASES = [
    pytest.param("buried", 4, False, ROT, "harmonic", id="buried4-rot"),
    pytest.param("elev", 4, True, ROT, "harmonic", id="elev4h-rot"),
    pytest.param("buried", 4, True, PARTIAL, "harmonic", id="b4h-partial", marks=_P1),
    pytest.param("buried", 16, False, ROT, "harmonic", id="buried16-rot"),
    pytest.param("elev", 16, True, PARTIAL, "mirror", id="e16h-partial", marks=_P1),
    pytest.param("buried", 32, False, ROT, "harmonic", id="buried32-rot", marks=_SLOW),
    pytest.param(
        "buried", 32, True, PARTIAL, "mirror", id="b32h-partial", marks=[_P1, _SLOW]
    ),
    pytest.param("elev", 32, False, ROT, "harmonic", id="elev32-rot", marks=_SLOW),
]


@pytest.mark.parametrize("order", ["middle", "last"])
@pytest.mark.parametrize("family, n, hat, var, reading", CASES)
def test_a_hub_listed_from_a_radial_is_served(
    no_features, family, n, hat, var, reading, order
):
    text = _deck(family, n, hat=hat, order=order)
    _s, z_ref, x_ref, _out, _runs = _solve(no_features, text)
    no_features.setenv(var, "1")
    solver, z, x, _out, runs = _solve(no_features, text)
    assert solver.rotational_symmetry_declined is None
    assert solver._rotational_map is not None
    assert runs[reading] == 1
    # the top hub (mast end and the head's arms) moves only with the mast
    # listed after the arms
    assert runs["hubs"] == 1 + (hat and order == "last")
    # the route fills the deck's own tents, so the crossing table serves its
    # rows as it serves a mast-first deck's (a fill of the re-referenced
    # tents would be refused by the table's front, "other-geometry")
    assert runs["table"] == ({"table_rows": 1} if family == "buried" else {})
    assert _rel(z, z_ref) < BAR
    assert _rel(x, x_ref) < BAR


@pytest.mark.parametrize(
    "var, hat", [(ROT, False), (PARTIAL, True)], ids=["rot", "partial"]
)
def test_the_mast_listed_first_moves_no_hub(no_features, var, hat):
    """The deck every route was built for: no hub moves, and the route's
    geometry is the deck's own object, so its path is main's."""
    text = _deck("buried", 16, hat=hat)
    no_features.setenv(var, "1")
    solver, _z, _x, _out, runs = _solve(no_features, text)
    assert solver._rotational_map is not None
    assert runs["hubs"] == 0
    geom = solver._build_geometry()
    assert _razor_sector.Hubs(solver, solver._rotational_map, geom).geom is geom


def _star_deck():
    """Invented: a 7 m vertical from 2 m, and under it, not touching it, a
    four-arm 10 m star at 1 m whose arms meet at the axis with no axial
    member there."""
    gw = ["GW 1,20,0,0,2.0,0,0,9.0,0.0125"]
    for i in range(4):
        a = math.pi * i / 2
        c, s = math.cos(a), math.sin(a)
        gw.append(f"GW {i + 2},14,0,0,1.0,{10 * c:.8f},{10 * s:.8f},1.0,0.001")
    return "\n".join(
        ["CM invented: a vertical over a detached four-arm star", "CE", *gw]
        + ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,10,0,1.,0."]
        + ["XQ", "EN", ""]
    )


def test_a_hub_with_no_axial_member_is_declined(no_features):
    """The star's hub has no end the rotation fixes: no re-reference exists
    for it, and the variable declines, naming momwire#1251."""
    text = _star_deck()
    s = _solver(no_features, text)
    smap = _rotational_symmetry.sector_map(s)
    assert smap.n_sectors == 4
    assert _razor_sector.Hubs(s, smap, s._build_geometry()).hubs == []
    no_features.setenv(ROT, "1")
    solver, _z, _x, _out, runs = _solve(no_features, text)
    assert solver._rotational_map is None
    reason = solver.rotational_symmetry_declined
    assert reason is not None and "momwire#1251" in reason and "tents" in reason
    assert runs["harmonic"] == 0 and runs["hubs"] == 0


def _z_lines(out):
    """The printout's input-parameter block, the lines carrying Z."""
    lines = out.splitlines()
    i = next(k for k, ln in enumerate(lines) if "INPUT PARAMETERS" in ln)
    return lines[i : i + 8]


def test_the_drop_in_prints_the_dense_z(no_features):
    """`MOMWIRE_X_ROTATIONAL_SYMMETRY=1` through the NEC-5 drop-in on a
    mast-last deck: the route serves and prints the dense solve's Z."""
    text = _deck("buried", 16, order="last")
    _s, _z, _x, out_ref, _runs = _solve(no_features, text)
    no_features.setenv(ROT, "1")
    solver, _z, _x, out, runs = _solve(no_features, text)
    assert solver._rotational_map is not None and runs["hubs"] == 1
    line2 = out.splitlines()[1]
    assert "+rotational_symmetry" in line2 or "+..." in line2, line2
    assert _z_lines(out) == _z_lines(out_ref)
