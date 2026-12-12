"""razor2p's sector routes fill their rows in C++ on a buried deck
(momwire#2351 B1): `_compute_Z_operator(rows=, compact=True)` takes the C++
restricted buried fill (`_acc.razor_buried_rows`, `_razor_buried_core`'s
`fill_buried_rows`) where it serves, and every kept row is the Python
restricted fill's bit for bit, so the route's answer is the one it gave on
the Python fill.

The tripwire: a small invented 4-fold crossing deck (an 8 m vertical over 4
radials sloping into the soil, wire loss, inside the crossing table's size
scope) on `rotational_symmetry`, the C++ rows counted as served
(`razor._BURIED_ROWS_ROUTE`) and the same rows filled again on the Python
route and compared byte for byte. The C++ rows take the cross terms from the
table's restricted serve only: with the table off, or a deck under its
scope, the fill stays Python's (`_buried_rows_cxx`), counted by name.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pytest

from momwire import _features, _razor_sector, razor
from momwire._accel import acc
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
CHEB = "MOMWIRE_X_CROSSING_CHEB"

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "razor_buried_rows_2351"),
        reason="needs the accelerator's buried rows",
    ),
]
_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="bit identity is Linux's contract alone"
)


def _cross4():
    """Invented: an 8 m vertical over 4 radials, each 1.5 m down to the
    plane and on 8.5 m to 0.2 m deep, copper loss; 96 segments."""
    lines = ["CM invented: 8 m vertical over 4 radials sloping into the soil", "CE"]
    lines.append("GW 1,24,0,0,0.2,0,0,8.0,0.0125")
    tag = 1
    for i in range(4):
        a = 2 * math.pi * i / 4
        c, s = math.cos(a), math.sin(a)
        tag += 1
        lines.append("GW %d,4,0,0,0.2,%.8f,%.8f,0,0.001" % (tag, 1.5 * c, 1.5 * s))
        tag += 1
        lines.append(
            "GW %d,14,%.8f,%.8f,0,%.8f,%.8f,-0.2,0.001"
            % (tag, 1.5 * c, 1.5 * s, 10 * c, 10 * s)
        )
    lines += ["GE -1", "LD 5,0,1,96,5.8E+7,1.", "FR 0,1,0,0,7"]
    lines += ["GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0.", "XQ", "EN"]
    return "\r\n".join(lines) + "\r\n"


def _small4():
    """Invented: a 4-fold detached deck under the crossing table's size
    scope (a mast with a 4-wire hat and 4 elevated radials, 8 buried radials
    on their own lead); 109 segments."""
    lines = ["CM invented: small 4-fold buried-radial vertical", "CE"]
    tag = [0]

    def gw(ns, a, b, r):
        tag[0] += 1
        lines.append(
            "GW %d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f" % (tag[0], ns, *a, *b, r)
        )

    gw(10, (0, 0, 0.15), (0, 0, 8.0), 0.02)
    for i in range(4):
        a = 2 * math.pi * i / 4
        gw(4, (0, 0, 8.0), (2.5 * math.cos(a), 2.5 * math.sin(a), 7.4), 0.004)
    for i in range(4):
        a = 2 * math.pi * i / 4
        gw(6, (0, 0, 0.15), (9 * math.cos(a), 9 * math.sin(a), 0.3), 0.002)
    gw(3, (0, 0, 0), (0, 0, -0.15), 0.002)
    for i in range(8):
        a = 2 * math.pi * i / 8
        gw(7, (0, 0, -0.15), (10 * math.cos(a), 10 * math.sin(a), -0.15), 0.001)
    lines += ["GE -1,-1", "LD 5,0,1,109,5.8E+7,1.", "FR 0,1,0,0,7.1"]
    lines += ["GN 0,0,0,0,15.,.003,1.,0.", "EX 0,1,1,0,1.,0.", "XQ 0", "EN"]
    return "\r\n".join(lines) + "\r\n"


@pytest.fixture
def route(monkeypatch):
    """Every feature variable unset, the sector cost rule set aside (a deck
    this small would be filled whole), `rotational_symmetry` on."""
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(razor, "_SECTOR_MIN_TABLE_SEGMENTS", 0)
    monkeypatch.setenv(ROT, "1")
    return monkeypatch


def _solve(monkeypatch, text=None):
    """`(port Z, the route's fills)`: each fill `(solver, geom, rows, Z,
    held, C++ route delta, replay flag)`, from the production seam."""
    fills = []
    orig = razor.RazorSolver._compute_Z_operator

    def seen(self, geom, *a, rows=None, compact=False, **kw):
        before = dict(razor._BURIED_ROWS_ROUTE)
        replay = self._table_replay
        out = orig(self, geom, *a, rows=rows, compact=compact, **kw)
        if rows is not None and compact:
            delta = {
                k: v - before.get(k, 0)
                for k, v in razor._BURIED_ROWS_ROUTE.items()
                if v != before.get(k, 0)
            }
            fills.append((self, geom, rows, out[0], out[1], delta, replay))
        return out

    got = {}
    port_solution = _serve._port_solution

    def y_seen(solver, shared):
        r = port_solution(solver, shared)
        got["y"] = np.array(r.y)
        return r

    monkeypatch.setattr(razor.RazorSolver, "_compute_Z_operator", seen)
    monkeypatch.setattr(_serve, "_port_solution", y_seen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        render(text or _cross4(), basis="razor2p")
    monkeypatch.setattr(razor.RazorSolver, "_compute_Z_operator", orig)
    monkeypatch.setattr(_serve, "_port_solution", port_solution)
    return np.linalg.inv(got["y"]), fills


@_linux
def test_the_cxx_rows_serve_and_are_the_python_rows(route):
    runs = dict(_razor_sector.RUNS)
    cheb_before = dict(razor._CROSSING_CHEB_ROUTE)
    _z, fills = _solve(route)
    assert _razor_sector.RUNS["harmonic"] == runs["harmonic"] + 1
    assert len(fills) == 1
    solver, geom, rows, z_cxx, held, delta, replay = fills[0]
    assert delta == {"cxx": 1}, delta
    # a sector's own rows: the table asked for no replay (`_table_replay_kw`)
    assert replay is False
    cheb_routes = {
        k: v - cheb_before.get(k, 0)
        for k, v in razor._CROSSING_CHEB_ROUTE.items()
        if v != cheb_before.get(k, 0)
    }
    assert cheb_routes == {"table_rows": 1}
    # the same rows on the Python restricted fill, under the same replay
    route.setattr(razor, "_BURIED_ROWS_CXX", False)
    solver._table_replay = False
    try:
        z_py, held_py = solver._compute_Z_operator(geom, rows=rows, compact=True)
    finally:
        del solver._table_replay
    assert np.array_equal(held, held_py)
    assert z_cxx.shape == z_py.shape == (held.size, geom["n_basis_total"])
    assert z_cxx.tobytes() == np.ascontiguousarray(z_py).tobytes()


@_linux
def test_the_answer_is_the_python_routes(route):
    """The route's port Z on the C++ rows is its port Z on the Python rows,
    to the bit (the switches' registry drift is unchanged)."""
    z_cxx, fills = _solve(route)
    assert fills[0][5] == {"cxx": 1}
    route.setattr(razor, "_BURIED_ROWS_CXX", False)
    z_py, fills = _solve(route)
    assert fills[0][5] == {"off": 1}
    assert z_cxx.tobytes() == z_py.tobytes()


def test_the_sector_fill_asks_no_replay(route):
    """`replay=False` reaches the C++ rows on a sector's own rows, and the
    flag does not outlive the fill."""
    calls = []
    orig = acc.razor_buried_rows

    def spy(*a, **kw):
        calls.append(kw["replay"])
        return orig(*a, **kw)

    route.setattr(acc, "razor_buried_rows", spy)
    _z, fills = _solve(route)
    assert calls == [False]
    assert fills[0][0]._table_replay is True


def test_a_blending_below_table_keeps_the_python_fill(route):
    """Under MOMWIRE_BELOW_ANCHORS=on the Python fill reads a blended below
    grid, which the C++ rows (exact grids only) do not: they decline."""
    route.setenv("MOMWIRE_BELOW_ANCHORS", "on")
    _z, fills = _solve(route)
    assert fills[0][5] == {"below-anchors": 1}


@pytest.mark.parametrize("why", ["cross-off", "cross-small"])
def test_cross_terms_the_table_does_not_serve_stay_python(route, why):
    """With the table off, or on a deck under its size scope, the cross
    terms would be Python's own restricted blocks, which the C++ rows do not
    reproduce on every deck: the fill stays Python's, named."""
    if why == "cross-off":
        route.setenv(CHEB, "0")
    _z, fills = _solve(route, None if why == "cross-off" else _small4())
    assert fills[0][5] == {why: 1}
