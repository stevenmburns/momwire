"""The sector routes against bs2's crossing table (momwire#2316).

A sector route (`rotational_symmetry`, `partial_rotational_symmetry`) fills
a restricted set of rows. Under `pair_reuse` the table's keyed class map
serves a crossing deck's SQUARE fill only, so that restricted fill takes the
shipped crossing serve, which evaluates every above x below kernel pair
whatever rows it is asked for: 3.6-4.4x slower than the default solve
(scratch/2320-rows; without `pair_reuse` the table serves the rows, and the
route is the faster, test_sector_rows_cheb_2320). The variable declines the
route there, with a reason, and the dense solve is the default solve bit
for bit. Every test here runs under `pair_reuse`.

The gates, and why each is not green by construction:

* the decline is proved by the solve, not the flag: no sector map, the
  reason on the solver and in its fill report, a `RotationalSymmetryDeclined`
  warning, and the dense fill's crossing serve counted as "table";
* the declined solve's admittance equals the default solve's to the bit;
* the route the decline replaced still answers the deck (adversarial: the
  decline is not hiding a wrong answer): forced past the decline it agrees
  with the dense solve within the table's own drift, and with the table off
  as well it agrees with the dense shipped serve to 1e-9;
* the decision is the fill's own: `_crossing_table_serves` is asked of the
  C++ scope, and agrees with what the dense fill took on a deck under the
  scope, one in it, one the hook moves out of it, and with the feature off;
* where the table does not serve, the route serves as before.

Every deck is invented (tests/data/symmetry_cheb_2316, from
scratch/2316-symcheb/gen.py: an 8 m vertical over N radials sloping into
the soil, `h` adding a flat two-arm head).
"""

from __future__ import annotations

import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _aca, _features, bspline
from momwire import _rotational_symmetry as rs
from momwire._accel import acc
from momwire.deck import build_solver, parse

DECKS = Path(__file__).resolve().parent / "data" / "symmetry_cheb_2316"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
CHEB = "MOMWIRE_X_CROSSING_CHEB"
REUSE = "MOMWIRE_X_PAIR_REUSE"
# `crossing_cheb`'s registry drift (|dZ|/|Z| against off)
DRIFT = _features.FEATURES["crossing_cheb"].drift

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(acc is None, reason="needs the accelerator"),
]
# the table route needs numpy's own OpenBLAS (`bspline._CROSSING_CHEB_BLAS`)
_needs_table = pytest.mark.skipif(
    _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
    reason="numpy bundles no OpenBLAS: the Python table route serves the shipped way",
)

# (deck, variable, the reading 0.103.0 took: its order and its mirror group)
ROUTES = [
    pytest.param("r3", ROT, 3, None, id="r3-rotational"),
    pytest.param("r3", PARTIAL, 3, None, id="r3-partial", marks=pytest.mark.reach(1)),
    pytest.param(
        "r6h", PARTIAL, 4, "C2v", id="r6h-partial", marks=pytest.mark.reach(1)
    ),
]


@pytest.fixture
def no_features(monkeypatch):
    """Every feature variable (and alias) unset but `pair_reuse`, on."""
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(REUSE, "1")
    return monkeypatch


def _solve(name):
    """`(solver, y, warnings, crossing_cheb routes this solve took)`."""
    text = (DECKS / f"{name}.nec").read_text()
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = build_solver(parse(text), basis="bs2").solver
        y = np.array(solver.compute_port_solution().y)
    routes = {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    return solver, y, caught, routes


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@_needs_table
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_the_variable_declines_where_the_table_serves(
    no_features, name, var, order, group
):
    _s, y_default, _w, routes_default = _solve(name)
    assert routes_default == {"table": 1}, "the default solve must take the table"
    no_features.setenv(var, "1")
    solver, y, caught, routes = _solve(name)
    assert solver._rotational_map is None
    assert solver.rotational_symmetry is False
    assert "crossing table" in solver.rotational_symmetry_declined
    assert "momwire#2320" in solver.rotational_symmetry_declined
    assert solver.fill_report()["sector"]["declined"] == (
        solver.rotational_symmetry_declined
    )
    assert any(
        issubclass(w.category, rs.RotationalSymmetryDeclined)
        and "crossing table" in str(w.message)
        for w in caught
    )
    assert routes == {"table": 1}
    # the dense solve the decline takes IS the default solve
    assert np.array_equal(y, y_default)


@_needs_table
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_a_declined_deck_is_not_read(no_features, name, var, order, group):
    """The decline is asked before the sector reading, so a declined deck
    pays none (`partial_rotational_symmetry` compares every reading)."""
    calls = []
    check = bspline.BSplineSolver._rotational_check

    def counted(solver):
        calls.append(1)
        return check(solver)

    no_features.setattr(bspline.BSplineSolver, "_rotational_check", counted)
    no_features.setenv(var, "1")
    solver, _y, _w, _r = _solve(name)
    assert solver._rotational_map is None and calls == []


@_needs_table
@pytest.mark.slow  # four solves through the shipped per-pair serve
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_the_route_it_replaced_answers_the_deck(no_features, name, var, order, group):
    """Forced past the decline, the binding declines the keyed rows and
    the route serves them the shipped way, and its answer is the dense
    solve's within the table's drift --
    and with the table off on both sides, the shipped serve's to 1e-9 (the
    readings' exactness, `partial_rotational_symmetry`'s docs)."""
    _s, y_default, _w, _r = _solve(name)
    no_features.setattr(
        bspline.BSplineSolver, "_sector_route_slower", lambda _self: None
    )
    no_features.setenv(var, "1")
    solver, y_route, _w, routes = _solve(name)
    assert solver._rotational_map is not None
    assert solver._rotational_map.n_sectors == order
    assert getattr(solver._rotational_map.group, "name", None) == group
    assert routes == {"keyed_rows": 1}, "a keyed restricted fill is declined"
    assert 0.0 < _rel(y_route, y_default) < DRIFT
    no_features.setenv(CHEB, "0")
    _s, y_route_off, _w, _r = _solve(name)
    no_features.delenv(var)
    _s, y_dense_off, _w, routes_off = _solve(name)
    assert routes_off == {}
    assert _rel(y_route_off, y_dense_off) < 1e-9


@pytest.mark.parametrize(
    "name, hook, expect",
    [
        pytest.param("r2", 0, False, id="r2-under-the-scope"),
        pytest.param("r3", 0, True, id="r3-in-the-scope"),
        pytest.param("r3", 1 << 40, False, id="r3-hook-out-of-the-scope"),
    ],
)
@_needs_table
def test_the_decision_is_the_fills_own(no_features, name, hook, expect):
    old = acc.crossing_cheb_set_min_node_pairs(hook)
    try:
        solver, _y, _w, routes = _solve(name)
        assert solver._crossing_table_serves() is expect
        assert routes == ({"table": 1} if expect else {"small": 1})
        no_features.setenv(ROT, "1")
        solver, _y, _w, routes = _solve(name)
        # where the table does not serve, the route serves as before
        assert (solver._rotational_map is None) is expect
        if not expect:
            assert solver.rotational_symmetry_declined is None
            # the binding asks for the keyed class map before the scope
            assert routes == {"keyed_rows": 1}
    finally:
        acc.crossing_cheb_set_min_node_pairs(old)


def test_the_feature_off_keeps_the_route(no_features):
    no_features.setenv(CHEB, "0")
    no_features.setenv(ROT, "1")
    solver, _y, _w, routes = _solve("r3")
    assert solver._crossing_table_serves() is False
    assert solver._rotational_map is not None and routes == {}


def test_the_keyword_insists():
    """`rotational_symmetry=True` takes the route without asking `slower`:
    it is exact either way, and the keyword's contract is the route."""
    asked = []
    smap = types.SimpleNamespace(symmetric=None)
    solver = types.SimpleNamespace()
    on, got = rs.resolve(
        solver, True, False, lambda: smap, slower=lambda: asked.append(1) or "no"
    )
    assert on is True and got is smap and asked == []
