"""The sector routes against bs2's crossing table under `pair_reuse`
(momwire#2316, momwire#2322).

A sector route (`rotational_symmetry`, `partial_rotational_symmetry`) fills
a restricted set of rows. Where the crossing table serves the square fill,
it serves those rows too (momwire#2320), and under `pair_reuse` it serves
them UNKEYED: the keyed cross family's class map is built over the rows
asked, so a restricted fill reads none (`_crossing_cheb_serve`). The
variable therefore takes the route under `pair_reuse` as it does without
it. Every test here runs under `pair_reuse`.

The gates, and why each is not green by construction:

* the route is proved by the solve, not the flag: a sector map of the
  reading's order and group, no decline, no `RotationalSymmetryDeclined`
  warning, and the restricted fill's crossing serve counted as
  "table_rows" (the C++ table, `_CROSSING_CHEB_ROUTE`);
* the binding is asked for the unkeyed table: every call into
  `bspline_crossing_cheb` is recorded, the square fill's with the cross
  family keyed and the restricted one's without;
* the route's port Z against `pair_reuse` alone within the route's
  registry drift, and against the route alone within `pair_reuse`'s; with
  `pair_reuse`'s one remaining lever on the route's fill (the same-edge
  offset moments) turned off, the route alone to the bit on Linux, so the
  crossing it took is the unkeyed table's and nothing else;
* where the table does not serve (under its size scope, moved out of it by
  the hook, or the feature off) the route serves the crossing the shipped
  way, which keys it on the restricted rows; with the table off on both
  sides it agrees with the dense shipped serve to 1e-9 (the readings'
  exactness, `partial_rotational_symmetry`'s docs).

Every deck is invented (tests/data/symmetry_cheb_2316, from
scratch/2316-symcheb/gen.py: an 8 m vertical over N radials sloping into
the soil, `h` adding a flat two-arm head).
"""

from __future__ import annotations

import sys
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
# the registry drifts (|dZ|/|Z| against off) of the two switches composed
ROUTE_DRIFT = _features.FEATURES["rotational_symmetry"].drift
REUSE_DRIFT = _features.FEATURES["pair_reuse"].drift

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(acc is None, reason="needs the accelerator"),
]
# the table route needs numpy's own OpenBLAS (`bspline._CROSSING_CHEB_BLAS`)
_needs_table = pytest.mark.skipif(
    _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
    reason="numpy bundles no OpenBLAS: the Python table route serves the shipped way",
)
_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="bit identity is Linux's contract alone"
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
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside (`BSplineSolver._feed_break_engages_exact_kernel`); the
    # route's own machinery is pinned here on the flag-off basis
    # (tests/test_feed_break_routes_2407.py holds the step aside).
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    return monkeypatch


def _solve(name, before_solve=None):
    """`(solver, port Z, warnings, crossing_cheb routes this solve took)`;
    `before_solve(solver)` runs between construction and the solve."""
    text = (DECKS / f"{name}.nec").read_text()
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = build_solver(parse(text), basis="bs2").solver
        if before_solve is not None:
            before_solve(solver)
        y = np.array(solver.compute_port_solution().y)
    routes = {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    return solver, np.linalg.inv(y), caught, routes


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _no_offset_moments(solver):
    solver._offset_reuse = False


@_needs_table
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_the_variable_takes_the_route_under_pair_reuse(
    no_features, name, var, order, group
):
    calls = []
    binding = bspline._acc.bspline_crossing_cheb

    def recorded(*args, **kwargs):
        # (restricted, cross_keyed): `cross_keyed` is the 22nd positional
        calls.append((kwargs.get("z_rows") is not None, args[21]))
        return binding(*args, **kwargs)

    _s, z_reuse, _w, routes_reuse = _solve(name)
    assert routes_reuse == {"table": 1}, "the dense solve must take the table"
    no_features.setenv(var, "1")
    no_features.setattr(bspline._acc, "bspline_crossing_cheb", recorded)
    solver, z, caught, routes = _solve(name)
    assert solver._reuse_on
    assert solver._rotational_map is not None
    assert solver._rotational_map.n_sectors == order
    assert getattr(solver._rotational_map.group, "name", None) == group
    assert solver.rotational_symmetry_declined is None
    assert not any(
        issubclass(w.category, rs.RotationalSymmetryDeclined) for w in caught
    )
    assert routes == {"table_rows": 1}
    assert calls == [(True, False)], (
        "the restricted fill must ask for the unkeyed table"
    )
    assert solver._fill_cross_keyed is None
    assert solver.pair_reuse_declined == bspline.BURIED_REUSE_UNREAD
    assert _rel(z, z_reuse) < ROUTE_DRIFT
    no_features.delenv(REUSE)
    _s, z_route, _w, routes_route = _solve(name)
    assert routes_route == {"table_rows": 1}
    assert _rel(z, z_route) < REUSE_DRIFT


@_linux
@_needs_table
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_the_crossing_is_the_unkeyed_tables_to_the_bit(
    no_features, name, var, order, group
):
    """`pair_reuse` reaches the route's fill through the same-edge offset
    moments alone; with those off the solve is the route without
    `pair_reuse`, bit for bit. Adversarial: with them on, it is not (the
    offset moments move the last bits), so the comparison reads them."""
    no_features.setenv(var, "1")
    _s, z_offset, _w, _r = _solve(name)
    solver, z, _w, routes = _solve(name, _no_offset_moments)
    assert solver._reuse_on and routes == {"table_rows": 1}
    no_features.delenv(REUSE)
    _s, z_route, _w, routes = _solve(name)
    assert routes == {"table_rows": 1}
    assert np.array_equal(z, z_route)
    assert not np.array_equal(z_offset, z_route)


@_needs_table
@pytest.mark.slow  # four solves through the shipped per-pair serve
@pytest.mark.parametrize("name, var, order, group", ROUTES)
def test_the_table_off_route_answers_the_deck(no_features, name, var, order, group):
    """With the table off on both sides the route's crossing is the shipped
    serve's, keyed on the restricted rows, and agrees with the dense
    shipped serve to 1e-9."""
    no_features.setenv(CHEB, "0")
    no_features.setenv(var, "1")
    solver, z_route, _w, routes = _solve(name)
    assert solver._rotational_map is not None and routes == {}
    no_features.delenv(var)
    _s, z_dense, _w, routes = _solve(name)
    assert routes == {}
    assert _rel(z_route, z_dense) < 1e-9


@pytest.mark.parametrize(
    "name, hook, expect",
    [
        pytest.param("r2", 0, "small", id="r2-under-the-scope"),
        pytest.param("r3", 1 << 40, "small", id="r3-hook-out-of-the-scope"),
        pytest.param("r3", 0, "table", id="r3-in-the-scope"),
    ],
)
@_needs_table
def test_the_route_follows_the_tables_scope(no_features, name, hook, expect):
    """The restricted fill's serve follows the square fill's: the table
    where it serves the square, the shipped serve where it does not
    ("small", under the size scope)."""
    old = acc.crossing_cheb_set_min_node_pairs(hook)
    try:
        _s, _z, _w, routes = _solve(name)
        assert routes == {expect: 1}
        no_features.setenv(ROT, "1")
        solver, _z, _w, routes = _solve(name)
        assert solver._rotational_map is not None
        assert solver.rotational_symmetry_declined is None
        assert routes == {expect + "_rows": 1}
    finally:
        acc.crossing_cheb_set_min_node_pairs(old)


def test_the_feature_off_keeps_the_route(no_features):
    no_features.setenv(CHEB, "0")
    no_features.setenv(ROT, "1")
    solver, _z, _w, routes = _solve("r3")
    assert solver._rotational_map is not None and routes == {}
