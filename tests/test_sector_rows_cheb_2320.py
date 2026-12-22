"""bs2's crossing table serves a sector route's restricted rows (momwire#2320).

A sector route (`rotational_symmetry`, `partial_rotational_symmetry`) fills
the rows of one sector. Its crossing serve used to take the shipped per-pair
route there, whose cost does not shrink with the rows, so the variable
declined the route wherever the table served the square fill (momwire#2316).
The table now serves the rows too: it builds what the square fill's call
sequence would have built (`CrossingCheb::preload`), so a box's nodes are
the square fill's, then forms only the entries a kept row reads. Under
`pair_reuse` the rows take the UNKEYED table (momwire#2322): a keyed class
map is built over the rows asked, so a restricted fill reads none.

The gates, and why each is not green by construction:

* the rows are the square serve's, bit for bit, on Linux: inside the
  route's own fill (the production seam, `_crossing_cheb_serve`), every
  restricted serve is checked against the unkeyed square serve of the same
  Z rows, with and without `pair_reuse`;
  the check counts the serves it saw and asserts the serve moved Z, and the
  route counter says "table_rows" took them;
* adversarial: with the table's replay off (`crossing_cheb_set_preload`) a
  deck whose boxes the replay decides fails the bit check, so the check
  reads the bits the replay exists for; with the table moved out of scope
  the restricted fill counts "small_rows" and no serve is checked;
* the route's port Z is the default (square table) solve's within the
  table's registry drift;
* the variable takes the route where the table serves, with or without
  `pair_reuse` (the route counted, no decline).

Every deck is invented: tests/data/symmetry_cheb_2316 (r2, r3, r6h) and
tests/data/symmetry_rows_2320 (scratch/2318-rest/gen.py, 16 and 32 radials,
`h` adding a flat two-arm head).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _aca, _features, bspline
from momwire._accel import acc
from momwire.deck import build_solver, parse

DATA = Path(__file__).resolve().parent / "data"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
REUSE = "MOMWIRE_X_PAIR_REUSE"
# `crossing_cheb`'s registry drift (|dZ|/|Z| against off)
DRIFT = _features.FEATURES["crossing_cheb"].drift

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(acc is None, reason="needs the accelerator"),
    # the table route needs numpy's own OpenBLAS (`bspline._CROSSING_CHEB_BLAS`)
    pytest.mark.skipif(
        _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
        reason="numpy bundles no OpenBLAS: the Python table route serves the shipped way",
    ),
]
_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="bit identity is Linux's contract alone"
)


def _deck(name):
    for sub in ("symmetry_cheb_2316", "symmetry_rows_2320"):
        p = DATA / sub / f"{name}.nec"
        if p.exists():
            return p.read_text()
    raise FileNotFoundError(name)


@pytest.fixture
def no_features(monkeypatch):
    """Every feature variable (and alias) unset."""
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside (`BSplineSolver._feed_break_engages_exact_kernel`); the
    # route's own machinery is pinned here on the flag-off basis
    # (tests/test_feed_break_routes_2407.py holds the step aside).
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    return monkeypatch


def _solve(name, before_solve=None):
    """`(solver, port Z, crossing_cheb routes this solve took)`;
    `before_solve(solver)` runs between construction and the solve."""
    before = dict(bspline._CROSSING_CHEB_ROUTE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = build_solver(parse(_deck(name)), basis="bs2").solver
        if before_solve is not None:
            before_solve(solver)
        y = np.array(solver.compute_port_solution().y)
    routes = {
        k: v - before.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    return solver, np.linalg.inv(y), routes


def _checked(monkeypatch):
    """Wrap the production seam: each restricted serve's kept rows are also
    folded by the UNKEYED square serve (`cross_keyed` off, what a restricted
    fill takes under `pair_reuse`, momwire#2322) into a square copy of those
    Z rows, and the two are compared. Returns the list each check appends
    to."""
    orig = bspline.BSplineSolver._crossing_cheb_serve
    seen = []

    def checked(self, ctx, a_idx, b_idx, Z, z_rows=None):
        if z_rows is None:
            return orig(self, ctx, a_idx, b_idx, Z)
        kept = np.flatnonzero(z_rows >= 0)
        sq = np.zeros((z_rows.size, z_rows.size), dtype=complex)
        sq[kept] = Z[z_rows[kept]]
        before = sq[kept].copy()
        square = orig(self, ctx._replace(cross_keyed=False), a_idx, b_idx, sq)
        served = orig(self, ctx, a_idx, b_idx, Z, z_rows=z_rows)
        if served and square:
            seen.append(
                {
                    "same": bool(np.array_equal(Z[z_rows[kept]], sq[kept])),
                    "moved": not np.array_equal(before, sq[kept]),
                    "kept": int(kept.size),
                }
            )
        return served

    monkeypatch.setattr(bspline.BSplineSolver, "_crossing_cheb_serve", checked)
    return seen


# (deck, variable, sectors); the 32-radial pair are the slow lane's
DECKS = [
    pytest.param("r3", ROT, 3, id="r3-rotational"),
    pytest.param("r6h", PARTIAL, 4, id="r6h-partial", marks=pytest.mark.reach(1)),
    pytest.param("r16", ROT, 16, id="r16-rotational"),
    pytest.param("r16h", ROT, 2, id="r16h-rotational"),
    pytest.param("r16h", PARTIAL, 4, id="r16h-partial", marks=pytest.mark.reach(1)),
    pytest.param(
        "r32",
        PARTIAL,
        32,
        id="r32-partial",
        marks=[pytest.mark.reach(1), pytest.mark.slow],
    ),
    pytest.param("r32h", ROT, 2, id="r32h-rotational", marks=pytest.mark.slow),
]


@_linux
@pytest.mark.parametrize("name, var, sectors", DECKS)
def test_the_rows_are_the_square_serves(no_features, name, var, sectors):
    seen = _checked(no_features)
    no_features.setenv(var, "1")
    solver, _z, routes = _solve(name)
    assert solver._rotational_map is not None
    assert solver._rotational_map.n_sectors == sectors
    # one restricted serve, the table's, plus the check's own square serve
    assert routes == {"table_rows": 1, "table": 1}
    assert len(seen) == 1 and seen[0]["moved"] and seen[0]["kept"] > 0
    assert seen[0]["same"], "the restricted table's rows moved off the square serve's"


@_linux
def test_the_check_reads_the_replays_bits(no_features):
    """With the replay off the table builds a restricted fill's boxes in its
    own calls; on r16h's C2v reading one box's nodes then move in the last
    bits (3.9e-21 of Z), which the check must see."""
    seen = _checked(no_features)
    no_features.setenv(PARTIAL, "1")
    old = acc.crossing_cheb_set_preload(False)
    try:
        _s, _z, routes = _solve("r16h")
    finally:
        acc.crossing_cheb_set_preload(old)
    assert routes == {"table_rows": 1, "table": 1}
    assert len(seen) == 1 and not seen[0]["same"]


def test_out_of_scope_no_serve_is_checked(no_features):
    """The table moved out of its scope: the restricted fill counts
    "small_rows" (the shipped serve) and the check sees no table serve."""
    seen = _checked(no_features)
    no_features.setenv(ROT, "1")
    old = acc.crossing_cheb_set_min_node_pairs(1 << 40)
    try:
        solver, _z, routes = _solve("r3")
    finally:
        acc.crossing_cheb_set_min_node_pairs(old)
    assert solver._rotational_map is not None
    assert "table_rows" not in routes and routes.get("small_rows") == 1
    assert seen == []


@pytest.mark.parametrize(
    "name, var",
    [
        pytest.param("r3", ROT, id="r3-rotational"),
        pytest.param("r6h", PARTIAL, id="r6h-partial", marks=pytest.mark.reach(1)),
        pytest.param("r16", ROT, id="r16-rotational"),
        pytest.param("r16h", PARTIAL, id="r16h-partial", marks=pytest.mark.reach(1)),
    ],
)
def test_the_route_answers_within_the_tables_drift(no_features, name, var):
    _s, z_default, routes_default = _solve(name)
    assert routes_default == {"table": 1}
    no_features.setenv(var, "1")
    solver, z_route, routes = _solve(name)
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_declined is None
    assert routes == {"table_rows": 1}
    rel = float(np.max(np.abs(z_route - z_default)) / np.max(np.abs(z_default)))
    assert rel < DRIFT


def test_under_the_scope_the_route_serves_as_before(no_features):
    """r2 is under the table's size scope: its square fill takes the
    shipped serve, and so does the route's restricted one."""
    _s, _z, routes = _solve("r2")
    assert routes == {"small": 1}
    no_features.setenv(ROT, "1")
    solver, _z, routes = _solve("r2")
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_declined is None
    assert routes == {"small_rows": 1}


@pytest.mark.parametrize("reuse", [False, True], ids=["alone", "pair-reuse"])
def test_the_variable_takes_the_route(no_features, reuse):
    """The variable takes the route where the rows table serves it, with or
    without `pair_reuse`: under it the restricted fill takes the unkeyed
    table (momwire#2322), and the route is the faster solve on every deck
    measured (scratch/2322-reuse-sym)."""
    if reuse:
        no_features.setenv(REUSE, "1")
    no_features.setenv(ROT, "1")
    solver, _z, routes = _solve("r16")
    assert solver._reuse_on is reuse
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_declined is None
    assert routes == {"table_rows": 1}


# (deck, variable); the 32-radial pair are the slow lane's
REUSE_DECKS = [
    pytest.param("r3", ROT, id="r3-rotational"),
    pytest.param("r16", ROT, id="r16-rotational"),
    pytest.param("r16h", PARTIAL, id="r16h-partial", marks=pytest.mark.reach(1)),
    pytest.param(
        "r32", PARTIAL, id="r32-partial", marks=[pytest.mark.reach(1), pytest.mark.slow]
    ),
    pytest.param("r32h", ROT, id="r32h-rotational", marks=pytest.mark.slow),
]


@_linux
@pytest.mark.parametrize("name, var", REUSE_DECKS)
def test_under_pair_reuse_the_rows_are_the_unkeyed_square_serves(
    no_features, name, var
):
    """Under `pair_reuse` the restricted serve is the unkeyed square serve's
    rows, bit for bit (momwire#2322), checked inside the route's own fill."""
    no_features.setenv(REUSE, "1")
    seen = _checked(no_features)
    no_features.setenv(var, "1")
    solver, _z, routes = _solve(name)
    assert solver._reuse_on and solver._rotational_map is not None
    assert routes == {"table_rows": 1, "table": 1}
    assert len(seen) == 1 and seen[0]["moved"] and seen[0]["kept"] > 0
    assert seen[0]["same"], "the restricted table's rows moved off the square serve's"
