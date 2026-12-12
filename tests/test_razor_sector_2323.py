"""razor2p on the sector routes, the sector fill served by its crossing
table (momwire#2323).

`rotational_symmetry` and `partial_rotational_symmetry` take razor2p
through the harmonic reading and the mirror group (`_razor_sector`): one
sector's rows (or the representatives') filled, the blocks solved. An
acceleration only: the same deck, the same answer within the switches'
drift. razor2p's crossing table (`_crossing_cheb_terms`,
`razor_crossing_cheb`) serves the restricted rows. A sector's rows ask the
table for the same boxes, in the same calls, as the whole deck's, by the
symmetry itself, so the route marks its own rows alone (`replay=False`) and
each kept row is still the square fill's bit for bit -- held here on every
deck below, as it was measured on every invented radial field; rows that
are no sector keep the replay of every square-fill mark, which is what
makes them exact.

The gates, and why each is not green by construction:

* the rows are the square serve's, bit for bit, on Linux: inside the
  route's own fill (the production seam, `_crossing_cheb_terms`), every
  restricted serve is checked against the square serve of the same Z rows;
  the check counts the serves it saw and asserts the serve moved Z, and the
  route counter says "table_rows" took them;
* adversarial: with the table's replay off (`crossing_cheb_set_preload`) a
  deck whose boxes the replay decides fails the bit check, and with the
  rows serve absent from the accelerator the restricted fill counts
  "restricted" and no serve is checked;
* the route's port Z is the default (square table) solve's within the
  switches' registry drift, `pair_reuse` with it within drift of
  `pair_reuse` alone;
* the tents: a hub whose first listed end is a sector wire is served,
  re-referenced to its mast (momwire#1251, test_razor_sector_hubs_1251);
* the cost rule: the variable takes the route on every deck measured
  (`RazorSolver._sector_route_slower`).

Every deck is invented: tests/data/symmetry_cheb_2316 (r2, r3, r6h) and
tests/data/symmetry_rows_2320 (16 and 32 radials, `h` adding a flat
two-arm head), driven through the NEC-5 drop-in (`render`, razor2p's user
path: its nec5 quadrature is what the table route tests on).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _features, _razor_sector, razor
from momwire._accel import acc
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

DATA = Path(__file__).resolve().parent / "data"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
REUSE = "MOMWIRE_X_PAIR_REUSE"
DRIFT = _features.FEATURES["rotational_symmetry"].drift

pytestmark = [
    pytest.mark.reach(4),
    pytest.mark.skipif(acc is None, reason="needs the accelerator"),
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
    return monkeypatch


def _solve(monkeypatch, text):
    """`(solver, port Z, crossing-table routes, printout)` of razor2p's
    drop-in solve of `text`."""
    got = {}
    solver_for, port_solution = _serve._solver_for, _serve._port_solution

    def solver_seen(*a, **k):
        got["s"] = solver_for(*a, **k)
        return got["s"]

    def y_seen(solver, shared):
        r = port_solution(solver, shared)
        got["y"] = np.array(r.y)
        return r

    monkeypatch.setattr(_serve, "_solver_for", solver_seen)
    monkeypatch.setattr(_serve, "_port_solution", y_seen)
    before = dict(razor._CROSSING_CHEB_ROUTE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = render(text, basis="razor2p")
    routes = {
        k: v - before.get(k, 0)
        for k, v in razor._CROSSING_CHEB_ROUTE.items()
        if v != before.get(k, 0)
    }
    monkeypatch.setattr(_serve, "_solver_for", solver_for)
    monkeypatch.setattr(_serve, "_port_solution", port_solution)
    return got["s"], np.linalg.inv(got["y"]), routes, out


def _checked(monkeypatch):
    """Wrap the production seam: each restricted serve's kept rows are also
    served square into a square copy of those Z rows, and the two compared.
    Returns the list each check appends to. The seam is the Python
    restricted fill's, so the C++ rows (momwire#2351, which hold the same
    bits: test_buried_rows_cxx_2351) are set aside."""
    monkeypatch.setattr(razor, "_BURIED_ROWS_CXX", False)
    orig = razor.RazorSolver._crossing_cheb_terms
    seen = []

    def checked(self, geom, k, Z, z_of):
        if z_of is None:
            return orig(self, geom, k, Z, z_of)
        kept = np.flatnonzero(z_of >= 0)
        n = z_of.size
        sq = np.zeros((n, n), dtype=complex, order="F")
        sq[kept] = Z[z_of[kept]]
        before = sq[kept].copy()
        square = orig(self, geom, k, sq, None)
        served = orig(self, geom, k, Z, z_of)
        if served and square:
            seen.append(
                {
                    "same": bool(np.array_equal(Z[z_of[kept]], sq[kept])),
                    "moved": not np.array_equal(before, sq[kept]),
                    "kept": int(kept.size),
                }
            )
        return served

    monkeypatch.setattr(razor.RazorSolver, "_crossing_cheb_terms", checked)
    return seen


def _no_cost_rule(monkeypatch):
    """The cost rule set aside (`_sector_route_slower`), so the small decks
    still exercise the route they would decline: r3 and r6h, whose fills
    are seconds-cheap and whose tents and table rows are the cases worth
    checking bit for bit."""
    monkeypatch.setattr(razor, "_SECTOR_MIN_TABLE_SEGMENTS", 0)


# (deck, variable, sectors, mirror group); the 32-radial pair are the slow
# lane's
DECKS = [
    pytest.param("r3", ROT, 3, None, id="r3-rotational"),
    pytest.param("r3", PARTIAL, 3, None, id="r3-partial", marks=pytest.mark.reach(1)),
    pytest.param("r6h", ROT, 2, None, id="r6h-rotational"),
    pytest.param(
        "r6h", PARTIAL, 4, "C2v", id="r6h-partial", marks=pytest.mark.reach(1)
    ),
    pytest.param("r16", ROT, 16, None, id="r16-rotational"),
    pytest.param("r16h", ROT, 2, None, id="r16h-rotational"),
    pytest.param(
        "r16h", PARTIAL, 4, "C2v", id="r16h-partial", marks=pytest.mark.reach(1)
    ),
    pytest.param("r32", ROT, 32, None, id="r32-rotational", marks=pytest.mark.slow),
    pytest.param(
        "r32h",
        PARTIAL,
        4,
        "C2v",
        id="r32h-partial",
        marks=[pytest.mark.reach(1), pytest.mark.slow],
    ),
]


@_linux
@pytest.mark.parametrize("name, var, sectors, group", DECKS)
def test_the_rows_are_the_square_serves(no_features, name, var, sectors, group):
    _no_cost_rule(no_features)
    seen = _checked(no_features)
    no_features.setenv(var, "1")
    runs = dict(_razor_sector.RUNS)
    solver, _z, routes, _out = _solve(no_features, _deck(name))
    smap = solver._rotational_map
    assert smap is not None and smap.n_sectors == sectors
    assert (None if smap.group is None else smap.group.name) == group
    reading = "harmonic" if group is None else "mirror"
    assert _razor_sector.RUNS[reading] == runs[reading] + 1
    # one restricted serve, the table's, plus the check's own square serve
    assert routes == {"table_rows": 1, "table": 1}
    assert len(seen) == 1 and seen[0]["moved"] and seen[0]["kept"] > 0
    assert seen[0]["same"], "the restricted table's rows moved off the square serve's"


@_linux
@pytest.mark.parametrize("replay", [True, False], ids=["replay", "no-replay"])
def test_the_check_reads_the_replays_bits(no_features, replay):
    """The replay is what makes a restricted serve exact. A sector's rows
    ask the table for the same boxes as the whole deck's (by the symmetry
    itself), so on the routes' rows it is redundant; on rows that are no
    sector -- one stub and its radial of r16h -- the kept rows alone mark
    fewer boxes, built in other calls, and their nodes move the last bits
    (a few 1e-15 of Z). The seam check, fed that fill through the same
    `_compute_Z_operator(rows=, compact=True)` the routes call, must see it."""
    solver, _z, _routes, _out = _solve(no_features, _deck("r16h"))
    seen = _checked(no_features)
    geom = solver._build_geometry()
    off = np.asarray(geom["seg_offsets"])
    rows = np.arange(off[1], off[3], dtype=np.int64)
    old = acc.crossing_cheb_set_preload(replay)
    try:
        solver._compute_Z_operator(geom, rows=rows, compact=True)
    finally:
        acc.crossing_cheb_set_preload(old)
    assert len(seen) == 1 and seen[0]["moved"]
    assert seen[0]["same"] is replay


def test_the_routes_fill_marks_its_own_rows(no_features):
    """The route's one fill asks the table for its own rows' marks alone
    (`replay=False`, `RazorSolver._table_replay_kw`): proven at the binding,
    so a route that silently replayed again would fail here, while
    `test_the_rows_are_the_square_serves` holds its rows to the square
    serve's bits."""
    if not hasattr(acc, "razor_crossing_cheb_rows_noreplay"):
        pytest.skip("the accelerator's rows serve always replays")
    _no_cost_rule(no_features)
    calls = []
    orig = acc.razor_crossing_cheb

    def spy(*a, **kw):
        calls.append({k: kw[k] for k in ("z_rows", "replay") if k in kw})
        return orig(*a, **kw)

    no_features.setattr(acc, "razor_crossing_cheb", spy)
    # the Python restricted fill's call (the C++ rows' twin of this check is
    # test_buried_rows_cxx_2351's)
    no_features.setattr(razor, "_BURIED_ROWS_CXX", False)
    no_features.setenv(ROT, "1")
    solver, _z, routes, _out = _solve(no_features, _deck("r16"))
    assert solver._rotational_map is not None
    assert routes == {"table_rows": 1}
    restricted = [c for c in calls if "z_rows" in c]
    assert len(restricted) == 1 and restricted[0]["replay"] is False
    # and the flag does not outlive the route's fill
    assert solver._table_replay is True


@_linux
def test_rows_that_are_no_sector_need_the_replay(no_features):
    """The `replay=False` argument reaches the table: on rows that are no
    sector (one stub and its radial of r16h, as in
    `test_the_check_reads_the_replays_bits`) a fill asked for no replay is
    off the square serve's bits, exactly as with the replay hook off."""
    if not hasattr(acc, "razor_crossing_cheb_rows_noreplay"):
        pytest.skip("the accelerator's rows serve always replays")
    solver, _z, _routes, _out = _solve(no_features, _deck("r16h"))
    seen = _checked(no_features)
    geom = solver._build_geometry()
    off = np.asarray(geom["seg_offsets"])
    rows = np.arange(off[1], off[3], dtype=np.int64)
    solver._table_replay = False
    try:
        solver._compute_Z_operator(geom, rows=rows, compact=True)
    finally:
        del solver._table_replay
    assert len(seen) == 1 and seen[0]["moved"]
    assert seen[0]["same"] is False


def test_without_the_rows_serve_no_serve_is_checked(no_features):
    """The accelerator without the rows serve: the restricted fill counts
    "restricted" (razor's own cross terms) and the check sees no serve."""
    _no_cost_rule(no_features)
    seen = _checked(no_features)
    no_features.setenv(ROT, "1")
    no_features.delattr(acc, "razor_crossing_cheb_rows_2323")
    solver, _z, routes, _out = _solve(no_features, _deck("r3"))
    assert solver._rotational_map is not None
    # the restricted fill's own cross terms, and the check's square serve
    assert routes == {"restricted": 1, "table": 1}
    assert seen == []


@pytest.mark.parametrize(
    "name, var, reuse",
    [
        pytest.param("r3", ROT, False, id="r3-rotational"),
        pytest.param(
            "r6h", PARTIAL, False, id="r6h-partial", marks=pytest.mark.reach(1)
        ),
        pytest.param("r16", ROT, False, id="r16-rotational"),
        pytest.param(
            "r16h", PARTIAL, False, id="r16h-partial", marks=pytest.mark.reach(1)
        ),
        pytest.param("r16", ROT, True, id="r16-rotational-pair-reuse"),
        pytest.param(
            "r16h",
            PARTIAL,
            True,
            id="r16h-partial-pair-reuse",
            marks=pytest.mark.reach(1),
        ),
    ],
)
def test_the_route_answers_within_drift(no_features, name, var, reuse):
    """The route against the default solve (or, with `pair_reuse`, against
    `pair_reuse` alone): port Z within the switches' drift, the table
    serving both, and line 2 stamping the switch."""
    _no_cost_rule(no_features)
    if reuse:
        no_features.setenv(REUSE, "1")
    _s, z_ref, routes_ref, _out = _solve(no_features, _deck(name))
    assert routes_ref == {"table": 1}
    no_features.setenv(var, "1")
    solver, z_route, routes, out = _solve(no_features, _deck(name))
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_declined is None
    assert routes == {"table_rows": 1}
    rel = float(np.max(np.abs(z_route - z_ref)) / np.max(np.abs(z_ref)))
    assert rel < DRIFT
    stamp = "+partial_rotational_symmetry" if var == PARTIAL else "+rotational_symmetry"
    line2 = out.splitlines()[1]
    # A long stamp gives way before the basis (momwire#2324): past the first
    # `+name`, the names become one "+..." when the line runs out of room.
    assert stamp in line2 or "+..." in line2, line2
    assert " razor2p " in line2, line2


def test_under_the_scope_the_route_serves_as_before(no_features):
    """r2 is under the table's size scope: its square fill takes razor's
    own cross terms, and so does the route's restricted one."""
    _s, z_ref, routes, _out = _solve(no_features, _deck("r2"))
    assert routes == {"small": 1}
    no_features.setenv(ROT, "1")
    solver, z_route, routes, _out = _solve(no_features, _deck("r2"))
    assert solver._rotational_map is not None
    assert routes == {"small_rows": 1}
    assert float(np.max(np.abs(z_route - z_ref)) / np.max(np.abs(z_ref))) < DRIFT


def _mast_last(text):
    """`text` with the mast's GW card moved after the radials' (its tag
    kept), so the hub's first listed end is a radial's."""
    lines = text.splitlines()
    gw = [i for i, ln in enumerate(lines) if ln.startswith("GW")]
    mast = lines[gw[0]]
    del lines[gw[0]]
    last = max(i for i, ln in enumerate(lines) if ln.startswith("GW"))
    lines.insert(last + 1, mast)
    return "\n".join(lines) + "\n"


def test_a_hub_spelled_from_a_radial_is_served(no_features):
    """razor's hub tents run from the junction's first listed end. With the
    radials listed before the mast that is a radial, whose through-currents
    no rotation permutes: the route re-references the hub to the mast
    (`_razor_sector.Hubs`, momwire#1251) and serves, the restricted table
    with it. The answer gates are test_razor_sector_hubs_1251's."""
    _no_cost_rule(no_features)
    text = _mast_last(_deck("r3"))
    _s, z_ref, _routes, _out = _solve(no_features, text)
    no_features.setenv(ROT, "1")
    hubs = _razor_sector.RUNS["hubs"]
    solver, z, routes, _out = _solve(no_features, text)
    assert solver._rotational_map is not None
    assert solver.rotational_symmetry_declined is None
    assert _razor_sector.RUNS["hubs"] == hubs + 1
    assert routes == {"table_rows": 1}
    assert float(np.max(np.abs(z - z_ref)) / np.max(np.abs(z_ref))) < 1e-9


def test_the_cost_rule_threshold():
    # measured: 148 segments the slower (r6h), 168 the faster (8 radials),
    # both before and after the route's table marked its own rows alone
    assert razor._SECTOR_MIN_TABLE_SEGMENTS == 160


@pytest.mark.parametrize(
    "name, var",
    [
        pytest.param("r3", ROT, id="r3-rotational"),
        pytest.param("r6h", ROT, id="r6h-rotational"),
        pytest.param("r6h", PARTIAL, id="r6h-partial", marks=pytest.mark.reach(1)),
    ],
)
def test_the_cost_rule_declines_a_small_table_deck(no_features, name, var):
    """Measured the slower (scratch/2323-razor-sym/rzrep t2b_small): r3
    0.97x, r6h 0.98x, and 0.87x under partial. The table serves their square
    fill and they are under 160 segments, so the variable declines: dense,
    to the bit, and the note says why."""
    _s, z_ref, _routes, out_ref = _solve(no_features, _deck(name))
    no_features.setenv(var, "1")
    solver, z, routes, out = _solve(no_features, _deck(name))
    assert solver._crossing_table_serves()
    assert solver._rotational_map is None
    assert "faster whole than one sector" in solver.rotational_symmetry_declined
    assert routes == {"table": 1}
    assert np.array_equal(z, z_ref)
    feature = "partial_rotational_symmetry" if var == PARTIAL else "rotational_symmetry"
    assert out.splitlines()[2].startswith(f" momwire: {feature} not used - ")


@pytest.mark.parametrize("reuse", [False, True], ids=["alone", "pair-reuse"])
def test_the_cost_rule_takes_the_route(no_features, reuse):
    """Measured the faster: 16 buried radials (312 segments) 1.43x (1.23x
    before the route marked its own rows), 1.26x with `pair_reuse` then
    (the rows table serves the restricted fill unkeyed);
    a deck under the table's size scope (r2, 1.03x) keeps the route too
    (`test_under_the_scope_the_route_serves_as_before`)."""
    if reuse:
        no_features.setenv(REUSE, "1")
    no_features.setenv(ROT, "1")
    solver, _z, routes, _out = _solve(no_features, _deck("r16"))
    assert solver._crossing_table_serves()
    assert solver._sector_route_slower() is None
    assert solver._rotational_map is not None
    assert routes == {"table_rows": 1}


def test_under_the_scope_the_cost_rule_is_not_asked(no_features):
    no_features.setenv(ROT, "1")
    solver, _z, _routes, _out = _solve(no_features, _deck("r2"))
    assert not solver._crossing_table_serves()
    assert solver._sector_route_slower() is None


def test_the_executables_carry_no_symmetry():
    """The standalone executables carry no sector route for any solver: no
    `EXE_FEATURES` row in standalone/momwire_razor2p.cpp names a symmetry
    switch, which razor2p's registry rows now list."""
    src = (
        Path(__file__).resolve().parents[1] / "standalone" / "momwire_razor2p.cpp"
    ).read_text(encoding="utf-8")
    start = src.index("EXE_FEATURES")
    table = src[start : src.index("};", start)]
    for name in ("rotational_symmetry", "partial_rotational_symmetry"):
        assert "razor" in _features.FEATURES[name].solvers
        assert _features.FEATURES[name].kind == "python"
        assert f'"{name}"' not in table
