"""bs2's crossing serve with its transmitted kernels from one crossing table
(`crossing_cheb` on bs2: `_crossing_cheb_inline.h`, `Memo::cheb`,
`_bspline_crossing_core.cpp`'s `crossing_serve_cheb`).

With the feature on, every fresh transmitted-kernel row bs2's crossing serve
would hand the column twin -- its direct groups, its far blocks' ACA samples,
its crossing node charges, on one radius or two -- is read from the table
instead; the quadrature, the memo order and the contraction are the shipped
serve's. One C++ route serves the nec5-bs2 executable and BSplineSolver, which
hands its matrix to it (`bspline_crossing_cheb`).

The gates, and why each is not green by construction:

* every on-test first proves the table route RAN, by the rows it served
  (`crossing_cheb_counts`, the executable's MW_EXE_TIMES line) and the
  solver's route count -- a serve that fell back to the shipped one would sit
  inside any drift and measure nothing;
* on against off within the registry's declared drift, full precision, and
  on != off (the table is not the exact fill);
* the serve does not depend on the thread count, to the bit, and a cancelled
  one leaves the matrix alone;
* a table that declines (sea water's, or one held under a forced box limit)
  leaves the matrix to the shipped serve, bit for bit;
* the executable writes the launcher's bytes with the feature on;
* on by default since 2026-12-09 (Steve, momwire#1173), within its size
  scope: a serve whose two crossing axes hold fewer quadrature-node pairs
  than `CROSSING_CHEB_MIN_NODE_PAIRS` is the shipped serve bit for bit, in
  Python and in the executable alike, and line 2 names the feature in no
  case (it is a default). The decks under the scope (rod2r, wide_sea) reach
  the table here through the scope's test hook.

Every deck here is invented (tests/data/crossing_cheb_1173).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from momwire import _aca, _crossing_fill, _features, bspline
from momwire._accel import acc

pytestmark = [
    pytest.mark.reach(9),
    pytest.mark.skipif(
        acc is None or not getattr(acc, "crossing_cheb_bs2", False),
        reason="needs the bs2 crossing_cheb core",
    ),
    pytest.mark.filterwarnings("ignore"),
]

ROOT = Path(__file__).resolve().parents[1]
DECKS = ROOT / "tests" / "data" / "crossing_cheb_1173"
SPLIT = ROOT / "scripts" / "core_split"
EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
BASIS = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p")
_needs_exe = pytest.mark.skipif(
    not EXE or BASIS != "bs2",
    reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a bs2 executable",
)

# The Python table route calls numpy's own bundled OpenBLAS where numpy does
# (`bspline._CROSSING_CHEB_BLAS`); a numpy without one (macOS, a source build)
# serves the shipped way ("no-blas", pinned below), so every test that needs
# the Python route to TAKE the table skips there, by this one reason.
_needs_table = pytest.mark.skipif(
    _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
    reason="numpy bundles no OpenBLAS: the Python table route serves the shipped way",
)

ENV = "MOMWIRE_X_CROSSING_CHEB"
OFF = {ENV: "0"}
FEATURE = _features.FEATURES["crossing_cheb"]
# hub8_one: every wire one radius (the one-radius serve); rod2r: a crossing
# node whose two sides differ (12.7 mm above, 8 mm below); the rest carry a
# thicker vertical, which takes the two-radius serve with equal sides.
# rod2r's table is the least accurate measured (2026-12-09, 2 points a box
# against the column twin, `crossing_cheb_set_check`): worst 2.58e-8,
# key-scaled, over razor2p's test_crossing_cheb_1173 BOX_BOUND of 2e-8, and
# razor2p's table on this deck reads the same 2.58e-8 (the table's, not
# bs2's); Zin still moves 1.46e-9, under the 1e-8 drift. hub8_deep 1.77e-8,
# hub8 1.03e-8. No box bound is asserted here.
TAKES = ("hub8", "hub8_one", "rod2r", "hub8_high_sigma", "hub8_deep")
# The conducting soil's table is the large one (~4,800 boxes against ~250);
# the push lane keeps one deck per serve (one radius, two equal, two unequal).
_SLOW = {"hub8_high_sigma", "hub8_deep"}
TAKES_LANED = [
    pytest.param(n, marks=pytest.mark.slow) if n in _SLOW else n for n in TAKES
]
DECLINES = "wide_sea"
# The decks under the size scope (fewer node pairs than
# `acc.crossing_cheb_min_node_pairs` and fewer plane pairs than
# `acc.crossing_cheb_min_plane_pairs`, `test_the_scope_places_each_deck`):
# their table tests lower the bound through the hook to reach the table.
UNDER_SCOPE = {"rod2r", "wide_sea"}


def _clean_env(**extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(_features.ENV_PREFIX)
        and k not in {a for f in _features.FEATURES.values() for a in f.aliases}
    }
    env.update(extra)
    return env


# The Python launcher's bs2 route in a fresh process: the printout, every
# run's full-precision Y, the solver's crossing_cheb routes and the tables'
# counts; argv[4] > 0 holds every table to that many boxes.
_PY = """
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import printout_compare as pc
from momwire import _accel, bspline
cap, pairs = int(sys.argv[4]), int(sys.argv[5])
if cap:
    _accel.acc.crossing_cheb_set_max_built(cap)
if pairs:
    _accel.acc.crossing_cheb_set_min_node_pairs(pairs)
runs = []
out = pc.python_printout(
    Path(sys.argv[2]).read_text(encoding="latin-1"), basis="bs2", runs=runs
)
d = Path(sys.argv[3])
(d / "deck.out").write_bytes(out)
np.array([np.asarray(r["y"]).ravel()[0] for r in runs]).tofile(d / "y.bin")
json.dump(
    {"routes": bspline._CROSSING_CHEB_ROUTE, "counts": _accel.acc.crossing_cheb_counts()},
    open(d / "counts.json", "w"),
)
"""


def _python(deck: Path, d: Path, env, cap: int = 0, pairs: int | None = None):
    """`pairs`: the size scope's bound for this run (the hook), by default 1
    for a deck under the scope, so its table tests reach the table."""
    if pairs is None:
        pairs = 1 if deck.stem in UNDER_SCOPE else 0
    d.mkdir(parents=True)
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            _PY,
            str(SPLIT),
            str(deck),
            str(d),
            str(cap),
            str(pairs),
        ],
        env=env,
        capture_output=True,
        check=False,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr.decode("latin-1")
    info = json.loads((d / "counts.json").read_text())
    return (d / "deck.out").read_bytes(), np.fromfile(d / "y.bin", complex), info


def _rel(y_on, y_off):
    z_on, z_off = 1.0 / y_on, 1.0 / y_off
    return float(np.max(np.abs(z_on - z_off) / np.abs(z_off)))


# --- the registry ---------------------------------------------------------------


def test_the_registry_names_bs2():
    f = FEATURE
    assert (f.reach, f.kind, f.env, f.kwarg) == (9, "native", ENV, "crossing_cheb")
    assert "bspline" in f.solvers
    # on by default since 2026-12-09, so offered (a front end can say no)
    assert f.default and f.offer
    from momwire import BSplineSolver

    assert BSplineSolver.FEATURE_SOLVER in f.solvers


def test_every_bs2_executable_carries_it():
    """momwire#2513 (Steve, 12-27): reach 9, nec42-bs2's level, so nec5-bs2
    and nec42-bs2 alike run it by default (tests/test_standalone_nec42.py
    holds nec42-bs2 to its launcher), with no family row to fall short of
    it, and the certification build no longer names it."""
    assert FEATURE.reach == _features._level("exe-nec42-bs2")
    assert FEATURE.families == ()
    assert FEATURE.reach < _features._level("exe-nec42-sinusoidal")
    header = (ROOT / "standalone" / "exe_features.h").read_text(encoding="utf-8")
    assert '{"crossing_cheb", 9, true},' in header
    for src in ("CMakeLists.txt", "momwire_razor2p.cpp"):
        text = (ROOT / "standalone" / src).read_text(encoding="utf-8")
        assert "MW_EXE_CERTIFY_CROSSING_CHEB" not in text, src


# --- the Python route -------------------------------------------------------------


@_needs_table
@pytest.mark.parametrize("name", TAKES_LANED)
def test_python_takes_the_table_within_the_drift(name, tmp_path):
    deck = DECKS / f"{name}.nec"
    off, y_off, info_off = _python(deck, tmp_path / "off", _clean_env(**OFF))
    # on: the default, nothing asked
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env())
    # it ran: one fill, its fresh rows read from the table, the corner's and
    # the out-of-extents ones from the twin
    assert info["routes"] == {"table": 1}, info
    c = info["counts"]
    assert c["fills"] == 1 and c["declined"] == 0, c
    assert c["table_rows"] > 50 * c["exact_rows"] > 0, c
    assert info_off["routes"] == {} and info_off["counts"]["fills"] == 0, info_off
    # a default is named on line 2 neither on nor off
    assert b"+crossing_cheb" not in on.split(b"\n")[1]
    assert b"+crossing_cheb" not in off.split(b"\n")[1]
    rel = _rel(y_on, y_off)
    assert 0.0 < rel <= FEATURE.drift, rel


# The sea-water ground's table would hold more boxes than a table may.
@_needs_table
@pytest.mark.slow
def test_python_declines_as_off(tmp_path):
    deck = DECKS / f"{DECLINES}.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF))
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env())
    assert info["routes"] == {"declined": 1}, info
    assert info["counts"]["declined"] == 1 and info["counts"]["fills"] == 0, info
    assert y_on.tobytes() == y_off.tobytes()
    assert on == off


@_needs_table
def test_a_forced_decline_is_the_shipped_serve(tmp_path):
    """A table held to 8 boxes declines midway through its fresh rows (rod2r's
    needs more): the boxes and counts it built are dropped before any fold, so
    the matrix is the flag-off serve's, bit for bit."""
    deck = DECKS / "rod2r.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF))
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(), cap=8)
    assert info["routes"] == {"declined": 1}, info
    assert info["counts"]["declined"] == 1 and info["counts"]["fills"] == 0, info
    assert y_on.tobytes() == y_off.tobytes()
    assert on == off


def test_no_bundled_blas_serves_the_shipped_way(monkeypatch, request):
    """Where numpy bundles no OpenBLAS (`_aca.numpy_cblas` None), the flag on
    takes the shipped serve: the route says "no-blas", no table is built,
    and Y is the flag-off Y bit for bit. Runs everywhere: the lookup is
    forced to None here, in-process.

    A process's FIRST bs2 solve is not its later ones' bits, flag or no
    flag (main too): scipy's own OpenBLAS (libscipy_openblas, not numpy's)
    loads during that solve, after `_thread_policy` has sized the pools, so
    it runs that solve on its start-up count (every core) and later solves
    on the policy's. A warm-up solve first, discarded, puts the off and on
    solves on the same pools."""
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    for k in list(os.environ):
        if k.startswith(_features.ENV_PREFIX):
            monkeypatch.delenv(k)
    monkeypatch.setattr(_aca, "numpy_cblas", lambda names: None)
    text = (DECKS / "rod2r.nec").read_text(encoding="latin-1")
    # rod2r is the small deck, under the size scope: lower the bound so the
    # serve reaches the BLAS lookup.
    bound = acc.crossing_cheb_set_min_node_pairs(1)
    request.addfinalizer(lambda: acc.crossing_cheb_set_min_node_pairs(bound))
    pc.python_printout(text, basis="bs2")
    runs_off, runs_on = [], []
    monkeypatch.setenv(ENV, "0")
    off = pc.python_printout(text, basis="bs2", runs=runs_off)
    monkeypatch.delenv(ENV)  # on: the default
    routes = dict(bspline._CROSSING_CHEB_ROUTE)
    counts = acc.crossing_cheb_counts()
    on = pc.python_printout(text, basis="bs2", runs=runs_on)
    moved = {
        k: v - routes.get(k, 0)
        for k, v in bspline._CROSSING_CHEB_ROUTE.items()
        if v != routes.get(k, 0)
    }
    assert moved == {"no-blas": 1}, moved
    after = acc.crossing_cheb_counts()
    assert (after["fills"], after["declined"]) == (counts["fills"], counts["declined"])
    y = [np.asarray(r["y"]).ravel()[0] for r in runs_off]
    y_on = [np.asarray(r["y"]).ravel()[0] for r in runs_on]
    assert np.array(y_on).tobytes() == np.array(y).tobytes()
    assert on == off


@_needs_table
def test_the_serve_does_not_depend_on_threads(monkeypatch):
    """The table route's whole serve through the binding at one and at four
    threads, to the bit: boxes are built in ascending order and every memo's
    rows are sorted before they are read, so neither the locate's thread order
    nor the team size reaches a value. A cancelled serve stops with
    SolveAborted and leaves the matrix alone."""
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    from momwire import BSplineSolver, CancelToken, SolveAborted, bspline

    seen = {}
    orig = BSplineSolver._crossing_cheb_serve

    def spy(self, ctx, a_idx, b_idx, Z):
        seen.update(solver=self, ctx=ctx, a_idx=a_idx, b_idx=b_idx, n=Z.shape[0])
        return orig(self, ctx, a_idx, b_idx, Z)

    monkeypatch.setattr(BSplineSolver, "_crossing_cheb_serve", spy)
    monkeypatch.setenv(ENV, "1")
    pc.python_printout((DECKS / "hub8.nec").read_text(encoding="latin-1"), basis="bs2")
    assert bspline._CROSSING_CHEB_ROUTE.get("table", 0) >= 1
    s, ctx = seen["solver"], seen["ctx"]
    out = []
    for threads in ("1", "4"):
        monkeypatch.setenv("MOMWIRE_THREADS", threads)
        Z = np.zeros((seen["n"], seen["n"]), dtype=complex, order="F")
        assert orig(s, ctx, seen["a_idx"], seen["b_idx"], Z)
        out.append(Z)
    assert np.count_nonzero(out[0]) > 0
    assert out[0].tobytes() == out[1].tobytes()

    tok = CancelToken()
    tok.cancel()
    monkeypatch.setattr(s, "_cancel", tok)
    Z = np.zeros((seen["n"], seen["n"]), dtype=complex, order="F")
    with pytest.raises(SolveAborted):
        orig(s, ctx, seen["a_idx"], seen["b_idx"], Z)
    assert np.count_nonzero(Z) == 0


# --- the size scope -------------------------------------------------------------


def _scope_size(ctx, a_idx, b_idx):
    """The size scope's two counts from the Python axes: the quadrature nodes
    `_crossing_fill.axis_data` lays on the above segments times those on the
    below ones, and the same over the segments with an end on the plane."""

    def axis(idx):
        ax = _crossing_fill.axis_data(ctx, idx)
        plane = 0
        for s in idx:
            ends = (ctx.geom.seg_l[s][2], ctx.geom.seg_r[s][2])
            if any(abs(z - ctx.ground_z) < _crossing_fill._PLANE_TOL for z in ends):
                plane += _crossing_fill._nodes_of(ax, [s]).size
        return len(ax["w"]), plane

    (na, pa), (nb, pb) = axis(a_idx), axis(b_idx)
    return na * nb, pa * pb


# hub8: over the scope on both counts; rod2r_field on its node pairs alone,
# hub3 on its plane pairs alone (three radials sloping through the plane);
# rod2r under both.
@_needs_table
@pytest.mark.parametrize("name", ("hub8", "rod2r", "rod2r_field", "hub3"))
def test_the_scope_places_each_deck(name, monkeypatch):
    """The C++ route's measure is the Python axes' own (`_scope_size`). Each
    deck lands on the side of the bounds its route took -- the table over
    either, "small" under both -- which holds the C++ counts (`cheb_size`)
    to the Python ones at the place they matter."""
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    from momwire import BSplineSolver

    for k in list(os.environ):
        if k.startswith(_features.ENV_PREFIX):
            monkeypatch.delenv(k)
    seen = {}
    orig = BSplineSolver._crossing_cheb_serve

    def spy(self, ctx, a_idx, b_idx, Z):
        seen["size"] = _scope_size(ctx, a_idx, b_idx)
        before = dict(bspline._CROSSING_CHEB_ROUTE)
        served = orig(self, ctx, a_idx, b_idx, Z)
        seen["route"] = {
            k: v - before.get(k, 0)
            for k, v in bspline._CROSSING_CHEB_ROUTE.items()
            if v != before.get(k, 0)
        }
        return served

    monkeypatch.setattr(BSplineSolver, "_crossing_cheb_serve", spy)
    pc.python_printout(
        (DECKS / f"{name}.nec").read_text(encoding="latin-1"), basis="bs2"
    )
    pairs, plane = seen["size"]
    over_pairs = pairs >= acc.crossing_cheb_min_node_pairs
    over_plane = plane >= acc.crossing_cheb_min_plane_pairs
    assert (over_pairs, over_plane) == {
        "hub8": (True, True),
        "rod2r": (False, False),
        "rod2r_field": (True, False),
        "hub3": (False, True),
    }[name], seen
    under = not (over_pairs or over_plane)
    assert under == (name in UNDER_SCOPE), seen
    assert seen["route"] == ({"small": 1} if under else {"table": 1}), seen


@_needs_table
def test_python_under_the_scope_is_the_shipped_serve(tmp_path):
    """rod2r by default: the serve is under the size scope, so no table is
    built ("small") and Y and the printout are the flag-off ones, bit for
    bit."""
    deck = DECKS / "rod2r.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF), pairs=0)
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(), pairs=0)
    assert info["routes"] == {"small": 1}, info
    c = info["counts"]
    assert (c["small"], c["fills"], c["declined"], c["boxes"]) == (1, 0, 0, 0), c
    assert y_on.tobytes() == y_off.tobytes()
    assert on == off


# --- the executable --------------------------------------------------------------


def _run(prog, deck: Path, d: Path, env):
    d.mkdir(parents=True)
    shutil.copy(deck, d / "deck.nec")
    r = subprocess.run(
        [prog, "deck.nec", "deck.out"],
        cwd=d,
        env=env,
        capture_output=True,
        check=False,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr
    return (d / "deck.out").read_bytes(), r.stderr.decode("latin-1")


def _times(stderr: str) -> dict:
    line = [s for s in stderr.splitlines() if s.startswith("cxx: crossing_cheb fills")]
    assert line, stderr
    f = line[-1].replace(",", "").split()
    return {
        "fills": int(f[3]),
        "declined": int(f[5]),
        "table": int(f[8]),
        "twin": int(f[11]),
        "small": int(f[13]),
    }


def _y(d: Path) -> np.ndarray:
    return np.array(
        [np.fromfile(p, dtype=complex)[0] for p in sorted(d.glob("*_y.bin"))]
    )


# rod2r_field: rod2r's two unequal radii with a radial field, over the size
# scope, so the executable (which has no hook) takes the table on it.
@_needs_exe
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="macOS: the bs2 serve declines the table, as numpy's no-blas Python route does",
)
@pytest.mark.parametrize("name", ("hub8", "rod2r_field"))
def test_exe_takes_the_table_within_the_drift(name, tmp_path):
    deck = DECKS / f"{name}.nec"
    a_off, a_on = tmp_path / "a_off", tmp_path / "a_on"
    a_off.mkdir()
    a_on.mkdir()
    off, err_off = _run(
        EXE,
        deck,
        tmp_path / "off",
        _clean_env(**OFF, MW_EXE_TIMES="1", MW_EXE_ARRAYS=str(a_off)),
    )
    # on: the default, nothing asked
    on, err = _run(
        EXE,
        deck,
        tmp_path / "on",
        _clean_env(MW_EXE_TIMES="1", MW_EXE_ARRAYS=str(a_on)),
    )
    t = _times(err)
    assert t["fills"] == 1 and t["declined"] == 0 and t["table"] > 50 * t["twin"] > 0, t
    assert _times(err_off)["fills"] == 0
    assert b"+crossing_cheb" not in on.split(b"\n")[1]
    assert on.split(b"\n")[1] == off.split(b"\n")[1]
    rel = _rel(_y(a_on), _y(a_off))
    assert 0.0 < rel <= FEATURE.drift, rel


@_needs_exe
def test_exe_under_the_scope_is_the_shipped_serve(tmp_path):
    """rod2r is under the size scope: the executable builds no table by
    default, and its printout is the flag-off one, byte for byte, and the
    launcher's."""
    deck = DECKS / "rod2r.nec"
    off, _ = _run(EXE, deck, tmp_path / "off", _clean_env(**OFF))
    on, err = _run(EXE, deck, tmp_path / "on", _clean_env(MW_EXE_TIMES="1"))
    t = _times(err)
    assert (t["fills"], t["declined"], t["table"], t["small"]) == (0, 0, 0, 1), t
    assert on == off
    ref, _, info = _python(deck, tmp_path / "py", _clean_env(), pairs=0)
    assert on == ref
    # a numpy with no bundled OpenBLAS (`_needs_table`) declines before the
    # C++ serve sizes the deck
    has_blas = _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is not None
    assert info["routes"] == ({"small": 1} if has_blas else {"no-blas": 1}), info


@_needs_exe
@_needs_table
@pytest.mark.parametrize("name", ("hub8", "hub8_one", "rod2r_field"))
def test_exe_is_the_launcher_byte_for_byte(name, tmp_path):
    env = _clean_env(MW_EXE_TIMES="1")
    exe, err = _run(EXE, DECKS / f"{name}.nec", tmp_path / "exe", env)
    ref, _, info = _python(DECKS / f"{name}.nec", tmp_path / "py", env)
    assert exe == ref
    t = _times(err)
    assert (t["fills"], t["declined"]) == (1, 0), t
    assert info["routes"] == {"table": 1}, info
