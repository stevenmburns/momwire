"""razor2p's cross blocks from one crossing table and a direct contraction
(`crossing_cheb`: `_crossing_cheb_inline.h`, `_razor_crossing_core.cpp`).

With the feature on, the above x below cross blocks and the crossing node
charges read every (test node, source node) pair from one table per fill --
the six transmitted kernels, their singular part out and the above-ground ray
divided out, interpolated on boxes sized by distance and by the soil's
1 / |k_m|, every node the column twin's -- and contract it at once. One C++
route serves the nec5-razor2p executable and RazorSolver, which hands its
matrix to it (`razor_crossing_cheb`).

The gates, and why each is not green by construction:

* every on-test first proves the table route RAN, by the rows it served
  (`crossing_cheb_counts`, the executable's MW_EXE_TIMES line) and the
  solver's route count -- a fill that fell back to the shipped terms would
  sit inside any drift and measure nothing;
* on against off within the registry's declared drift, full precision, and
  on != off (the table is not the exact fill);
* every built box against the column twin at interior points that are no
  node (`crossing_cheb_set_check`), on an ordinary, a conducting (0.5 S/m)
  and a deep (legs to 1.5 m) soil -- the three regimes the box sizing is for;
* the table's cross terms do not depend on the thread count, to the bit;
* a ground whose table would be too large declines it, and the fill is the
  flag-off fill bit for bit;
* the executable writes the launcher's bytes with the feature on;
* on by default since 2026-12-09 (Steve, momwire#1173), within its size
  scope (`ni_eval::CROSSING_CHEB_MIN_NODE_PAIRS`): a fill under it is the
  shipped fill bit for bit, in Python and in the executable alike, and line
  2 names the feature in no case (it is a default). The Python tests reach
  the table on the decks under the scope (wide_sea) through the scope's
  test hook; the executable, which has none, is held on decks over it.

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

from momwire import _features
from momwire._accel import acc

pytestmark = [
    pytest.mark.reach(8),
    pytest.mark.skipif(
        acc is None or not getattr(acc, "crossing_cheb_1173", False),
        reason="needs the crossing_cheb core",
    ),
    pytest.mark.filterwarnings("ignore"),
]

ROOT = Path(__file__).resolve().parents[1]
# Not under tests/fixtures: the conducting and sea-water decks are past the
# Sommerfeld range cap the bs2 executable's buried fill declines
# ("buried-capped-plan"), and every deck there goes through it
# (test_razor_core_standalone).
DECKS = ROOT / "tests" / "data" / "crossing_cheb_1173"
SPLIT = ROOT / "scripts" / "core_split"
EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
BASIS = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p")
_needs_exe = pytest.mark.skipif(
    not EXE or BASIS != "razor2p",
    reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a razor2p executable",
)

ENV = "MOMWIRE_X_CROSSING_CHEB"
OFF = {ENV: "0"}
FEATURE = _features.FEATURES["crossing_cheb"]
TAKES = ("hub8", "hub8_high_sigma", "hub8_deep")
# The conducting soil's table is the large one (~2,000 boxes against ~250):
# its two Python checks run in the slow lane.
_SLOW = {"hub8_high_sigma"}
TAKES_LANED = [
    pytest.param(n, marks=pytest.mark.slow) if n in _SLOW else n for n in TAKES
]
DECLINES = "wide_sea"
# wide_sea's ground with four longer radials: over the size scope, so the
# executable (no hook) reaches the table, which this soil declines.
DECLINES_EXE = "wide_sea_field"
# The decks under the size scope (`test_the_scope_places_each_deck`): their
# Python table tests lower the bound through the hook.
UNDER_SCOPE = {"rod2r", "wide_sea"}
# Each built box's worst error over the six keys, scaled by the point's
# largest key, against the column twin. Measured at most 5e-9 on these decks;
# the drift's bar sits a decade under what moves Zin by 1e-6 per unit of
# kernel noise (20.6x on a 32-radial field).
BOX_BOUND = 2e-8


def _clean_env(**extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(_features.ENV_PREFIX)
        and k not in {a for f in _features.FEATURES.values() for a in f.aliases}
    }
    env.update(extra)
    return env


# The Python launcher's route in a fresh process: the printout, every run's
# full-precision Y, the solver's crossing_cheb routes and the tables' counts.
_PY = """
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import printout_compare as pc
from momwire import _accel, razor
check, pairs = int(sys.argv[4]), int(sys.argv[5])
if check:
    _accel.acc.crossing_cheb_set_check(check)
if pairs:
    _accel.acc.crossing_cheb_set_min_node_pairs(pairs)
runs = []
out = pc.python_printout(Path(sys.argv[2]).read_text(encoding="latin-1"), runs=runs)
d = Path(sys.argv[3])
(d / "deck.out").write_bytes(out)
np.array([np.asarray(r["y"]).ravel()[0] for r in runs]).tofile(d / "y.bin")
json.dump(
    {"routes": razor._CROSSING_CHEB_ROUTE, "counts": _accel.acc.crossing_cheb_counts()},
    open(d / "counts.json", "w"),
)
"""


def _python(deck: Path, d: Path, env, check: int = 0, pairs: int | None = None):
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
            str(check),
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


def test_the_registry_entry():
    f = FEATURE
    assert (f.reach, f.kind, f.env, f.kwarg) == (8, "native", ENV, "crossing_cheb")
    assert f.solvers == ("bspline", "razor")
    # on by default since 2026-12-09 (Steve), within its size scope, so
    # offered: a front end can say no
    assert f.default and f.offer
    assert f.drift <= _features.DEFAULT_DRIFT_MAX
    assert f.name not in _features.EXE_LAUNCHER_DEFAULTS


# --- the Python route -------------------------------------------------------------


@pytest.mark.parametrize("name", TAKES_LANED)
def test_python_takes_the_table_within_the_drift(name, tmp_path):
    deck = DECKS / f"{name}.nec"
    off, y_off, info_off = _python(deck, tmp_path / "off", _clean_env(**OFF))
    # on: the default, nothing asked
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env())
    # it ran: one fill, its rows read from the table, the corner's from the twin
    assert info["routes"] == {"table": 1}, info
    c = info["counts"]
    assert c["fills"] == 1 and c["declined"] == 0, c
    assert c["table_rows"] > 100 * c["exact_rows"] > 0, c
    assert info_off["routes"] == {} and info_off["counts"]["fills"] == 0, info_off
    # a default is named on line 2 neither on nor off
    assert b"+crossing_cheb" not in on.split(b"\n")[1]
    assert b"+crossing_cheb" not in off.split(b"\n")[1]
    rel = _rel(y_on, y_off)
    assert 0.0 < rel <= FEATURE.drift, rel


@pytest.mark.parametrize("name", TAKES_LANED)
def test_every_box_holds_to_the_column_twin(name, tmp_path):
    _, _, info = _python(
        DECKS / f"{name}.nec", tmp_path / "on", _clean_env(**{ENV: "1"}), check=2
    )
    c = info["counts"]
    assert c["boxes"] > 0 and c["check_points"] >= c["boxes"], c
    assert c["check_worst"] <= BOX_BOUND, c


def _rod_deck():
    """Invented: a 10 m vertical into a 2 m ground rod, the junction at the
    plane, 7 MHz over eps_r 13, 5 mS/m."""
    return dict(
        wires=[
            np.array([(0.0, 0.0, -2.0), (0.0, 0.0, 0.0)]),
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)]),
        ],
        n_per_edge_per_wire=[[4], [20]],
        feeds=[(1, 1.5, 1 + 0j)],
        wavelength=299792458.0 / 7e6,
        wire_radius=0.001,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
    )


@pytest.mark.parametrize("nec5_quadrature", (True, False))
def test_the_table_serves_only_nec5s_path_rule(nec5_quadrature, monkeypatch):
    """The table route's cross blocks test on NEC-5's two-point path rule
    (`crossing_path_axis`: one point per wing, at its centroid), whatever the
    solver's own. Under `nec5_quadrature=False` (RazorSolver's default, the
    Gauss path rule) it must decline ("path-rule") and leave Python's cross
    terms: taken, it mixed two path rules in one matrix and moved Zin 1.5e-2
    on this deck (4.6e-3 on crossing_deck(1)). Under NEC-5's rule it serves,
    within the drift. The deck is under the size scope, lowered here to
    take everything, so the path rule is the only thing that decides."""
    from momwire import RazorSolver, razor

    monkeypatch.delenv(ENV, raising=False)

    def zin(cheb):
        s = RazorSolver(
            **_rod_deck(), nec5_quadrature=nec5_quadrature, crossing_cheb=cheb
        )
        z, _ = s.compute_impedance()
        return complex(np.ravel(z)[0])

    razor._CROSSING_CHEB_ROUTE.clear()
    before = acc.crossing_cheb_set_min_node_pairs(1)
    try:
        off = zin(False)
        assert razor._CROSSING_CHEB_ROUTE == {}
        on = zin(True)
    finally:
        acc.crossing_cheb_set_min_node_pairs(before)
    rel = abs(on - off) / abs(off)
    if nec5_quadrature:
        assert razor._CROSSING_CHEB_ROUTE == {"table": 1}
        assert 0.0 < rel <= FEATURE.drift, rel
    else:
        assert razor._CROSSING_CHEB_ROUTE == {"path-rule": 1}
        assert on == off, rel


# The sea-water ground's shipped fill is the slow side (its below tables).
@pytest.mark.slow
def test_python_declines_as_off(tmp_path):
    deck = DECKS / f"{DECLINES}.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF))
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env())
    assert info["routes"] == {"declined": 1}, info
    assert info["counts"]["declined"] == 1 and info["counts"]["fills"] == 0, info
    # a declined table leaves the matrix to Python's own cross terms
    assert y_on.tobytes() == y_off.tobytes()
    assert on == off


# hub8 is over the size scope on both its counts, rod2r_field on its node
# pairs alone, hub3 on its plane pairs alone; rod2r is under both.
@pytest.mark.parametrize("name", ("hub8", "rod2r", "rod2r_field", "hub3"))
def test_python_places_each_deck_by_the_scope(name, tmp_path):
    """By default the fill takes the table over the size scope (hub8,
    rod2r_field, hub3) and the shipped cross terms under it (rod2r: "small",
    no table built), the latter bit for bit the flag-off fill."""
    deck = DECKS / f"{name}.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF), pairs=0)
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(), pairs=0)
    c = info["counts"]
    if name in UNDER_SCOPE:
        assert info["routes"] == {"small": 1}, info
        assert (c["small"], c["fills"], c["declined"], c["boxes"]) == (1, 0, 0, 0), c
        assert y_on.tobytes() == y_off.tobytes()
        assert on == off
    else:
        assert info["routes"] == {"table": 1}, info
        assert (c["small"], c["fills"]) == (0, 1), c


# The near-interface levers a Python fill holds while the table declines: its
# own cross terms run under them, so the fill is theirs bit for bit.
LEVERS = {"MOMWIRE_X_CROSSING_TABLE": "1", "MOMWIRE_X_CROSSING_SHEET_RETUNE": "1"}


@pytest.mark.slow
def test_a_declined_table_keeps_the_fills_other_levers(tmp_path):
    deck = DECKS / f"{DECLINES}.nec"
    _, y_off, _ = _python(deck, tmp_path / "off", _clean_env(**OFF, **LEVERS))
    _, y_on, info = _python(deck, tmp_path / "on", _clean_env(**LEVERS))
    assert info["routes"] == {"declined": 1}, info
    assert y_on.tobytes() == y_off.tobytes()


def _sweep_deck(path: Path) -> Path:
    """A stepping FR over a vertical with four buried radials (invented): the
    sweep `crossing_anchors` interpolates (9 points over 2.9 %), over the
    size scope so the executable's anchors take the table."""
    path.write_text(
        "CM crossing_cheb with crossing_anchors (invented)\nCE\n"
        "GW 1 40 0 0 -0.1 2.5 0 -0.1 5e-4\nGW 2 40 0 0 -0.1 -2.5 0 -0.1 5e-4\n"
        "GW 5 40 0 0 -0.1 0 2.5 -0.1 5e-4\nGW 6 40 0 0 -0.1 0 -2.5 -0.1 5e-4\n"
        "GW 3 2 0 0 -0.1 0 0 0 5e-4\nGW 4 60 0 0 0 0 0 4.5 5e-4\n"
        "GE -1 0\nGN 0 0 0 0 13 0.005 1 0 NOFILE\nEX 0 4 1 0 1 0\n"
        "FR 0 9 0 0 14.0 0.05\nXQ 0\nEN\n"
    )
    return path


def test_the_cross_terms_do_not_depend_on_threads(monkeypatch):
    """The table's terms through the binding at one and at four threads, to
    the bit: boxes are built in ascending order and the twin's rows sorted, so
    neither the marks' thread order nor the team size reaches a value."""
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    from momwire import RazorSolver, razor

    seen = {}
    orig = RazorSolver._crossing_cheb_terms

    def spy(self, geom, k, Z, z_of):
        seen.update(solver=self, geom=geom, k=k, n=Z.shape[0])
        return orig(self, geom, k, Z, z_of)

    monkeypatch.setattr(RazorSolver, "_crossing_cheb_terms", spy)
    monkeypatch.setenv(ENV, "1")
    pc.python_printout((DECKS / "hub8.nec").read_text(encoding="latin-1"))
    s, geom = seen["solver"], seen["geom"]
    out = []
    for threads in ("1", "4"):
        monkeypatch.setenv("MOMWIRE_THREADS", threads)
        Z = np.zeros((seen["n"], seen["n"]), dtype=complex, order="F")
        why = acc.razor_crossing_cheb(
            s._cxx_kwargs,
            float(seen["k"]),
            Z,
            np.ascontiguousarray(geom["seg_p0"], dtype=np.float64),
            np.ascontiguousarray(geom["wing_seg"], dtype=np.int64),
            True,
        )
        assert why == "", why
        out.append(Z)
    assert np.count_nonzero(out[0]) > 0
    assert out[0].tobytes() == out[1].tobytes()
    assert razor._CROSSING_CHEB_ROUTE.get("table", 0) >= 1
    # a cancelled fill stops with SolveAborted and leaves the matrix alone
    from momwire import CancelToken, SolveAborted

    tok = CancelToken()
    tok.cancel()
    Z = np.zeros((seen["n"], seen["n"]), dtype=complex, order="F")
    with pytest.raises(SolveAborted):
        acc.razor_crossing_cheb(
            s._cxx_kwargs,
            float(seen["k"]),
            Z,
            np.ascontiguousarray(geom["seg_p0"], dtype=np.float64),
            np.ascontiguousarray(geom["wing_seg"], dtype=np.int64),
            True,
            cancel_flag=tok.ptr,
        )
    assert np.count_nonzero(Z) == 0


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


@_needs_exe
def test_exe_takes_the_table_within_the_drift(tmp_path):
    deck = DECKS / "hub8.nec"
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
    assert (
        t["fills"] == 1 and t["declined"] == 0 and t["table"] > 100 * t["twin"] > 0
    ), t
    assert _times(err_off)["fills"] == 0
    assert b"+crossing_cheb" not in on.split(b"\n")[1]
    assert on.split(b"\n")[1] == off.split(b"\n")[1]
    rel = _rel(_y(a_on), _y(a_off))
    assert 0.0 < rel <= FEATURE.drift, rel


@_needs_exe
def test_exe_declines_as_off(tmp_path):
    deck = DECKS / f"{DECLINES_EXE}.nec"
    off, _ = _run(EXE, deck, tmp_path / "off", _clean_env(**OFF))
    on, err = _run(EXE, deck, tmp_path / "on", _clean_env(MW_EXE_TIMES="1"))
    t = _times(err)
    assert t["declined"] == 1 and t["fills"] == 0, t
    assert on == off


@_needs_exe
def test_exe_under_the_scope_is_the_shipped_fill(tmp_path):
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
    assert info["routes"] == {"small": 1}, info


@_needs_exe
@pytest.mark.parametrize("name", ("hub8", DECLINES_EXE))
def test_exe_is_the_launcher_byte_for_byte(name, tmp_path):
    env = _clean_env(MW_EXE_TIMES="1")
    exe, err = _run(EXE, DECKS / f"{name}.nec", tmp_path / "exe", env)
    ref, _, info = _python(DECKS / f"{name}.nec", tmp_path / "py", env)
    assert exe == ref
    t = _times(err)
    assert (t["fills"], t["declined"]) == ((1, 0) if name == "hub8" else (0, 1)), t
    assert info["routes"] == ({"table": 1} if name == "hub8" else {"declined": 1}), info


@_needs_exe
def test_exe_is_the_launcher_with_the_anchors_too(tmp_path):
    """crossing_anchors and crossing_cheb on together: both routes interpolate
    anchors whose cross terms the table route filled (Python's anchors fill
    through `_crossing_cross_terms`, which takes the table first; the
    executable's through `crossing_blocks_exact`), so the bytes agree."""
    deck = _sweep_deck(tmp_path / "sweep.nec")
    env = _clean_env(
        **{
            ENV: "1",
            "MOMWIRE_X_CROSSING_ANCHORS": "1",
            "MOMWIRE_CROSSING_ANCHOR_TRACE": "1",
            "MW_EXE_TIMES": "1",
        }
    )
    exe, err = _run(EXE, deck, tmp_path / "exe", env)
    ref, _, info = _python(deck, tmp_path / "py", env)
    assert exe == ref
    # crossing_cheb is a default, so line 2 names the anchors alone
    line2 = exe.split(b"\n")[1]
    assert b"+crossing_anchors" in line2 and b"+crossing_cheb" not in line2
    # the anchors ran (some fills interpolated) and the table filled them
    assert "crossing_anchors: interpolated" in err, err
    t = _times(err)
    assert t["fills"] >= 5 and t["declined"] == 0, t
    assert info["routes"].get("table", 0) >= 5, info


def test_a_jacketed_deck_keeps_its_own_cross_terms(monkeypatch):
    """The C++ front carries no jacket, so a jacketed deck declines the table
    ("insulated") and its Z is the flag-off one, bit for bit, even with the
    size scope lowered to take everything. Before the decline, hub4 at m = 4
    (test_jacket_in_soil_1154, over the scope) moved 2 ohm."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_jacket_in_soil_1154 import A_REF, B_REF, z
    from test_razor_crossing_loading_1149 import hub

    from momwire import RazorSolver, razor

    d0 = dict(hub(1), wire_radius=A_REF)
    nw = len(d0["wires"])
    dj = dict(d0, insulation_radius=[B_REF] * nw, insulation_eps_r=[3.5] * nw)
    before = acc.crossing_cheb_set_min_node_pairs(1)
    try:
        monkeypatch.delenv(ENV, raising=False)
        seen = dict(razor._CROSSING_CHEB_ROUTE)
        on = z(RazorSolver, dj)
        routes = {
            k: v - seen.get(k, 0)
            for k, v in razor._CROSSING_CHEB_ROUTE.items()
            if v != seen.get(k, 0)
        }
        monkeypatch.setenv(ENV, "0")
        off = z(RazorSolver, dj)
    finally:
        acc.crossing_cheb_set_min_node_pairs(before)
    assert routes and set(routes) == {"insulated"}, routes
    assert on == off
