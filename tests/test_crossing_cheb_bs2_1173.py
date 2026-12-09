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
* the executable writes the launcher's bytes with the feature on.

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

from momwire import _aca, _features, bspline
from momwire._accel import acc

pytestmark = [
    pytest.mark.reach(8),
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
cap = int(sys.argv[4])
if cap:
    _accel.acc.crossing_cheb_set_max_built(cap)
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


def _python(deck: Path, d: Path, env, cap: int = 0):
    d.mkdir(parents=True)
    r = subprocess.run(
        [sys.executable, "-c", _PY, str(SPLIT), str(deck), str(d), str(cap)],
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


def _same_but_line_2(a: bytes, b: bytes) -> bool:
    la, lb = a.split(b"\n"), b.split(b"\n")
    return la[:1] + la[2:] == lb[:1] + lb[2:]


# --- the registry ---------------------------------------------------------------


def test_the_registry_names_bs2():
    f = FEATURE
    assert (f.reach, f.kind, f.env, f.kwarg) == (8, "native", ENV, "crossing_cheb")
    assert "bspline" in f.solvers
    assert not f.default and not f.offer
    from momwire import BSplineSolver

    assert BSplineSolver.FEATURE_SOLVER in f.solvers


# --- the Python route -------------------------------------------------------------


@_needs_table
@pytest.mark.parametrize("name", TAKES_LANED)
def test_python_takes_the_table_within_the_drift(name, tmp_path):
    deck = DECKS / f"{name}.nec"
    off, y_off, info_off = _python(deck, tmp_path / "off", _clean_env())
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(**{ENV: "1"}))
    # it ran: one fill, its fresh rows read from the table, the corner's and
    # the out-of-extents ones from the twin
    assert info["routes"] == {"table": 1}, info
    c = info["counts"]
    assert c["fills"] == 1 and c["declined"] == 0, c
    assert c["table_rows"] > 50 * c["exact_rows"] > 0, c
    assert info_off["routes"] == {} and info_off["counts"]["fills"] == 0, info_off
    assert on.split(b"\n")[1].rstrip().endswith(b"+crossing_cheb")
    assert b"+crossing_cheb" not in off.split(b"\n")[1]
    rel = _rel(y_on, y_off)
    assert 0.0 < rel <= FEATURE.drift, rel


# The sea-water ground's table would hold more boxes than a table may.
@_needs_table
@pytest.mark.slow
def test_python_declines_as_off(tmp_path):
    deck = DECKS / f"{DECLINES}.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env())
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(**{ENV: "1"}))
    assert info["routes"] == {"declined": 1}, info
    assert info["counts"]["declined"] == 1 and info["counts"]["fills"] == 0, info
    assert y_on.tobytes() == y_off.tobytes()
    assert _same_but_line_2(on, off)


@_needs_table
def test_a_forced_decline_is_the_shipped_serve(tmp_path):
    """A table held to 8 boxes declines midway through its fresh rows (hub8's
    needs ~260): the boxes and counts it built are dropped before any fold, so
    the matrix is the flag-off serve's, bit for bit."""
    deck = DECKS / "hub8.nec"
    off, y_off, _ = _python(deck, tmp_path / "off", _clean_env())
    on, y_on, info = _python(deck, tmp_path / "on", _clean_env(**{ENV: "1"}), cap=8)
    assert info["routes"] == {"declined": 1}, info
    assert info["counts"]["declined"] == 1 and info["counts"]["fills"] == 0, info
    assert y_on.tobytes() == y_off.tobytes()
    assert _same_but_line_2(on, off)


def test_no_bundled_blas_serves_the_shipped_way(monkeypatch):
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
    text = (DECKS / "hub8.nec").read_text(encoding="latin-1")
    pc.python_printout(text, basis="bs2")
    runs_off, runs_on = [], []
    off = pc.python_printout(text, basis="bs2", runs=runs_off)
    monkeypatch.setenv(ENV, "1")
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
    assert on.split(b"\n")[1].rstrip().endswith(b"+crossing_cheb")
    assert _same_but_line_2(on, off)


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
    }


def _y(d: Path) -> np.ndarray:
    return np.array(
        [np.fromfile(p, dtype=complex)[0] for p in sorted(d.glob("*_y.bin"))]
    )


@_needs_exe
@pytest.mark.parametrize("name", ("hub8", "rod2r"))
def test_exe_takes_the_table_within_the_drift(name, tmp_path):
    deck = DECKS / f"{name}.nec"
    a_off, a_on = tmp_path / "a_off", tmp_path / "a_on"
    a_off.mkdir()
    a_on.mkdir()
    _, err_off = _run(
        EXE,
        deck,
        tmp_path / "off",
        _clean_env(MW_EXE_TIMES="1", MW_EXE_ARRAYS=str(a_off)),
    )
    on, err = _run(
        EXE,
        deck,
        tmp_path / "on",
        _clean_env(**{ENV: "1", "MW_EXE_TIMES": "1", "MW_EXE_ARRAYS": str(a_on)}),
    )
    t = _times(err)
    assert t["fills"] == 1 and t["declined"] == 0 and t["table"] > 50 * t["twin"] > 0, t
    assert _times(err_off)["fills"] == 0
    assert on.split(b"\n")[1].rstrip().endswith(b"+crossing_cheb")
    rel = _rel(_y(a_on), _y(a_off))
    assert 0.0 < rel <= FEATURE.drift, rel


@_needs_exe
@_needs_table
@pytest.mark.parametrize("name", ("hub8", "hub8_one", "rod2r"))
def test_exe_is_the_launcher_byte_for_byte(name, tmp_path):
    env = _clean_env(**{ENV: "1", "MW_EXE_TIMES": "1"})
    exe, err = _run(EXE, DECKS / f"{name}.nec", tmp_path / "exe", env)
    ref, _, info = _python(DECKS / f"{name}.nec", tmp_path / "py", env)
    assert exe == ref
    t = _times(err)
    assert (t["fills"], t["declined"]) == (1, 0), t
    assert info["routes"] == {"table": 1}, info
