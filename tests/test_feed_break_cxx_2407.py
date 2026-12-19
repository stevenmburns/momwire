"""momwire#2407's `feed_break` on the executables' C++ route.

bs2's C++ front (`BSplineSeamEngine::build`, `_bspline_front_core.cpp`), which
the nec5-bs2 and nec42-bs2 executables run, carries the break as
`BSplineSolver` does: a point feed at a segment centre has that segment solved
as two halves, the knot between them (or a fed interior knot) is raised to
multiplicity d, and the readouts answer on the deck's own segments.

What is held, on the invented decks in tests/data/feed_break_2407 (odd- and
even-count dipoles, an inverted V over a perfect ground with a one-segment fed
apex wire, a yagi, a loaded dipole over a Sommerfeld ground, a wire fed at two
segment centres, one its end segment, and two dipoles carrying a trap, a TL
end and a run of loads):

- in every lane, through the in-process hook the executables' route is built
  from (`bspline_nec4_printout(features=["feed_break"])`), the NEC-4.2 slot's
  printout byte for byte against `_nec4.render(text, basis="bs2")` under
  MOMWIRE_X_FEED_BREAK=1, the time lines masked, and every solve's arrays to
  the bit. The basis grows by two per halved feed on both sides, so the break
  ran (a gate whose route never broke the basis would see the off answer);
- the same hook with the feature off prints what the slot prints off;
- the executables themselves, when MOMWIRE_NEC42_STANDALONE_EXE (nec42-bs2)
  or MOMWIRE_RAZOR2P_STANDALONE_EXE with MOMWIRE_STANDALONE_BASIS=bs2
  (nec5-bs2) names one. The feature's reach is 1, so a release build refuses
  the variable with its one sentence (exit 2) and that is checked; a
  certification build (CMake MW_EXE_CERTIFY=feed_break) answers every deck
  as its launcher does, byte for byte under the time mask, line 2 naming
  `+feed_break uncertified on this platform` on both. Each executable test
  skips with the build kind it did not find.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from momwire import _accel, _features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "feed_break_2407"
ENV = "MOMWIRE_X_FEED_BREAK"
FEATURES = ["feed_break"]
DECKS = sorted(DATA.glob("*.nec"))
# How many basis functions the break adds to each operating point's solve:
# d - 1 = 1 for the raised knot and 1 for the extra half segment, per fed
# segment centre (every NEC-4.2 feed is one). The NEC-4.2 slot solves a
# lumped load (LD 0-4) as a port at its segment's centre, so Python's
# `feed_break` breaks there too, and so does this copy: the loaded dipole's
# LD 0 card adds a second halved centre. The trap, TL and run deck: the feed,
# the single-segment trap (LD 1) and the TL's far end each add a halved
# centre (the TL's near end is the feed's site); the LD 0 over segments
# 15-17 is a run (ports one segment apart) and adds none.
GROWTH = {
    "dipole_odd21.nec": 2,
    "dipole_even20.nec": 2,
    "invvee_gn1.nec": 2,
    "yagi3.nec": 2,
    "dipole_loaded_gn2.nec": 4,
    "two_feeds_end_seg.nec": 4,
    "sites_trap_tl_run.nec": 6,
}

acc = _accel.acc
pytestmark = [
    pytest.mark.reach(1),
    pytest.mark.skipif(
        sys.version_info < (3, 12),
        reason="the reader copies CPython 3.12's float rules",
    ),
]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load(
    "core_split_nec4_run_compare_2407",
    ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
)


def test_every_deck_has_its_expected_growth():
    assert sorted(GROWTH) == [d.name for d in DECKS]


# ---- the C++ route in process ------------------------------------------------


def _blas():
    if acc is None or not hasattr(acc, "bspline_nec4_printout"):
        pytest.skip("needs the extension's bspline_nec4_printout hook")
    try:
        return rc.blas_addresses("bs2")
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")


def _cxx(text, features, blas):
    # line 2's tail as Python composes it (`_printout.engine_stamp`): the
    # overlay marker, then the features the environment turns on
    version, variant, overlay = rc.pc.stamp()
    tail = _features.stamp(solver=_features.basis_solver("bs2"))
    marker = " ".join(part for part in (overlay, tail) if part)
    return acc.bspline_nec4_printout(
        text.encode("latin-1"),
        blas,
        version,
        variant,
        marker,
        arrays=True,
        features=features,
    )


def _equal(py, cxx):
    a, na = rc.mask(py)
    b, nb = rc.mask(cxx)
    assert rc.first_difference(a, b) is None, rc.first_difference(a, b)
    assert na == nb, (na, nb)


@pytest.mark.parametrize("deck", DECKS, ids=lambda p: p.stem)
def test_the_cxx_slot_printout_on_is_pythons_byte_for_byte(deck, monkeypatch):
    blas = _blas()
    text = deck.read_text(encoding="latin-1")
    monkeypatch.delenv(ENV, raising=False)
    _ok_off, _cxx_off, off_solves = _cxx(text, [], blas)
    monkeypatch.setenv(ENV, "1")
    py, py_solves = rc.py_arrays(text)
    ok, cxx, cxx_solves = _cxx(text, FEATURES, blas)
    assert ok, cxx
    assert "+feed_break" in py.split("\n")[1], py.split("\n")[1]
    assert py.split("\n")[1] == cxx.split("\n")[1]
    _equal(py, cxx)
    diff = rc.arrays_difference(py_solves, cxx_solves)
    assert diff is None, diff
    # the break ran on the C++ side, by the size of every solve's basis
    assert len(cxx_solves) == len(off_solves) >= 1
    grew = {s[0].shape[0] - o[0].shape[0] for s, o in zip(cxx_solves, off_solves)}
    assert grew == {GROWTH[deck.name]}, grew


@pytest.mark.parametrize("deck", DECKS, ids=lambda p: p.stem)
def test_the_cxx_slot_printout_off_is_pythons(deck, monkeypatch):
    blas = _blas()
    text = deck.read_text(encoding="latin-1")
    monkeypatch.delenv(ENV, raising=False)
    py, py_solves = rc.py_arrays(text)
    ok, cxx, cxx_solves = _cxx(text, [], blas)
    assert ok, cxx
    assert "feed_break" not in cxx.split("\n")[1]
    _equal(py, cxx)
    assert rc.arrays_difference(py_solves, cxx_solves) is None


# ---- the executables -----------------------------------------------------------

FILL = re.compile(rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)$")
RUN_TIME = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}$")
REFUSAL = (
    b"feed_break is not certified for this executable; it runs only in the "
    b"Python route\n"
)


def _mask(printout: bytes) -> bytes:
    out = []
    for line in re.split(rb"(\r\n|\n)", printout):
        m = FILL.match(line)
        if m:
            line = m.group(1) + b"<t>" + m.group(2) + b"<t>" + m.group(3)
        else:
            m = RUN_TIME.match(line)
            if m:
                line = m.group(1) + b"<t>"
        out.append(line)
    return b"".join(out)


def _exes():
    out = []
    nec42 = os.environ.get("MOMWIRE_NEC42_STANDALONE_EXE")
    if nec42:
        out.append(pytest.param(nec42, "momwire-nec42", id="nec42-bs2"))
    nec5 = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
    if nec5 and os.environ.get("MOMWIRE_STANDALONE_BASIS") == "bs2":
        out.append(pytest.param(nec5, "momwire-nec5-bs2", id="nec5-bs2"))
    return out or [
        pytest.param(
            None,
            None,
            marks=pytest.mark.skip(reason="no bs2 standalone executable named"),
            id="none",
        )
    ]


# A private resident server per module (one started by another environment
# would answer with that environment's features).
_RUNTIME = tempfile.mkdtemp(prefix="mw-feed-break-exe-")


def _env(on: bool) -> dict:
    env = dict(
        os.environ,
        MOMWIRE_THREADS="1",
        MOMWIRE_PORTAL_RUNTIME_DIR=_RUNTIME,
        MOMWIRE_BELOW_ANCHORS="off",
    )
    env.pop(ENV, None)
    if on:
        env[ENV] = "1"
    return env


def _run(prog, deck, out, on):
    return subprocess.run(
        [prog, str(deck), str(out)], env=_env(on), capture_output=True, check=False
    )


def _launcher(name):
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


def _certification_build(exe, tmp_path) -> bool:
    r = _run(exe, DECKS[0], tmp_path / "probe.out", True)
    if r.returncode == 2:
        assert r.stderr == REFUSAL, r.stderr
        assert not (tmp_path / "probe.out").exists()
        return False
    assert r.returncode == 0, r
    return True


@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_a_release_executable_refuses_the_variable(exe, launcher, tmp_path):
    if _certification_build(exe, tmp_path):
        pytest.skip("a certification build (MW_EXE_CERTIFY=feed_break) runs it")


@pytest.mark.parametrize("deck", DECKS, ids=lambda p: p.stem)
@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_a_certification_executable_answers_as_its_launcher(
    exe, launcher, deck, tmp_path
):
    if not _certification_build(exe, tmp_path):
        pytest.skip("a release build: feed_break's reach (1) leaves it refused")
    got, want = tmp_path / "exe.out", tmp_path / "launcher.out"
    r = _run(exe, deck, got, True)
    assert (r.returncode, r.stdout) == (0, b""), r
    q = _run(_launcher(launcher), deck, want, True)
    assert (q.returncode, q.stdout) == (0, b""), q
    a, b = got.read_bytes(), want.read_bytes()
    assert b"not served by this build" not in a
    line2 = a.splitlines()[1]
    assert b"+feed_break uncertified on this platform" in line2, line2
    assert _mask(a) == _mask(b)
