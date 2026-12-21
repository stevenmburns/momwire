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
- the executables themselves are held to their launchers where the
  standalone jobs build them: nec5-bs2 and nec5-razor2p in
  tests/test_standalone_nopython.py, nec42-bs2 (and nec42-sinusoidal's
  refusal) in tests/test_standalone_nec42.py. The feature's reach is 9
  since 2026-12-21, so a release build runs it; the certification build
  that held those bytes at reach 1 (MW_EXE_CERTIFY=feed_break) is gone.
"""

from __future__ import annotations

import importlib.util
import sys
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
    pytest.mark.reach(9),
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
