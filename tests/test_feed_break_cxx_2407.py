"""momwire#2407's `feed_break` on the executables' C++ route.

bs2's C++ front (`BSplineSeamEngine::build`, `_bspline_front_core.cpp`), which
the nec5-bs2 and nec42-bs2 executables run, carries the break as
`BSplineSolver` does: a point feed at a segment centre has that segment solved
as two halves, the knot between them (or a fed interior knot) is raised to
multiplicity d, and the readouts answer on the deck's own segments.

What is held, on the invented decks in tests/data/feed_break_2407 (odd- and
even-count dipoles, an inverted V over a perfect ground with a one-segment fed
apex wire, a yagi, a loaded dipole over a Sommerfeld ground, a wire fed at two
segment centres, one its end segment, two dipoles carrying a trap, a TL
end and a run of loads, three identical dipoles fed on one, whose
siblings are broken alike, and an eight-radial vertical loaded on one
radial, whose load's images are broken alike on the seven others, and two
decks of ports on neighbouring segments: a feed beside a 1 nV card, and a feed
inside a load range with unequal loads and a TL end beside others):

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
# 15-17 is a spread load (equal loads on neighbouring segments) and adds
# none. Any other neighbours are each broken: the 1 nV card beside the feed,
# and in the loads-and-TL deck the feed (the other four of its range are
# not), the coil, the load beside it, both TL ends and the load beside one. Each element
# congruent to a broken one (a translate, `_congruent_elements`) is broken
# alike with no source there, two more per halved centre: the parasitic wire
# beside the two-feed wire takes both its breaks, the trap deck's second
# dipole the trap's (its own TL end already sits on the feed's site), and the
# three identical dipoles (one drawn the other way) break all three alike.
# The yagi's elements are three lengths, so it has no siblings. Every
# break's images under the deck's own symmetry are broken alike too
# (`_congruent_elements.image_sites`): the lone loaded radial (eight radials,
# C8v) has its load's halved centre on all seven other radials, 2 + 2 + 7 x 2.
# The NEC-4.2 slot isolates a SOURCE's segment as an edge of its wire's
# polyline, which leaves a wire fed off its centre without a mirror image,
# so the other decks' sources take none; a load is not isolated.
GROWTH = {
    "dipole_odd21.nec": 2,
    "dipole_even20.nec": 2,
    "invvee_gn1.nec": 2,
    "yagi3.nec": 2,
    "siblings_three_dipoles.nec": 6,
    "dipole_loaded_gn2.nec": 4,
    "two_feeds_end_seg.nec": 8,
    "sites_trap_tl_run.nec": 8,
    "lone_loaded_radial.nec": 18,
    "undriven_neighbour.nec": 4,
    "neighbours_loads_tl.nec": 12,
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


# ---- no cache crosses the switch ----------------------------------------------
#
# The break changes the basis, and on a centre feed the solved segments, while
# every plan cache in the fill (bs2's split plans, the pair-reuse plans, the
# exact kernel's line plans, Python's basis and array-operator caches) is
# keyed by what it reads. A key that missed the break would hand a broken
# answer to an unbroken call, or the reverse, once both ran in one process
# (44b50059 fixed two such Python keys). So in ONE process: on (the variable
# "1", the hook asked), then off (the default), then on again, through the
# Python slot and the C++ hook alike, each printout and every solve's arrays equal to a FRESH process's:
# the operator Z and the port columns B (the fill, where every plan cache
# lives) and the masked printout to the bit; the solve's coefficients X and
# Y within 1e-12 of the fresh ones, each nearer its own side than the other
# side is by over 1e-6. The solve's bits are not a property of the call: a
# warm process's LAPACK solve of the SAME Z and B lands ~1e-14 from a cold
# one's, flag on or off alike (measured: the third of three identical
# flag-off calls, 1.1e-14 on rf8_crossing; pre-existing, not the switch), so a
# bit gate there fails on process history, not on a crossed cache.
# The decks: a Sommerfeld-ground loaded dipole, the crossing field the stable
# corpus pins (bs2's split plans), and a wire long enough for pair reuse's
# plan (MOMWIRE_X_PAIR_REUSE=1, its own case).

_CACHE_DECKS = {
    "dipole_loaded_gn2": DATA / "dipole_loaded_gn2.nec",
    "rf8_crossing": ROOT
    / "tests"
    / "fixtures"
    / "stable_path_b1_2298"
    / "rf8_crossing.nec",
    "longwire401": None,
}
_LONG = (
    "CM momwire#2407 invented 401-segment centre-fed wire, for pair reuse\n"
    "CE\nGW 1,401,0.,-20.,10.,0.,20.,10.,.001\nGE 0,-1\nFR 0,1,0,0,14.\n"
    "GN -1\nEX 0,1,201,0,1.,0.\nXQ 0\nEN\n"
)

_FRESH = r"""
import hashlib, importlib.util, json, os, sys
from threadpoolctl import threadpool_limits
spec = importlib.util.spec_from_file_location("rc", sys.argv[1])
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
from momwire import _accel, _features
text = open(sys.argv[2], encoding="latin-1").read()
route, off = sys.argv[3], sys.argv[4] == "off"
with threadpool_limits(limits=1):
    if route == "python":
        printout, solves = rc.py_arrays(text)
    else:
        version, variant, overlay = rc.pc.stamp()
        tail = _features.stamp(solver=_features.basis_solver("bs2"))
        marker = " ".join(p for p in (overlay, tail) if p)
        _ok, printout, solves = _accel.acc.bspline_nec4_printout(
            text.encode("latin-1"), rc.blas_addresses("bs2"), version, variant,
            marker, arrays=True, features=[] if off else ["feed_break"])
print(json.dumps(_digest(printout, solves)))
"""

_DIGEST = r"""
def _digest(printout, solves):
    import hashlib
    import numpy as np
    h, v = [], []
    for s in solves:
        for i, x in enumerate(s):
            a = np.ascontiguousarray(np.asarray(x))
            if np.iscomplexobj(a) and not np.any(a.imag):
                a = np.ascontiguousarray(a.real)
            if i < 2:  # Z and B: the fill, to the bit
                h.append(hashlib.sha256(a.tobytes()).hexdigest())
            else:  # X and Y: the solve, by value
                c = np.asarray(a, dtype=complex).ravel()
                v.append([c.real.tolist(), c.imag.tolist()])
    return [rc.mask(printout)[0], h, v]
"""


def _digest(printout, solves):
    ns = {"rc": rc}
    exec(_DIGEST, ns)
    return ns["_digest"](printout, solves)


def _solve_vectors(d):
    import numpy as np

    return [np.asarray(re) + 1j * np.asarray(im) for re, im in d[2]]


def _rel(a, b) -> float:
    import numpy as np

    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _same_side(got, fresh, other, who) -> None:
    """`got` is `fresh`'s answer and not `other`'s: the printout and the
    fill's bits equal, each solve vector within 1e-12 of fresh's and over
    1e-6 from the other side's."""
    assert got[0] == fresh[0], (who, "printout")
    assert got[1] == fresh[1], (who, "Z/B bits")
    for g, f, o in zip(
        _solve_vectors(got), _solve_vectors(fresh), _solve_vectors(other), strict=True
    ):
        assert g.shape == f.shape, who
        assert _rel(g, f) <= 1e-12, (who, _rel(g, f))
        if g.shape == o.shape:
            assert _rel(g, o) > 1e-6, (who, "the other side's", _rel(g, o))


def _env(extra):
    import os

    env = {k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")}
    env["MOMWIRE_BELOW_ANCHORS"] = "off"
    env["MOMWIRE_SOMM_CACHE"] = "0"
    env.update(extra)
    return env


def _fresh(deck, route, off, extra, tmp_path):
    import json
    import subprocess

    script = tmp_path / "fresh.py"
    script.write_text(_DIGEST + _FRESH, encoding="utf-8")
    env = _env(extra)
    if not off:
        env[ENV] = "1"
    out = subprocess.run(
        [
            sys.executable,
            str(script),
            str(ROOT / "scripts" / "core_split" / "nec4_run_compare.py"),
            str(deck),
            route,
            "off" if off else "on",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "name",
    # rf8_crossing: median 11.4 s on the PR lane at 0.111.0
    [
        pytest.param(n, marks=pytest.mark.slow) if n == "rf8_crossing" else n
        for n in sorted(_CACHE_DECKS)
    ],
)
def test_no_cache_serves_one_side_of_the_switch_to_the_other(
    name, monkeypatch, tmp_path
):
    from threadpoolctl import threadpool_limits

    blas = _blas()
    deck = _CACHE_DECKS[name]
    extra = {}
    if deck is None:
        deck = tmp_path / "longwire401.nec"
        deck.write_text(_LONG, encoding="latin-1")
        extra = {"MOMWIRE_X_PAIR_REUSE": "1"}
    text = deck.read_text(encoding="latin-1")
    for k in [k for k in __import__("os").environ if k.startswith("MOMWIRE_X_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    monkeypatch.setenv("MOMWIRE_SOMM_CACHE", "0")
    for k, v in extra.items():
        monkeypatch.setenv(k, v)
    fresh = {
        (route, off): _fresh(deck, route, off, extra, tmp_path)
        for route in ("python", "cxx")
        for off in (False, True)
    }
    # the break acts here, so the two sides differ (else the gate is empty)
    for route in ("python", "cxx"):
        assert fresh[(route, False)][1:] != fresh[(route, True)][1:], route
    books = getattr(acc, "bspline_serve_bookkeeping", None)
    if books is not None:
        books(True)
    with threadpool_limits(limits=1):
        for off in (False, True, False):
            if off:
                monkeypatch.delenv(ENV, raising=False)
            else:
                monkeypatch.setenv(ENV, "1")
            got_py = _digest(*rc.py_arrays(text))
            ok, cxx, cxx_solves = _cxx(text, [] if off else FEATURES, blas)
            assert ok, cxx
            got_cxx = _digest(cxx, cxx_solves)
            for route, got in (("python", got_py), ("cxx", got_cxx)):
                _same_side(got, fresh[(route, off)], fresh[(route, not off)], route)
    # the caches were there to cross: the crossing deck's C++ split plans
    # were read back in this process, and pair reuse serves the long wire
    # (the slot's own served note, `momwire._served`)
    if name == "rf8_crossing" and books is not None:
        assert books(False)["plan_hits"] > 0
    if name == "longwire401":
        from momwire.dropin.nec5 import _shell

        served = _shell.render(text, basis="bs2", dialect="nec4").split("\n")[2]
        assert served == " momwire: pair_reuse used", served


_KNOT = r"""
import json, sys
import numpy as np
from momwire import BSplineSolver
def solve(fb, n, ground, reuse):
    kw = {} if ground is None else {"ground_z": ground}
    s = BSplineSolver(
        wires=[np.array([(0.0, -20.0, 10.0), (0.0, 20.0, 10.0)])],
        n_per_edge_per_wire=[[n]], feeds=[(0, 20.0, 1.0 + 0j)],
        wavelength=299.792458 / 14.0, wire_radius=1e-3, feed_break=fb,
        pair_reuse=reuse, **kw)
    y = np.asarray(s.compute_y_matrix(), dtype=complex).ravel()
    return [y.real.tolist(), y.imag.tolist()], s.pair_reuse_declined
if __name__ == "__main__":
    n, ground, reuse = json.loads(sys.argv[2])
    print(json.dumps(solve(sys.argv[1] == "on", n, ground, reuse)[0]))
"""


@pytest.mark.parametrize(
    ("n", "ground", "reuse"),
    [
        (40, None, False),
        # pair reuse's plan serves a 200-segment wire over a perfect ground
        pytest.param(200, 0.0, True, marks=pytest.mark.slow),
    ],
    ids=["plain", "pair_reuse_pec"],
)
def test_a_knot_feed_keeps_the_solved_mesh_and_no_cache_crosses(
    n, ground, reuse, tmp_path
):
    """A knot feed (an even count fed at its middle knot) breaks the basis
    without halving a segment, so on and off solve the SAME segments: the
    case a segment-keyed cache would alias. On, off (the default), on in one
    process, each Y is a fresh process's (within 1e-12: the solve's last
    bits follow process history, see above) and over 1e-6 from the other
    side's."""
    import numpy as np

    import json
    import subprocess

    script = tmp_path / "knot.py"
    script.write_text(_KNOT, encoding="utf-8")
    env = _env({})
    args = json.dumps([n, ground, reuse])
    fresh = {
        fb: json.loads(
            subprocess.run(
                [sys.executable, str(script), "on" if fb else "off", args],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        for fb in (True, False)
    }
    vec = {fb: np.asarray(re) + 1j * np.asarray(im) for fb, (re, im) in fresh.items()}
    assert _rel(vec[True], vec[False]) > 1e-6
    ns: dict = {}
    exec(_KNOT, ns)
    for fb in (True, False, True):
        (re, im), declined = ns["solve"](fb, n, ground, reuse)
        y = np.asarray(re) + 1j * np.asarray(im)
        assert _rel(y, vec[fb]) <= 1e-12, (fb, _rel(y, vec[fb]))
        assert _rel(y, vec[not fb]) > 1e-6, fb
        if reuse:
            assert declined is None, declined  # the plan served
