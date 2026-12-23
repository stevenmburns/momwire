"""momwire#2407's guard where the exact kernel runs, and line 2 where the break acts.

The guard (`FEED_BREAK_MIN_H_OVER_A`, 4) declines a break between segments
under 4 radii because bs2's REDUCED kernel adds an excess on the break's own
segments that grows as they shorten. With the exact ring kernel at the break
that excess is gone, and a mesh ladder run past the guard continues the curve
it was on (the 12-23 study: an inverted V to h/a 1.3, a crossing rod to 2.08,
a buried dipole to 1.56), where the guard put a step in it (24 ohm in X on the
rod at 321 segments). So the guard now holds only where the kernel does NOT
run on the deck as broken (`BSplineSolver._feed_break_kernel_runs`).

The order: whether "auto" engages can depend on the break itself (it asks the
break's halves and their gap estimate, momwire#2418), so the short ports are
broken first, "auto" is asked on that solved mesh, and they are declined
together when it stays off. The executables' C++ front decides the same way
(`BSplineSeamEngine::build`).

Line 2 names `feed_break` only where a solve since the last header broke the
basis (`Feature.stamp_acted`, `_served.acted`; the executables'
`served::line2_marker`): a declined break, a run of ports and the NEC-5
seam's knot feeds are the off answer bit for bit, and their printout is the
off printout, line 2 included.

Every deck here is invented.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel, _features, _served, bspline
from momwire.bspline import BSplineSolver, FeedBreakDeclined

ROOT = Path(__file__).resolve().parents[1]
ENV = "MOMWIRE_X_FEED_BREAK"
C0 = 299792458.0
EPS0 = 8.8541878128e-12

pytestmark = pytest.mark.reach(9)


# ---- the guard -----------------------------------------------------------------


def _rod(n, **kw):
    """A 2 m rod above a 1.5 m rod below a Sommerfeld soil (er 13, sigma
    0.005), 1 mm, 7 MHz, fed 1 m up: at n = 321 the fed segment centre's
    halves are 3.11 radii, under the guard, and "auto" engages the exact
    kernel on them (their gap estimate)."""
    f = 7e6
    npw = [[max(3, round(n * length / 2.0))] for length in (2.0, 1.5)]
    return BSplineSolver(
        wires=[
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)]),
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, -1.5)]),
        ],
        n_per_edge_per_wire=npw,
        feeds=[(0, 1.0, 1 + 0j)],
        wavelength=C0 / f,
        wire_radius=1e-3,
        junctions=[[(0, "start"), (1, "start")]],
        ground_z=0.0,
        ground_eps=complex(13.0, -0.005 / (2 * np.pi * f * EPS0)),
        ground_model="sommerfeld",
        **kw,
    )


def _z(s):
    return complex(np.atleast_1d(s.compute_impedance()[0])[0])


def test_a_short_break_the_exact_kernel_runs_at_is_kept(monkeypatch, recwarn):
    """The rod at 321: no decline, the break at the fed centre, the kernel
    on, and Z the guard-removed spelling's (the guard patched to 0) -- the
    point that continues the C0 ladder (320: 66.005 - 2510.66j, 481:
    65.506 - 2501.03j) -- not the off answer the guard used to give."""
    on = _rod(321, exact_kernel="auto", feed_break=True)
    z_on = _z(on)
    assert not [w for w in recwarn if issubclass(w.category, FeedBreakDeclined)]
    assert on._feed_refine_sites() == {0: (160,)}
    assert on.exact_kernel is True
    monkeypatch.setattr(bspline, "FEED_BREAK_MIN_H_OVER_A", 0.0)
    z_ng = _z(_rod(321, exact_kernel="auto", feed_break=True))
    assert abs(z_on - z_ng) <= 1e-12 * abs(z_ng), (z_on, z_ng)
    # Rocketlake avx2, 2026-12-23; the Haswell study read 65.71253 - 2505.10468j
    assert z_on == pytest.approx(65.71253330162229 - 2505.104677687646j, rel=1e-9)
    off = _z(_rod(321, exact_kernel="auto", feed_break=False))
    assert abs(off - z_on) > 1e-3 * abs(off)


def test_without_the_exact_kernel_the_guard_still_declines():
    """exact_kernel=False on the same rod: declined, with the warning
    saying the kernel does not run, and the answer the flag-off one bit for
    bit."""
    with pytest.warns(FeedBreakDeclined, match="exact kernel, which does not run"):
        s = _rod(321, exact_kernel=False, feed_break=True)
        z_asked = np.asarray(s.compute_y_matrix())
    assert s._feed_refine_sites() == {}
    off = np.asarray(_rod(321, exact_kernel=False, feed_break=False).compute_y_matrix())
    assert np.array_equal(z_asked, off)


def _dipole(n, a, **kw):
    return BSplineSolver(
        wires=[np.array([(0.0, -0.5, 10.0), (0.0, 0.5, 10.0)])],
        n_per_edge_per_wire=[[n]],
        feeds=[(0, 0.5, 1 + 0j)],
        wavelength=C0 / 140e6,
        wire_radius=a,
        **kw,
    )


def test_the_kernel_decision_is_asked_on_the_broken_mesh():
    """A 1 m dipole, 5 mm: at 61 segments (16.4 mm, 3.28 radii, so "auto"
    stays off unbroken) the halves are 1.64 radii, which engage "auto": the
    break is kept and the kernel runs. At 29 segments the halves are 3.45
    radii, past the 3-radii rule; under the extended kernel (the drop-in
    slots' fill) no gap estimate is read in free space, so "auto" stays off
    on the broken mesh too, the guard declines, and the mesh "auto" then
    reads is the unbroken one. Under the reduced kernel (the library
    default) the break's estimate engages "auto" there, and it is kept."""
    assert _dipole(61, 5e-3, exact_kernel="auto").exact_kernel is False
    kept = _dipole(61, 5e-3, exact_kernel="auto", feed_break=True)
    assert kept._feed_refine_sites() == {0: (30,)}
    assert kept.exact_kernel is True
    ext = dict(exact_kernel="auto", extended_kernel=True)
    with pytest.warns(FeedBreakDeclined, match="radii long"):
        declined = _dipole(29, 5e-3, feed_break=True, **ext)
    assert declined._feed_refine_sites() == {}
    assert declined.exact_kernel is False
    assert declined._build_geometry()["n_segs_total"] == 29
    reduced = _dipole(29, 5e-3, exact_kernel="auto", feed_break=True)
    assert reduced._feed_refine_sites() == {0: (14,)}
    assert reduced.exact_kernel is True
    off = _dipole(29, 5e-3, feed_break=False, **ext)
    assert np.array_equal(
        np.asarray(declined.compute_y_matrix()), np.asarray(off.compute_y_matrix())
    )


def test_exact_kernel_true_keeps_a_short_break():
    """An explicit exact_kernel=True runs the kernel, so it keeps the break
    the guard would decline without it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the point-gap note
        s = _dipole(29, 5e-3, exact_kernel=True, feed_break=True)
    assert s._feed_refine_sites() == {0: (14,)}


# ---- line 2 ------------------------------------------------------------------------

_DECKS = {
    # kept past the guard: the 1.64-radii halves engage "auto"
    "kept61": (
        "CM momwire#2407 invented 61-segment 5 mm dipole\nCE\n"
        "GW 1,61,0.,-.5,10.,0.,.5,10.,.005\nGE 0\nFR 0,1,0,0,140.\n"
        "EX 0,1,31,0,1.,0.\nXQ 0\nEN\n"
    ),
    # declined: 3.45-radii halves, "auto" off on the broken mesh
    "declined29": (
        "CM momwire#2407 invented 29-segment 5 mm dipole\nCE\n"
        "GW 1,29,0.,-.5,10.,0.,.5,10.,.005\nGE 0\nFR 0,1,0,0,140.\n"
        "EX 0,1,15,0,1.,0.\nXQ 0\nEN\n"
    ),
    # a run: two feeds on adjacent segments, which no break serves
    "run21": (
        "CM momwire#2407 invented dipole fed on two adjacent segments\nCE\n"
        "GW 1,21,0.,-.5,10.,0.,.5,10.,.001\nGE 0\nFR 0,1,0,0,140.\n"
        "EX 0,1,10,0,.5,0.\nEX 0,1,11,0,.5,0.\nXQ 0\nEN\n"
    ),
}
_ACTS = {"kept61": True, "declined29": False, "run21": False}


def _only_feed_break(monkeypatch, on):
    for f in _features.FEATURES.values():
        monkeypatch.delenv(f.env, raising=False)
        for alias in f.aliases:
            monkeypatch.delenv(alias, raising=False)
    if on:
        monkeypatch.setenv(ENV, "1")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load(
    "core_split_nec4_run_compare_2407_guard",
    ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
)


def _slot(text, monkeypatch, on, dialect="nec4"):
    from momwire.dropin.nec5 import _shell

    _only_feed_break(monkeypatch, on)
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rc.mask(_shell.render(text, basis="bs2", dialect=dialect))[0]


@pytest.mark.parametrize("name", sorted(_DECKS))
def test_line_2_names_feed_break_only_where_it_acts(name, monkeypatch):
    """The NEC-4.2 slot, on against off: where the break acts line 2 names
    it and the answer moves; where it does not (declined, a run) the
    printout is the off printout byte for byte, line 2 included."""
    on = _slot(_DECKS[name], monkeypatch, True)
    off = _slot(_DECKS[name], monkeypatch, False)
    line2 = on.split("\n")[1]
    if _ACTS[name]:
        assert line2.endswith(" +feed_break"), line2
        assert on.split("\n")[2:] != off.split("\n")[2:]
    else:
        assert on == off, rc.first_difference(on, off)


def test_the_nec5_slot_never_names_it(monkeypatch):
    """The NEC-5 seam cuts a knot feed into a node gap, so the break acts on
    none of these decks there, and line 2 names nothing."""
    for text in _DECKS.values():
        on = _slot(text, monkeypatch, True, dialect="nec5")
        assert on == _slot(text, monkeypatch, False, dialect="nec5")


def test_outside_a_printout_line_2_names_what_was_tried(monkeypatch):
    """With no drop-in record (`_served.scope`) nothing is known about the
    solves, so `stamp` names the feature as tried, as before; inside one
    with no solve recorded, it names nothing."""
    _only_feed_break(monkeypatch, True)
    assert _features.stamp(solver="bspline", basis="bs2") == "+feed_break"
    with _served.scope():
        assert _features.stamp(solver="bspline", basis="bs2") == ""


# ---- the executables' C++ route: the same decisions, byte for byte ------------


def _blas():
    acc = _accel.acc
    if acc is None or not hasattr(acc, "bspline_nec4_printout"):
        pytest.skip("needs the extension's bspline_nec4_printout hook")
    if sys.version_info < (3, 12):
        pytest.skip("the reader copies CPython 3.12's float rules")
    try:
        return acc, rc.blas_addresses("bs2")
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")


def _cxx(acc, blas, text, marker):
    version, variant, _overlay = rc.pc.stamp()
    return acc.bspline_nec4_printout(
        text.encode("latin-1"),
        blas,
        version,
        variant,
        marker,
        arrays=True,
        features=["feed_break"],
    )


@pytest.mark.parametrize("name", sorted(_DECKS))
def test_the_cxx_route_decides_the_guard_and_line_2_as_python(name, monkeypatch):
    """The in-process hook the nec42-bs2 executable is built from, handed
    the tried tail Python composes outside a printout (`+feed_break`),
    prints what the Python slot prints inside one: line 2 dropping the
    feature where the break does not act, and every byte and every solve's
    arrays to the bit; the basis grows by two where it acts (the break ran
    on the C++ side) and not at all where it is declined."""
    acc, blas = _blas()
    text = _DECKS[name]
    _only_feed_break(monkeypatch, True)
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    with _served.scope(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        py, py_solves = rc.py_arrays(text)
    tail = _features.stamp(solver=_features.basis_solver("bs2"))
    assert tail == "+feed_break"
    ok, cxx, cxx_solves = _cxx(acc, blas, text, tail)
    assert ok, cxx
    assert py.split("\n")[1] == cxx.split("\n")[1]
    assert ("+feed_break" in cxx.split("\n")[1]) is _ACTS[name]
    a, na = rc.mask(py)
    b, nb = rc.mask(cxx)
    assert rc.first_difference(a, b) is None, rc.first_difference(a, b)
    assert na == nb
    assert rc.arrays_difference(py_solves, cxx_solves) is None
    n_seg = {"kept61": 61, "declined29": 29, "run21": 21}[name]
    grew = {s[0].shape[0] - n_seg for s in cxx_solves}
    assert grew == {2 if _ACTS[name] else 0}, grew


@pytest.mark.parametrize(
    ("marker", "shown"),
    [
        ("+feed_break", ""),
        ("+feed_break uncertified on this platform", ""),
        ("+pair_reuse+feed_break", " +pair_reuse"),
        (
            "+feed_break+pair_reuse uncertified on this platform",
            " +pair_reuse uncertified on this platform",
        ),
    ],
)
def test_the_cxx_line_2_drops_only_the_token(marker, shown):
    """`served::line2_marker` on a declined deck: the `+feed_break` token
    goes, the rest of the tail stays, and an "uncertified" note left with no
    feature goes with it."""
    acc, blas = _blas()
    ok, cxx, _solves = _cxx(acc, blas, _DECKS["declined29"], marker)
    assert ok, cxx
    version, variant, _overlay = rc.pc.stamp()
    assert cxx.split("\n")[1] == f" momwire {version} bs2 {variant}{shown}"
