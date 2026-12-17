"""The rest of the messages a deck run reaches name the DECK's wires
(momwire#2111, after `test_wire_names_messages_2111.py`).

Every deck here writes tags 7, 12 and 9 in that order and puts the wire the
message is about on GW 9, which the importer makes solver wire 2 or 3: a tag,
a line number and a solver index are different numbers, so a message that
still printed the index fails the assertion on its tag. Each deck goes
through the real launcher process (the importer, the mesh and the
constructor are the production ones).

Where a message has a C++ twin (the NEC-4.2 build's zero-length span, the
sinusoidal front's buried wire, the B-spline front's in-plane edge and
stand-off floor), the NEC-4.2 executable's printout is held equal to
Python's on the same deck, so the twin names the tag too.

Through the Python API (no deck) the Python-only advisories name the index
and say so ("wire index 1"); the C++-twinned refusals keep their old words
("wire 1"), which the front cores also say without labels.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

from momwire import _wire_spec
from momwire.pulse import PulseSolver
from momwire.sinusoidal import SinusoidalSolver

_BIN = pathlib.Path(sys.executable).parent
ROOT = pathlib.Path(__file__).resolve().parent.parent

_TAIL = "EX 0 {ft} {fs} 0 1 0\nFR 0 1 0 0 14 0\nXQ\nEN\n"
_FREE = "GE 0\n"
_PEC = "GE 1\nGN 1\n"
_REFL = "GE 1\nGN 0 0 0 0 13 0.005\n"
_REFL_BURIED = "GE -1\nGN 0 0 0 0 13 0.005\n"
_SOMM = "GE 1\nGN 2 0 0 0 13 0.005\n"
_SOMM_BURIED = "GE -1\nGN 2 0 0 0 13 0.005\n"
_GW7 = "GW 7 11 5 0 1 5 0 11 0.001"
_GW12 = "GW 12 11 2 0 1 2 0 11 0.001"


def _deck(gw9: str, ground: str, feed=(7, 6), *, gw12: str = _GW12) -> str:
    return (
        "CM wire names\nCE\n"
        + "\n".join([_GW7, gw12, gw9])
        + "\n"
        + ground
        + _TAIL.format(ft=feed[0], fs=feed[1])
    )


# The decks, one per message.
ZERO_LENGTH = _deck("GW 9 1 1 1 5 1 1 5 0.001", _FREE)
BELOW_PEC = _deck("GW 9 11 1 0 -3 1 0 -1 0.001", _PEC)
BELOW_REFL = _deck("GW 9 11 1 0 -3 1 0 -1 0.001", _REFL_BURIED)
REFL_CONTACT = _deck("GW 9 11 0 0 0 0 0 5 0.001", _REFL)
IN_PLANE = _deck("GW 9 11 0 0 0 0 3 0 0.001", _PEC)
STAND_OFF = _deck("GW 9 11 0 3 0.0011 3 3 0.0011 0.001", _SOMM)
SHORT_SEGMENTS = _deck("GW 9 101 4 0 1 4 0 1.1 0.005", _FREE)
GAP_FLOOR = _deck("GW 9 41 4 0 1 4 0 1.2 0.01", _FREE, feed=(9, 21))
NEAR_SURFACE = _deck("GW 9 11 0 3 -0.0015 3 3 -0.0015 0.001", _SOMM_BURIED)
# GW 9 rises through the plane from a buried radial, GW 12, joined at depth.
CROSSING = _deck(
    "GW 9 10 0 0 -1 0 0 4 0.001",
    _SOMM_BURIED,
    gw12="GW 12 10 0 0 -1 3 0 -1 0.001",
)


def _launcher(name: str) -> str:
    path = _BIN / name
    if not path.exists():
        pytest.skip(f"{name} is not installed beside this interpreter")
    return str(path)


def _run(deck: str, launcher: str) -> str:
    """stdout and stderr of one launcher run, advisories shown."""
    env = {"PATH": str(_BIN), "MOMWIRE_ADVISORIES": "deck"}
    done = subprocess.run(
        [_launcher(launcher), "-", "-"],
        input=deck,
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=600,
    )
    return done.stdout + "\n" + done.stderr


def _line(out: str, needle: str) -> str:
    hits = [ln for ln in out.splitlines() if needle in ln]
    assert hits, out[-1500:]
    return hits[0]


# -- through a deck ----------------------------------------------------------

_DECK_CASES = [
    # (id, deck, launcher, the words the message names the wire in)
    (
        "zero-length-nec2c",
        ZERO_LENGTH,
        "momwire-nec2c-sinusoidal",
        "wire 9 has a span whose two ends fall on one node",
    ),
    (
        "zero-length-nec42",
        ZERO_LENGTH,
        "momwire-nec42-bs2",
        "wire 9 has a span whose two ends fall on one node",
    ),
    (
        "below-pec-sinusoidal",
        BELOW_PEC,
        "momwire-nec2c-sinusoidal",
        "wire 9 runs below the ground plane (min z = -3 < ground_z = 0) over a "
        "PERFECTLY",
    ),
    (
        "below-pec-bs2",
        BELOW_PEC,
        "momwire-nec2c-bs2",
        "wire 9 runs below the ground plane (min z = -3 < ground_z = 0) over a "
        "PERFECTLY",
    ),
    (
        "below-refl-bs2",
        BELOW_REFL,
        "momwire-nec2c-bs2",
        "wire 9 runs below the ground plane (min z = -3 < ground_z = 0) under "
        "ground_model='refl-coef'",
    ),
    (
        "refl-contact-sinusoidal",
        REFL_CONTACT,
        "momwire-nec2c-sinusoidal",
        "wire 9 start lies in the ground plane: ground CONTACT under",
    ),
    (
        "refl-contact-bs2",
        REFL_CONTACT,
        "momwire-nec2c-bs2",
        "wire 9 start lies in the ground plane: ground CONTACT under",
    ),
    (
        "in-plane-nec2c",
        IN_PLANE,
        "momwire-nec2c-bs2",
        "wire 9 has an edge lying in the ground plane",
    ),
    (
        "in-plane-nec42",
        IN_PLANE,
        "momwire-nec42-bs2",
        "wire 9 has an edge lying in the ground plane",
    ),
    (
        "stand-off-nec2c",
        STAND_OFF,
        "momwire-nec2c-bs2",
        "wire 9 runs at h = 1.100 mm above the interface",
    ),
    (
        "stand-off-nec5",
        STAND_OFF,
        "momwire-nec5-bs2",
        "wire 9 runs at h = 1.100 mm above the interface",
    ),
    (
        "pulse-below",
        BELOW_PEC,
        "momwire-nec2c-pulse",
        "wire 9 dips below the ground plane",
    ),
    (
        "pulse-touches",
        REFL_CONTACT,
        "momwire-nec2c-pulse",
        "wire 9 touches the ground plane",
    ),
    (
        "short-segments",
        SHORT_SEGMENTS,
        "momwire-nec2c-sinusoidal",
        "ShortSegments: SinusoidalSolver: wire 9 has segments 0.198 radii long",
    ),
    (
        "gap-floor",
        GAP_FLOOR,
        "momwire-nec2c-bs2",
        "the reactance depends on the mesh at source 0 (wire 9 at 0.1 m)",
    ),
    (
        "near-surface",
        NEAR_SURFACE,
        "momwire-nec2c-bs2",
        "to (3, 3, -0.0015) m (wire 9) stays that close",
    ),
]


@pytest.mark.parametrize(
    "deck, launcher, words",
    [c[1:] for c in _DECK_CASES],
    ids=[c[0] for c in _DECK_CASES],
)
def test_a_deck_run_names_the_gw_tag(deck, launcher, words):
    out = _run(deck, launcher)
    assert words in out, out[-1500:]
    assert "wire index" not in out and "momwire wire" not in out


def test_razor_s_coarse_crossing_node_names_the_gw_tag():
    """razor2p kept no labels, so its crossing-node advisory said "wire index
    2" on a deck. The below member is GW 9's buried piece."""
    line = _line(_run(CROSSING, "momwire-nec5-razor2p"), "crossing node:")
    assert "crossing node: wire 9's end is the below member" in line, line


def test_the_coarse_node_s_sloping_arm_names_the_gw_tag():
    """The crossing-node advisory named its node by tag (the first part of
    #2111) but the sloping arm that sets L_min by its index."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_node_grading_floor_926 import crossing_deck

    from momwire import _crossing_fill
    from momwire.bspline import BSplineSolver

    s = BSplineSolver(**crossing_deck("slope"))
    arms = s._crossing_node_members(s._crossing_junctions(), s._wire_media())
    (above,) = [a for a in arms if a.side == "above"]
    labels = [(100 + w,) for w in range(len(s.wires_polylines))]
    texts = []
    for kw in ({"wire_labels": labels}, {}):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _crossing_fill.warn_coarse_node(arms, **kw)
        (msg,) = [
            str(w.message)
            for w in rec
            if w.category is _crossing_fill.CoarseCrossingNode
        ]
        texts.append(msg)
    assert f"(wire {100 + above.wire} leaves the node on a" in texts[0], texts[0]
    assert f"(wire index {above.wire} leaves the node on a" in texts[1], texts[1]


# -- through the Python API: the index, and the C++ twins' words ------------


def _two_wires(z_second: float, *, n_second: int = 5, length: float = 1.0):
    return [
        np.array([(0.0, 0, 1.0), (0, 0, 2.0)]),
        np.array([(0.5, 0, z_second), (0.5, 0, z_second + length)]),
    ]


def test_the_short_segment_advisory_through_the_api_says_index():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SinusoidalSolver(
            wires=_two_wires(1.0, length=0.1),
            n_per_edge_per_wire=[[5], [101]],
            wavelength=20.0,
            wire_radius=0.005,
            feeds=[(0, None, 1 + 0j)],
        )
    (msg,) = [str(w.message) for w in caught if w.category is _wire_spec.ShortSegments]
    assert "SinusoidalSolver: wire index 1 has segments" in msg, msg


def test_the_pulse_ground_refusal_through_the_api_says_index():
    with pytest.raises(ValueError, match=r"^wire index 1 dips below the ground"):
        PulseSolver(
            wires=_two_wires(-3.0, length=2.0),
            n_per_edge_per_wire=[[5], [5]],
            wavelength=20.0,
            wire_radius=0.001,
            feeds=[(0, None, 1 + 0j)],
            ground_z=0.0,
        )


def test_a_c_plus_plus_twinned_refusal_through_the_api_keeps_its_words():
    """No labels: the sentence the sinusoidal front core says too."""
    with pytest.raises(ValueError, match=r"^wire 1 runs below the ground plane"):
        SinusoidalSolver(
            wires=_two_wires(-3.0, length=2.0),
            n_per_edge_per_wire=[[5], [5]],
            wavelength=20.0,
            wire_radius=0.001,
            feeds=[(0, None, 1 + 0j)],
            ground_z=0.0,
        ).compute_impedance()


def test_the_wire_name_helper():
    labels = [(7,), (3, 12), None, ()]
    assert _wire_spec.wire_name(labels, 0) == "wire 7"
    assert _wire_spec.wire_name(labels, 1) == "wires 3 and 12 (chained into one)"
    assert _wire_spec.wire_name(labels, 2) == "wire index 2"
    assert _wire_spec.wire_name(labels, 3, bare=True) == "wire 3"
    assert _wire_spec.wire_name(None, 5, bare=True) == "wire 5"


# -- the NEC-4.2 executable's twins print the same tag ----------------------


def _compare_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_run_compare_2111",
        ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def nec4_run():
    if sys.version_info < (3, 12):
        pytest.skip("the reader copies CPython 3.12's float rules")
    from momwire import _accel

    if _accel.acc is None or not hasattr(_accel.acc, "sinusoidal_nec4_printout"):
        pytest.skip("no compiled accelerator with the NEC-4.2 run half")
    rc = _compare_module()
    try:
        rc.blas_addresses()
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")
    return rc, _accel.acc


_TWIN_CASES = [
    (
        "zero-length-sinusoidal",
        ZERO_LENGTH,
        "sinusoidal",
        "wire 9 has a span whose two ends fall on one node",
    ),
    (
        "zero-length-bs2",
        ZERO_LENGTH,
        "bs2",
        "wire 9 has a span whose two ends fall on one node",
    ),
    (
        "below-pec-sinusoidal",
        BELOW_PEC,
        "sinusoidal",
        "wire 9 runs below the ground plane (min z = -3 < ground_z = 0)",
    ),
    ("in-plane-bs2", IN_PLANE, "bs2", "wire 9 has an edge lying in the ground plane"),
    ("stand-off-bs2", STAND_OFF, "bs2", "wire 9 runs at h = 1.100 mm above"),
]


@pytest.mark.parametrize(
    "deck, basis, words",
    [c[1:] for c in _TWIN_CASES],
    ids=[c[0] for c in _TWIN_CASES],
)
def test_the_nec42_executable_names_the_same_tag(deck, basis, words, nec4_run):
    rc, acc = nec4_run
    ok, cxx = rc.cxx_printout(deck, acc, basis=basis)
    assert ok, cxx[:400]
    assert words in cxx, cxx[-1200:]
    py, _ = rc.mask(rc.py_printout(deck, basis=basis))
    assert rc.first_difference(py, rc.mask(cxx)[0]) is None
