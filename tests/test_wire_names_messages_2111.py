"""Messages a deck run reaches name the DECK's wires (momwire#2111).

Follow-up to #2088: the radius-step advisory named GW tags through
`wire_labels`; the messages here still printed momwire's zero-based wire
index, which matches neither a tag nor a line order. Every deck below writes
tags 7, 3 and 12 in that order, so a tag, a line number and a solver index
are three different numbers.

Through a deck the message says "wire 3". Through the Python API (no labels)
the advisories say "wire index 1" and call it that; the messages the C++
front cores print too (zero length, a copy that cannot merge on the bspline,
sinusoidal and razor families, a node gap on bspline, razor and sg), which
have no labels to read, keep their index words on a deck run as well, so an
executable and Python print one sentence. Naming those by tag needs the tags
threaded into the C++ front cores: a follow-up.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from momwire._wire_spec import DuplicateWire
from momwire.bspline import BSplineSolver
from momwire.sinusoidal import SinusoidalSolver
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

_BIN = Path(sys.executable).parent

_FR = "GE 0\nFR 0 1 0 0 299.7925\n"
_DRIVE = "EX 0 7 6 0 1\nXQ\nEN\n"
_DIPOLE = "GW 7 11 0 0 -.25 0 0 .25 .001\n"
_PARASITE = "GW 3 9 .2 0 -.23 .2 0 .23 .001\n"
_COPY = "GW 12 9 .2 0 .23 .2 0 -.23 .001\n"
_COPY7 = "GW 12 7 .2 0 .23 .2 0 -.23 .001\n"


def _deck(*wires: str) -> str:
    return "CM names\nCE\n" + "".join(wires) + _FR + _DRIVE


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
        timeout=300,
    )
    return done.stdout + "\n" + done.stderr


# -- a wire listed twice ----------------------------------------------------


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_the_duplicate_wire_advisory_names_the_gw_tags(basis):
    from momwire.dropin.nec5._shell import render

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(_deck(_DIPOLE, _PARASITE, _COPY), basis=basis)
    (msg,) = [str(w.message) for w in caught if w.category is DuplicateWire]
    assert "wires 3 and 12." in msg, msg
    assert "wire indices" not in msg


def test_a_card_cut_into_pieces_names_its_pair_once():
    """The mesh cuts GW 3 and GW 12 into several solver wires each; every
    piece pairs with its twin, and the advisory says the tags once."""
    from momwire.dropin.nec5._shell import render

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(_deck(_DIPOLE, _PARASITE, _COPY), basis="bs2")
    (msg,) = [str(w.message) for w in caught if w.category is DuplicateWire]
    assert msg.count("3 and 12") == 1, msg
    assert " 1 wire(s) listed twice" in msg, msg


def test_the_python_api_says_indices():
    wires = [
        np.array([(0.0, 0, 0), (0, 0, 1)]),
        np.array([(0.2, 0, 0), (0.2, 0, 1)]),
        np.array([(0.2, 0, 1), (0.2, 0, 0)]),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SinusoidalSolver(
            wires=wires,
            n_per_edge_per_wire=[[5], [5], [5]],
            wavelength=3.0,
            feeds=[(0, None, 1 + 0j)],
        )
    (msg,) = [str(w.message) for w in caught if w.category is DuplicateWire]
    assert "wire indices 1 and 2." in msg, msg


def test_a_copy_that_cannot_merge_is_refused_in_the_gw_tags():
    """GW 12 has seven segments where GW 3 has nine: the constructor's
    refusal names the tags and tells the deck's author which card to delete."""
    out = _run(_deck(_DIPOLE, _PARASITE, _COPY7), "momwire-nec2c-pulse")
    assert "wires 3 and 12 are the same wire listed twice" in out, out[-900:]
    assert "Delete wire 12," in out
    assert "wires 1 and 2" not in out


def test_the_harrington_junctions_refusal_names_the_gw_tags():
    out = _run(_deck(_DIPOLE, _PARASITE, _COPY), "momwire-nec2c-pulse")
    assert "wires 3 and 12 are the same wire listed twice" in out, out[-900:]
    assert "Delete wire 12, or let the junctions be inferred" in out


# -- the other sites, through the constructor a deck reaches ----------------
#
# A deck cannot reach these two: the deck layer refuses a zero-length span
# first (by node tolerance), and a node gap is spelled only by a dialect that
# names its wires itself. The constructor is the seam that takes the deck's
# labels, so it is driven with them.

_LABELS = [(7,), (3,), (12,)]


def _three_wires(zero_second: bool = False):
    second = (0.2, 0, 0) if zero_second else (0.2, 0, 1.0)
    return [
        np.array([(0.0, 0, 0), (0, 0, 1)]),
        np.array([(0.2, 0, 0), second]),
        np.array([(0.4, 0, 0), (0.4, 0, 1)]),
    ]


def _solve(cls, **kw):
    """The geometry walk that finds a zero-length span runs at the first
    solve, not in the constructor."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = cls(
            wires=_three_wires(zero_second=True),
            n_per_edge_per_wire=[[5], [5], [5]],
            wavelength=3.0,
            feeds=[(0, None, 1 + 0j)],
            **kw,
        )
        return solver.compute_impedance()


@pytest.mark.parametrize("cls", [SinusoidalSolver, BSplineSolver])
def test_a_zero_length_span_keeps_its_index_on_a_deck_run(cls):
    with pytest.raises(ValueError, match=r"wire 1 edge 0 has zero length"):
        _solve(cls, wire_labels=_LABELS)


@pytest.mark.parametrize("cls", [SinusoidalSolver, BSplineSolver])
def test_a_zero_length_span_through_the_api_is_the_same_words(cls):
    with pytest.raises(ValueError, match=r"wire 1 edge 0 has zero length"):
        _solve(cls)


# -- a crossing node's advisory ---------------------------------------------


def _crossing_advisory(**kw) -> str:
    from test_crossing_serve_524 import fan_rise_deck

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BSplineSolver(**fan_rise_deck(n_radials=2), **kw).compute_impedance()
    (msg,) = [str(w.message) for w in caught if "crossing node:" in str(w.message)]
    return msg


def test_the_coarse_crossing_node_names_the_gw_tag():
    """The monopole is the third solver wire and the card GW 12."""
    msg = _crossing_advisory(wire_labels=[(7,), (3,), (12,)])
    assert msg.startswith("crossing node: wire 12's end is the above member"), msg
    assert "wire 2's" not in msg


def test_the_coarse_crossing_node_through_the_api_says_index():
    msg = _crossing_advisory()
    assert msg.startswith("crossing node: wire index 2's end is the above member")


# -- a series node gap -------------------------------------------------------


def _gap_solver(cls, node_gaps, **kw):
    wires = [
        np.array([(0.0, 0, 0), (0, 0, 1)]),
        np.array([(0.0, 0, 1), (0, 0, 2)]),
        np.array([(0.4, 0, 0), (0.4, 0, 1)]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(
            wires=wires,
            n_per_edge_per_wire=[[5], [5], [5]],
            wavelength=3.0,
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=node_gaps,
            **kw,
        )


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalGalerkinSolver])
def test_a_node_gap_off_a_junction_keeps_its_index_on_a_deck_run(cls):
    """The third solver wire (GW 12) has no junction at its start."""
    with pytest.raises(ValueError, match=r"the start of wire 2 is not a member"):
        _gap_solver(cls, [(2, "start", 1.0)], wire_labels=_LABELS)


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalGalerkinSolver])
def test_a_node_gap_off_a_junction_through_the_api_is_the_same_words(cls):
    with pytest.raises(ValueError, match=r"the start of wire 2 is not a member"):
        _gap_solver(cls, [(2, "start", 1.0)])


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalGalerkinSolver])
def test_a_node_gap_listed_twice_keeps_its_index_on_a_deck_run(cls):
    with pytest.raises(ValueError, match=r"the end of wire 0 is listed twice"):
        _gap_solver(cls, [(0, "end", 1.0), (0, "end", 2.0)], wire_labels=_LABELS)


@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_an_unmergeable_copy_keeps_its_index_where_a_c_plus_plus_twin_says_it(basis):
    """bspline and sinusoidal have a C++ front core that says this sentence
    in indices, so a deck run does too (the pulse family has none, and names
    tags: the test above)."""
    from momwire.deck import build_solver, parse

    deck = _deck(_DIPOLE, _PARASITE, _COPY7).replace("EX 0 7 6 0 1", "EX 0 7 6 0 1.")
    with pytest.raises(ValueError, match=r"wires 1 and 2 are the same wire listed"):
        build_solver(parse(deck), basis=basis, wire_names=[7, 3, 12])
