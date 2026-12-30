"""Collinear cards are chained on the node-gap spelling (momwire#2507).

Decision (Steve, 2026-12-30), option 1: "Chain collinear, same-radius cards
that meet at a degree-2 node with no port into one piece, carrying C1 through
the joint." `momwire.dropin.nec5._serve._chain_collinear` does it, and the C++
seam (`_nec5_seam_core.cpp`, the nec5-bs2 executable's) does it alike.

Why: bs2's expansion is C0 at a junction of two piece ends. A dipole spelled
as two cards meeting at its feed's neighbour node read +0.34 omega eps0 a in
feed admittance away from the one-card spelling at every mesh N 36 to 972 and
both radii 3 mm and 1 cm (0.7 % of Zin at 1 cm), where the licensed NEC-5
(black box) reads the two alike. Chained, the joint is an interior knot and
the two spellings print the same numbers.

Held here: the chained mesh (one polyline whose edges are the cards' runs,
elements in deck order), the two spellings printing alike, a tripwire that
the split comes back with the chain disabled, every joint that stays a
junction (a bend, a radius step, three ends, a port, load or network end on
the joint, cards running opposite ways, different wire loading, a ground
plane, a crossing junction on either card, a delta-gap basis), and the C++
seam agreeing with the Python one.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from momwire import BSplineSolver, RazorSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import close_deck, render

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "scripts" / "core_split"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
EPS0 = 8.854187817e-12
OMEGA = 2 * math.pi * 300e6
TAIL = "GE 0\nFR 0 1 0 0 300.0 0\n"


def _deck(wires, cards="", tail=TAIL):
    return f"CM invented: momwire#2507\nCE\n{wires}{tail}{cards}XQ\nEN\n"


def _dipole(two_cards, n, a):
    """A 0.5 m dipole on z, fed one segment past its centre: two cards
    meeting at the centre, fed at node 1 of the second, or one card."""
    half = n // 2
    if two_cards:
        wires = f"GW 1 {half} 0 0 -0.25 0 0 0 {a}\nGW 2 {half} 0 0 0 0 0 0.25 {a}\n"
        return _deck(wires, "EX 0 2 1 0 1.0 0\n")
    return _deck(f"GW 1 {n} 0 0 -0.25 0 0 0.25 {a}\n", f"EX 0 1 {half + 1} 0 1.0 0\n")


def _mesh(text, solver_class=BSplineSolver):
    deck = parse_nec5(close_deck(text))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _serve.build_mesh(
            deck, _serve.structure_of(deck), solver_class=solver_class
        )


def _chains(text, solver_class=BSplineSolver):
    return [
        (p.labels, p.edge_elements)
        for p in _mesh(text, solver_class).pieces
        if p.edge_counts
    ]


def _printout(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return render(close_deck(text), basis="bs2")


def _input_z(out):
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 6:
                    return complex(float(nums[4]), float(nums[5]))
    raise AssertionError("no ANTENNA INPUT PARAMETERS row")


def _currents(out):
    lines = out.splitlines()
    i = next(i for i, line in enumerate(lines) if "Wire Currents" in line)
    rows = []
    for line in lines[i + 1 :]:
        t = line.split()
        if len(t) >= 10 and t[0].isdigit() and t[1].isdigit():
            rows.append(complex(float(t[6]), float(t[7])))
        elif rows:
            break
    return rows


def test_the_split_dipole_is_one_piece_through_its_joint():
    """N 36: card 1's 18 elements and card 2's first (cut at the feed) are
    one piece, a polyline whose edges are the two runs; the rest of card 2
    is the piece past the gap. Deck element e reads piece element e."""
    mesh = _mesh(_dipole(True, 36, 0.01))
    head, rest = mesh.pieces
    assert (head.labels, head.edge_elements, head.n_elements) == ((1, 2), [18, 1], 19)
    assert head.points.tolist() == [[0, 0, -0.25], [0, 0, 0], [0, 0, 0.25 / 18]]
    assert (rest.labels, rest.edge_elements) == ((2,), [17])
    assert [sorted(j) for j in mesh.junctions] == [[(0, "end"), (1, "start")]]
    assert mesh.element_of == [(0, e) for e in range(19)] + [(1, e) for e in range(17)]
    (site,) = mesh.sites
    assert (site.piece, site.end, site.sign) == (1, "start", 1.0)


@pytest.mark.parametrize("a", [0.003, 0.01])
@pytest.mark.parametrize("n", [36, 108])
def test_the_split_dipole_prints_the_one_card_dipole(n, a):
    """The issue's ladder, first two rungs: the two spellings print the same
    Zin and the same current in every element (the report's 324 and 972
    rungs do too)."""
    two = _printout(_dipole(True, n, a))
    one = _printout(_dipole(False, n, a))
    assert _input_z(two) == _input_z(one)
    assert _currents(two) == _currents(one)


def test_the_split_comes_back_without_the_chain(monkeypatch):
    """Tripwire: with `_chain_collinear` a no-op (main before #2507), the
    split spelling is +0.34 omega eps0 a off again (1 cm, N 36), and with it
    the two agree. A chain that stopped being applied fails here."""
    a = 0.01
    s = OMEGA * EPS0 * a
    y1 = 1 / _input_z(_printout(_dipole(False, 36, a)))
    chained = (1 / _input_z(_printout(_dipole(True, 36, a))) - y1) / s
    assert abs(chained) < 1e-3, chained
    monkeypatch.setattr(_serve, "_chain_collinear", lambda *args, **kwargs: None)
    split = (1 / _input_z(_printout(_dipole(True, 36, a))) - y1) / s
    assert 0.30 < split.imag < 0.42 and abs(split.real) < 0.05, split


def test_three_cards_chain_through_two_joints():
    """Three cards on one line, cut at a feed on card 2 and a load on card 3:
    the runs on each side of every cut chain, element numbering the deck's."""
    wires = (
        "GW 1 7 0 0 -0.25 0 0 -0.05 0.01\n"
        "GW 2 9 0 0 -0.05 0 0 0.1 0.01\n"
        "GW 3 5 0 0 0.1 0 0 0.25 0.01\n"
    )
    mesh = _mesh(_deck(wires, "EX 0 2 4 0 1.0 0\nLD 4 3 2 2 50 10\n"))
    assert [(p.labels, p.edge_elements) for p in mesh.pieces] == [
        ((1, 2), [7, 4]),
        ((2, 3), [5, 2]),
        ((3,), [3]),
    ]
    assert mesh.element_of == (
        [(0, e) for e in range(11)]
        + [(1, e) for e in range(7)]
        + [(2, e) for e in range(3)]
    )


def test_a_chain_follows_the_line_not_the_card_order():
    """Card 2 written first: the chain still runs card 1 then card 2 (the
    line's direction), placed where its head card's piece was; card 2's
    deck elements read the chain past card 1's, and it prints the one-card
    dipole's Zin, its current table in deck order."""
    text = _deck(
        "GW 2 9 0 0 0 0 0 0.25 0.01\nGW 1 9 0 0 -0.25 0 0 0 0.01\n",
        "EX 0 2 2 0 1.0 0\n",
    )
    mesh = _mesh(text)
    assert [(p.labels, p.edge_elements) for p in mesh.pieces] == [
        ((2,), [7]),
        ((1, 2), [9, 2]),
    ]
    assert mesh.element_of == (
        [(1, 9), (1, 10)] + [(0, e) for e in range(7)] + [(1, e) for e in range(9)]
    )
    one = _printout(_deck("GW 1 18 0 0 -0.25 0 0 0.25 0.01\n", "EX 0 1 11 0 1.0 0\n"))
    out = _printout(text)
    assert _input_z(out) == _input_z(one)
    i, j = _currents(out), _currents(one)
    assert i == j[9:] + j[:9]


_A = "GW 1 9 0 0 -0.25 0 0 0 0.01\n"
_B = "GW 2 9 0 0 0 0 0 0.25 0.01\n"
_KEPT = {
    "bent": (_A + "GW 2 9 0 0 0 0 0.05 0.25 0.01\n", "EX 0 2 1 0 1.0 0\n", TAIL),
    "radius step": (_A + "GW 2 9 0 0 0 0 0 0.25 0.008\n", "EX 0 2 1 0 1.0 0\n", TAIL),
    "three ends": (_A + _B + "GW 3 5 0 0 0 0.1 0 0 0.01\n", "EX 0 2 1 0 1.0 0\n", TAIL),
    "port on card 2's node -1": (_A + _B, "EX 0 2 -1 0 1.0 0\n", TAIL),
    "port on card 1's last node": (_A + _B, "EX 0 1 9 0 1.0 0\n", TAIL),
    "load on the joint": (_A + _B, "EX 0 2 3 0 1.0 0\nLD 0 1 9 9 0 1e-7 0\n", TAIL),
    "TL end on the joint": (
        _A + _B + "GW 3 3 1 0 0 1 0 0.1 0.01\n",
        "EX 0 3 2 0 1.0 0\nTL 1 9 3 2 50 0.5 0 0 0 0\n",
        TAIL,
    ),
    "end 2 to end 2": (_A + "GW 2 9 0 0 0.25 0 0 0 0.01\n", "EX 0 2 8 0 1.0 0\n", TAIL),
    "end 1 to end 1": (
        "GW 1 9 0 0 0 0 0 -0.25 0.01\n" + _B,
        "EX 0 2 1 0 1.0 0\n",
        TAIL,
    ),
    "a bend of 4e-4 rad": (
        _A + "GW 2 9 0 0 0 0 0.0001 0.25 0.01\n",
        "EX 0 2 1 0 1.0 0\n",
        TAIL,
    ),
    "conductivity on one card": (_A + _B, "EX 0 2 1 0 1.0 0\nLD 5 1 0 0 5.8e7\n", TAIL),
    "the joint in a finite ground": (
        "GW 1 9 0 0 -1 0 0 0 0.01\nGW 2 9 0 0 0 0 0 1 0.01\n",
        "EX 0 2 1 0 1.0 0\n",
        "GE -1\nGN 2 0 0 0 13 0.005\nFR 0 1 0 0 30.0 0\n",
    ),
    "a card ending on a crossing node": (
        "GW 1 4 0 0 -0.5 0 0 -0.1 0.01\nGW 2 2 0 0 -0.1 0 0 0 0.01\n"
        "GW 3 9 0 0 0 0 0 1 0.01\n",
        "EX 0 3 1 0 1.0 0\n",
        "GE -1\nGN 2 0 0 0 13 0.005\nFR 0 1 0 0 30.0 0\n",
    ),
    "a repeated tag": (_A + "GW 1 9 0 0 0 0 0 0.25 0.01\n", "EX 0 1 3 0 1.0 0\n", TAIL),
}


@pytest.mark.parametrize("case", sorted(_KEPT))
def test_these_joints_stay_junctions(case):
    """Each breaks one part of the condition, so its joint stays two piece
    ends meeting in a junction, as before #2507."""
    wires, cards, tail = _KEPT[case]
    text = _deck(wires, cards, tail)
    assert _chains(text) == []
    # the same wires with nothing breaking the condition DO chain, so each
    # case above is held off by its one difference
    assert _chains(_deck(_A + _B, "EX 0 2 1 0 1.0 0\n")) == [((1, 2), [9, 1])]


def test_a_straight_split_under_the_tolerance_chains():
    """Card 2 leaning 1e-8 rad off card 1 (a written coordinate's last
    figure): chained, under `_CHAIN_SINE`."""
    text = _deck(_A + "GW 2 9 0 0 0 2.5e-9 0 0.25 0.01\n", "EX 0 2 1 0 1.0 0\n")
    assert _chains(text) == [((1, 2), [9, 1])]


def test_the_delta_gap_bases_keep_every_joint():
    """razor2p spells the feed as a delta gap on the uncut card: no chain."""
    assert _chains(_dipole(True, 36, 0.01), RazorSolver) == []


def _module(name):
    spec = importlib.util.spec_from_file_location(
        f"core_split_{name}", SPLIT / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CXX_DECKS = {
    "split dipole": _dipole(True, 36, 0.01),
    "three cards": _deck(
        "GW 1 7 0 0 -0.25 0 0 -0.05 0.01\n"
        "GW 2 9 0 0 -0.05 0 0 0.1 0.01\n"
        "GW 3 5 0 0 0.1 0 0 0.25 0.01\n",
        "EX 0 2 4 0 1.0 0\nLD 4 3 2 2 50 10\n",
    ),
    "card order reversed": _deck(
        "GW 2 9 0 0 0 0 0 0.25 0.01\nGW 1 9 0 0 -0.25 0 0 0 0.01\n",
        "EX 0 2 2 0 1.0 0\n",
    ),
    "same conductivity": _deck(
        _A + _B, "EX 0 2 1 0 1.0 0\nLD 5 1 0 0 5.8e7\nLD 5 2 0 0 5.8e7\n"
    ),
    **{case: _deck(*_KEPT[case]) for case in sorted(_KEPT)},
}


@pytest.mark.parametrize("case", sorted(_CXX_DECKS))
def test_the_cxx_seam_chains_as_python_does(case):
    """The nec5-bs2 executable's seam (`nec5_bspline_seam`), field for field
    against the Python one (`bspline_seam_compare`): the solver's keyword
    arguments (edge_elements and wire_labels carry the chain), the mesh, and
    its `chains`."""
    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec5_bspline_seam"):
        pytest.skip("no accelerator with the C++ bspline seam loaded")
    sys.path.insert(0, str(SPLIT))
    try:
        bsc = _module("bspline_seam_compare")
    finally:
        sys.path.remove(str(SPLIT))
    text = close_deck(_CXX_DECKS[case])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row, bad = bsc.compare(text, acc)
    assert bad == []
    assert row.get("compared"), row


@pytest.mark.skipif(
    not (
        os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
        and os.environ.get("MOMWIRE_STANDALONE_BASIS") == "bs2"
    ),
    reason="no nec5-bs2 standalone executable named",
)
@pytest.mark.parametrize("case", sorted(_CXX_DECKS))
def test_the_executable_prints_python_s_bytes(case, tmp_path):
    """The nec5-bs2 standalone executable prints the Python seam's printout,
    line 2 (the engine stamp) masked."""
    sys.path.insert(0, str(SPLIT))
    try:
        pc = _module("printout_compare")
    finally:
        sys.path.remove(str(SPLIT))
    deck = tmp_path / "in.nec"
    deck.write_text(_CXX_DECKS[case])
    env = dict(
        os.environ, MOMWIRE_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    r = subprocess.run(
        [os.environ["MOMWIRE_RAZOR2P_STANDALONE_EXE"], "in.nec", "out.txt"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r
    exe = (tmp_path / "out.txt").read_bytes().decode("latin-1").splitlines()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        py = pc.python_printout(close_deck(_CXX_DECKS[case]), basis="bs2")
    py = py.decode("latin-1").splitlines()
    assert exe[:1] + exe[2:] == py[:1] + py[2:]
