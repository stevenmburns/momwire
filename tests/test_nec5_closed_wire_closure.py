"""A wire closed on itself, cut at a port, is joined through its closure
(`momwire.dropin.nec5._serve._closure_runs`).

Node 0 of a full-circle GA is where its card starts, not a feature of the
loop. Left as two piece ends it was a junction, and bs2's expansion is C0 at
a junction. One segment from a node gap that C0 split adds gap capacitance
that does not shrink with the mesh: on the loops of
tests/data/bs2_bend_exact_kernel_2497 (R 0.16 m, 300 MHz), fed at node 1,
+0.34 omega eps0 a against the same loop fed at an interior node, at every
mesh h/a 3 to 0.1 with `bend_exact_kernel` on (0.02 to 0.04 off, where the
reduced kernel smooths it away). The licensed NEC-5 (black box) prints the
two feeds alike to every digit.

Held here: the mesh (one piece through the closure, elements in deck order),
the printout (the closure-fed loop prints the interior-fed loop's numbers,
its current table rotated), the closures that stay pieced (a port on the
closure, another wire meeting it, an open arc), and the analogue the seam
keeps on purpose: two collinear cards meeting one segment from the gap.
"""

import math
import re
import warnings

import pytest

from momwire import BSplineSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import close_deck, render

_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
EPS0 = 8.854187817e-12
OMEGA = 2 * math.pi * 300e6


def _loop(n, node, extra=""):
    return (
        "CM invented: circular loop R 0.16\nCE\n"
        f"GA 1 {n} 0.16 0 360 0.01\n{extra}GE 0\n"
        "FR 0 1 0 0 300.0 0\n"
        f"EX 0 1 {node} 0 1.0 0\nXQ\nEN\n"
    )


def _mesh(text):
    deck = parse_nec5(text)
    return _serve.build_mesh(
        deck, _serve.structure_of(deck), solver_class=BSplineSolver
    )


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


def test_the_closed_wire_is_one_piece_through_its_closure():
    """Fed at node 1 of 12: one piece, nodes 1 to 13 (node 13 is node 1), its
    two ends the gap's junction and nothing at node 0; deck element e is the
    piece's element (e - 1) mod 12."""
    mesh = _mesh(_loop(12, 1))
    assert len(mesh.pieces) == 1
    piece = mesh.pieces[0]
    assert (piece.first_node, piece.last_node, piece.n_elements) == (1, 13, 12)
    assert [sorted(j) for j in mesh.junctions] == [[(0, "end"), (0, "start")]]
    assert mesh.element_of == [(0, (e - 1) % 12) for e in range(12)]


@pytest.mark.parametrize("node", [1, 2, 5])
def test_the_closure_fed_loop_prints_the_interior_fed_loop(node):
    """Fed at node `node`, or half a turn on at node `node` + 18 of 36: the
    same Zin to every printed digit, the current table rotated by 18."""
    n, turn = 36, 18
    a = _printout(_loop(n, node))
    b = _printout(_loop(n, node + turn))
    assert _input_z(a) == _input_z(b)
    ia, ib = _currents(a), _currents(b)
    assert len(ia) == len(ib) == n
    assert all(ia[e] == ib[(e + turn) % n] for e in range(n))


def test_a_port_on_the_closure_keeps_it_a_gap():
    """Fed at node 0 (the closure itself, spelled -1): not joined; the
    closure is the gap's two piece ends, as before."""
    mesh = _mesh(_loop(12, -1))
    assert len(mesh.pieces) == 1
    assert (mesh.pieces[0].first_node, mesh.pieces[0].last_node) == (0, 12)


def test_another_wire_at_the_closure_keeps_it_a_junction():
    """A wire whose end lands on the closure makes it a junction of three
    ends; the loop stays two pieces meeting there."""
    stub = "GW 2 3 0.16 0 0 0.26 0 0 0.01\n"
    mesh = _mesh(_loop(12, 1, stub))
    loop = [p for p in mesh.pieces if p.tag == 1]
    assert [(p.first_node, p.last_node) for p in loop] == [(0, 1), (1, 12)]


def test_an_open_arc_is_not_joined():
    text = _loop(12, 1).replace("0 360", "0 180")
    mesh = _mesh(text)
    assert [(p.first_node, p.last_node) for p in mesh.pieces] == [(0, 1), (1, 12)]


def _dipole(two_cards, n, a):
    half = n // 2
    if two_cards:
        wires = f"GW 1 {half} 0 0 -0.25 0 0 0 {a}\nGW 2 {half} 0 0 0 0 0 0.25 {a}\n"
        ex = "EX 0 2 1 0 1.0 0\n"
    else:
        wires = f"GW 1 {n} 0 0 -0.25 0 0 0.25 {a}\n"
        ex = f"EX 0 1 {half + 1} 0 1.0 0\n"
    return (
        "CM invented: 0.5 m dipole fed one segment past its centre\nCE\n"
        f"{wires}GE 0\nFR 0 1 0 0 300.0 0\n{ex}XQ\nEN\n"
    )


def test_two_collinear_cards_beside_the_gap_stay_split():
    """The analogue the seam keeps: a dipole as two cards meeting at its
    centre, fed at node 1 of the second, against one card fed at the same
    point. The junction of two cards is not chained (`build_mesh`), so its
    C0 split sits one segment from the gap and adds +0.34 omega eps0 a at
    every mesh N 36 to 972 and both radii 3 mm and 1 cm (Zin 0.2 % at 3 mm,
    0.7 % at 1 cm); NEC-5 (black box) prints the two spellings alike
    (107.00 + j28.97 at 1 cm, N 36). A tripwire: chaining collinear cards
    is a decision of its own, and this moves when it is made."""
    a = 0.01
    s = OMEGA * EPS0 * a
    y2 = 1 / _input_z(_printout(_dipole(True, 36, a)))
    y1 = 1 / _input_z(_printout(_dipole(False, 36, a)))
    d = (y2 - y1) / s
    assert 0.30 < d.imag < 0.42 and abs(d.real) < 0.05, d
