"""A loop's solved structure does not depend on which segments carry cards
(momwire#2444).

A pure cycle (a loop with no node of degree other than two) has to be opened
before a solver takes it as polylines. Until #2444 `deck._polylines` opened
it at its first PORT edge, which made that one element a polyline of its own
between two junctions. Under bs2 a gap with a junction at either end of its
element answers about 1 % off the same gap in a run of the loop, 3 % with one
at both ends; a junction away from the gap moves nothing. So the cut walked
with the port set: an extra `EX` card earlier in the wire order took the cut
from the first port and moved that port's admittance, at 0 V or any other
drive. antennaknobs' NEC-2 / NEC-4.2 engines read Y one card per run, and
missed a station deck carding every port at once by that much.

The loop is now opened at one node chosen from the geometry alone (the
start of its lowest model edge), so every port set builds the same mesh.

Held here on an invented rectangular loop with two corner ports, wire 1
segment 1 (where two wires start) and wire 2's last segment (where two
wires end):
- the mesh, and the solver's Y at the port both decks share, are the same
  with and without the extra card, for every extra card;
- on the NEC-2 and NEC-4.2 launchers (bs2), Y read with one card per run
  equals Y read with every port carded at nonzero off-port volts, to the
  printout's rounding (the issue's gate).
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from momwire import deck
from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import deck_frame
from momwire.dropin.nec5._shell import render

# An invented 4 m x 3 m loop at 30 MHz. Corners: A (0,0,0), B (4,0,0),
# C (4,0,3), D (0,0,3). Wires 1 and 3 START at A, wires 2 and 4 END at C.
GEOMETRY = """CM invented two-port loop, corner ports (momwire#2444)
CE
GW 1 7 0 0 0 4 0 0 0.001
GW 2 5 4 0 0 4 0 3 0.001
GW 3 5 0 0 0 0 0 3 0.001
GW 4 7 0 0 3 4 0 3 0.001
GE 0
FR 0 1 0 0 30
"""
# The port every deck carries: wire 2's last segment, ending at C.
PORT = (2, 5)
# Each extra card, on a segment at a corner or mid-wire. (1, 1) is the
# issue's case: before #2444 it took the cut from PORT.
EXTRAS = [(1, 1), (2, 1), (3, 1), (4, 7), (1, 4)]
# The printout's ANTENNA INPUT PARAMETERS carry five significant figures, so
# a Y solved from two printed rows is good to a few parts in 1e5. The bug
# moved Y at PORT by 3.5e-2 on this loop.
PRINTED = 2e-4


@pytest.fixture(autouse=True)
def _one_engine_per_test():
    with nec_portal.engine_scope():
        yield


def _deck(cards: list[tuple[int, int, complex]]) -> str:
    ex = "".join(f"EX 0 {t} {s} 0 {v.real} {v.imag}\n" for t, s, v in cards)
    return GEOMETRY + ex + "XQ\nEN\n"


def _solver_y(ports: list[tuple[int, int]]) -> tuple[np.ndarray, list]:
    """The bs2 solver's Y for a deck carding ``ports``, and the (tag, seg)
    each row of it belongs to (Y is in structure order)."""
    model = deck.parse(_deck([(t, s, 1 + 0j) for t, s in ports]))
    built = deck.build_solver(model, basis="bs2")
    return built.solver.compute_port_solution().y, sorted(ports)


def _mesh(ports: list[tuple[int, int]]):
    model = deck.parse(_deck([(t, s, 1 + 0j) for t, s in ports]))
    return deck.prepare_mesh(model).mesh


@pytest.mark.parametrize("extra", EXTRAS)
def test_an_extra_card_leaves_the_mesh_alone(extra):
    alone, carded = _mesh([PORT]), _mesh([PORT, extra])
    # A port only splits an edge at element boundaries, which are knots
    # already: the polylines and junctions are the same.
    assert len(alone.polylines) == len(carded.polylines) == 1
    assert alone.junctions == carded.junctions == (((0, "start"), (0, "end")),)
    assert np.array_equal(alone.polylines[0][0], carded.polylines[0][0])
    assert sum(alone.edge_elements[0]) == sum(carded.edge_elements[0]) == 24


@pytest.mark.parametrize("extra", EXTRAS)
def test_an_extra_card_leaves_the_ports_admittance_alone(extra):
    y_alone, _ = _solver_y([PORT])
    y_carded, order = _solver_y([PORT, extra])
    k = order.index(PORT)
    rel = abs(y_carded[k, k] - y_alone[0, 0]) / abs(y_alone[0, 0])
    # The fill is the same structure either way; what is left is the last
    # digits of an element split's arithmetic (measured 2e-7).
    assert rel < 1e-6, (extra, y_alone[0, 0], y_carded[k, k])


NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d\d")


def _aip(text: str) -> dict[tuple[int, int], tuple[complex, complex]]:
    """(tag, global seg) -> (V, I) from the ANTENNA INPUT PARAMETERS block of
    a nec2c- or NEC-4.2-layout printout. The NEC-4.2 layout runs a negative
    number into the one before it, so the numbers are read by pattern."""
    lines = text.replace("\r\n", "\n").splitlines()
    rows: dict[tuple[int, int], tuple[complex, complex]] = {}
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" not in line:
            continue
        for row in lines[i + 1 :]:
            head = row.split()
            nums = [float(x) for x in NUM.findall(row)]
            if len(head) >= 3 and head[0].isdigit() and head[1].isdigit():
                rows[(int(head[0]), int(head[1]))] = (
                    complex(nums[0], nums[1]),
                    complex(nums[2], nums[3]),
                )
            elif rows:
                break
        break
    assert rows, text
    return rows


def _nec2c(body: str) -> str:
    out, _err = deck_frame(body, terminator="EN")
    text = "\n".join(out)
    assert "ERROR" not in text, text
    return text


def _nec42(body: str) -> str:
    return render(body, basis="bs2", dialect="nec4")


LAUNCHERS = {"nec2c": _nec2c, "nec42": _nec42}


def _tag_of_segment(seg: int) -> tuple[int, int]:
    """NEC's global segment number -> (tag, segment in tag)."""
    counts = [(1, 7), (2, 5), (3, 5), (4, 7)]
    for tag, n in counts:
        if seg <= n:
            return tag, seg
        seg -= n
    raise AssertionError(seg)


def _rows(text: str) -> dict[tuple[int, int], tuple[complex, complex]]:
    # Both layouts print the TAG and the GLOBAL segment number.
    return {_tag_of_segment(seg): vi for (_tag, seg), vi in _aip(text).items()}


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_y_one_card_per_run_equals_y_with_every_port_carded(launcher):
    """The issue's gate: corner ports A (wire 1 segment 1) and C (wire 2's
    last segment). Y22 read from a one-card run equals Y22 solved from two
    runs that card both ports at nonzero off-port volts."""
    run = LAUNCHERS[launcher]
    a, c = (1, 1), PORT
    one = _rows(run(_deck([(*c, 1 + 0j)])))
    v_one, i_one = one[c]
    y_cc_alone = i_one / v_one

    drives = [(0.5 + 0j, 1 + 0j), (1 + 0j, 0.25 + 0.5j)]
    v = np.zeros((2, 2), complex)
    i = np.zeros((2, 2), complex)
    for col, (va, vc) in enumerate(drives):
        rows = _rows(run(_deck([(*c, vc), (*a, va)])))
        v[:, col] = [rows[a][0], rows[c][0]]
        i[:, col] = [rows[a][1], rows[c][1]]
    y = i @ np.linalg.inv(v)  # rows / columns: (A, C)
    y_cc_carded = y[1, 1]
    rel = abs(y_cc_carded - y_cc_alone) / abs(y_cc_alone)
    assert rel < PRINTED, (launcher, y_cc_alone, y_cc_carded)
