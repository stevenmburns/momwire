"""The extended kernel at a bend under delta/a = 2 warns (momwire#1636).

`SinusoidalSolver`'s extended kernel at a free-space bend is NEC-2's, and
NEC-2's leaves the converged answer (sg's, bspline's) as the mesh is refined
below delta/a of about 2 at the bend. Measured on #1636's L-wire, this lane
tracks PyNEC's extended kernel to 0.04-0.09 ohm and sits 1.5 ohm from
bspline's at x12, so it stays NEC-2-faithful by decision, as at a radius step
(#1632), and says so once per solver with `ExtendedKernelBend`, beside
`RadiusStepJunction`. Every check is construction-only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire.bspline import BSplineSolver
from momwire.deck import build_solver, parse
from momwire.sinusoidal import (
    ExtendedKernelBend,
    SinusoidalSolver,
    extended_kernel_bends,
    extended_kernel_bend_message,
)
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

WL = 299792458.0 / 14e6
A = 0.019
# #1636's L: a 5 m vertical and a 5.2 m leg from the same point
VERTICAL = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)])
LEG = np.array([(0.0, 0.0, 0.0), (5.2, 0.0, 0.0)])


def _advisories(cls, wires, npe, *, extended_kernel=True, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cls(
            wavelength=WL,
            wire_radius=A,
            wires=list(wires),
            n_per_edge_per_wire=npe,
            feeds=[(0, 0.01, 1 + 0j)],
            extended_kernel=extended_kernel,
            **kw,
        )
    return [
        str(w.message) for w in caught if issubclass(w.category, ExtendedKernelBend)
    ]


def test_a_fine_bend_under_ek_warns_once_naming_the_wires_and_delta_over_a():
    (msg,) = _advisories(SinusoidalSolver, [VERTICAL, LEG], [[200], [200]])
    assert msg.startswith("SinusoidalSolver: the extended kernel meets a bend")
    assert "wire indices 0 and 1 (delta/a 1.3)" in msg
    assert "follows NEC-2's own extended kernel" in msg
    assert "sg or bspline" in msg and "momwire#1636" in msg


def test_without_the_extended_kernel_it_is_silent():
    assert (
        _advisories(
            SinusoidalSolver, [VERTICAL, LEG], [[200], [200]], extended_kernel=False
        )
        == []
    )


def test_a_coarse_bend_is_silent():
    """30 segments each: delta/a is 8.8, the mesh the table starts from."""
    assert _advisories(SinusoidalSolver, [VERTICAL, LEG], [[30], [30]]) == []


def test_the_segments_beside_the_bend_decide_not_the_wire_average():
    """A fine mesh at the bend and a coarse one away from it still warns; the
    reverse (coarse at the bend, fine elsewhere) does not."""
    graded = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, 5.0)])
    wires = [graded, LEG]
    assert len(_advisories(SinusoidalSolver, wires, [[4, 30], [200]])) == 1
    flipped = np.array([(0.0, 0.0, 5.0), (0.0, 0.0, 4.9), (0.0, 0.0, 0.0)])
    assert _advisories(SinusoidalSolver, [flipped, LEG], [[400, 2], [30]]) == []


def test_a_straight_junction_is_not_a_bend():
    straight = np.array([(0.0, 0.0, -5.0), (0.0, 0.0, 0.0)])
    assert _advisories(SinusoidalSolver, [straight, VERTICAL], [[200], [200]]) == []


def test_a_gentle_turn_is_a_curve_not_a_bend():
    # the leg runs away from the vertical's foot, 2 degrees off straight on, under the
    # 5 degree cutoff (unmeasured below it)
    t = np.radians(2.0)
    gentle = np.array([(0.0, 0.0, 0.0), (5.2 * np.sin(t), 0.0, -5.2 * np.cos(t))])
    assert _advisories(SinusoidalSolver, [VERTICAL, gentle], [[200], [200]]) == []
    # the cutoff is the smallest turn measured (5 degrees), and counts
    t = np.radians(5.0)
    turn = np.array([(0.0, 0.0, 0.0), (5.2 * np.sin(t), 0.0, -5.2 * np.cos(t))])
    assert len(_advisories(SinusoidalSolver, [VERTICAL, turn], [[200], [200]])) == 1


def test_a_polyline_vertex_is_a_bend_too():
    corner = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 5.0), (5.2, 0.0, 5.0)])
    (msg,) = _advisories(SinusoidalSolver, [corner], [[200, 200]])
    assert "wire index 0 (delta/a 1.3)" in msg


def test_a_three_way_junction_is_a_node_not_a_bend():
    third = np.array([(0.0, 0.0, 0.0), (-5.0, 0.0, 0.0)])
    assert (
        _advisories(
            SinusoidalSolver,
            [VERTICAL, LEG, third],
            [[200], [200], [200]],
        )
        == []
    )


@pytest.mark.parametrize(
    "cls", [SinusoidalGalerkinSolver, BSplineSolver], ids=["sin-galerkin", "bs2"]
)
def test_the_converged_bases_are_silent(cls):
    assert _advisories(cls, [VERTICAL, LEG], [[200], [200]]) == []


def test_the_scan_and_the_message_read_the_same_bend():
    found = extended_kernel_bends(
        [VERTICAL, LEG], [[200], [200]], [A, A], [[(0, "start"), (1, "start")]]
    )
    assert [wires for wires, _ratio in found] == [[0, 1]]
    assert found[0][1] == pytest.approx(5.0 / 200 / A)
    msg = extended_kernel_bend_message("SinusoidalSolver", found, [(7,), (3,)])
    assert "wires 7 and 3 (delta/a 1.3)" in msg


# A deck whose tags (7, 3, 12) differ from its line order: the bend is cards
# GW 7 and GW 3, solver wires 0 and 1.
_DECK = """CM momwire#1636 L-wire
CE
GW 7 {n} 0 0 0 0 0 5 {a}
GW 3 {n} 0 0 0 5.2 0 0 {a}
GW 12 20 3 3 0 3 3 5 {a}
GE 0
FR 0 1 0 0 14.
EX 0 7 1 0 1.0 0
XQ
EN
"""


@pytest.mark.parametrize(
    "basis, fires",
    [("sinusoidal", True), ("sg", False), ("bs2", False)],
)
def test_the_deck_front_door_names_the_gw_tags(basis, fires):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_solver(
            parse(_DECK.format(n=200, a=A)),
            basis=basis,
            extended_kernel=True,
            wire_names=[7, 3, 12],
        )
    hits = [str(w.message) for w in caught if w.category is ExtendedKernelBend]
    assert len(hits) == (1 if fires else 0)
    if fires:
        assert "wires 3 and 7 (delta/a 1.3)" in hits[0], hits[0]
        assert "wire indices" not in hits[0]


def test_the_deck_without_ek_is_silent():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_solver(parse(_DECK.format(n=200, a=A)), basis="sinusoidal")
    assert [w for w in caught if w.category is ExtendedKernelBend] == []
