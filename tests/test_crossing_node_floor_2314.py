"""The crossing-node floor in wire radii as well as metres — momwire#2314.

`_below_interface.crossing_node_floor(a)` is `max(0.02 m, 6 a)`, `a` the
largest wire radius among both nodes' members. The study
(`scratch/2314-floor/`, PLAN.md and its four amendments) ran #2209's gates
over a = 0.25-20 mm, node-adjacent segments 0.0125-0.1 m and 7 / 21 MHz:

* the metre term does not move with a, with the segment AT the node, or with
  the wavelength (razor2p's rate gate holds at 0.02 m in 23 of 24 cells and
  fails at 1/64 m in all of them); it moves with the mesh along the wires'
  parallel run, which is a follow-up, so it stays 0.02 m here;
* on thick wires the two-node collapse climbed off bs2's class floor below
  8a (a = 4 mm, 0.05 m node segments: 1.11x at 6a, 1.31x at 5a = 0.02 m), a
  deck the metre floor alone served, and ten radii was that 8a rounded up.
  Since bs2's graded close-pair rule (momwire#2296) that collapse holds to
  2.25a there; the envelope left is 5a (PLAN.md, Amendment 5), and six
  radii, that 5a rounded up, replaced ten on 2026-12-19 (its addendum). The
  metre floor alone served 10 mm wires whose surfaces touch; six radii
  refuses them.

The C++ fronts read both constants from `_crossing_node_floor.h`; their
sentences are held equal to Python's by `test_sinusoidal_front_core.py` (sg)
and `test_razor_core_standalone.py` (the bs2 and razor2p executables).
"""

from __future__ import annotations

import pathlib
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from momwire import SinusoidalGalerkinSolver  # noqa: E402
from momwire import _below_interface  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.razor import RazorSolver  # noqa: E402
from test_crossing_serve_524 import _GRADES, two_node_deck  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "momwire"
_CLOSE_NODES = "closer crossing nodes have no measured completion"


def _node_mesh(delta):
    """`_GRADES[1]`'s segment counts with the 0.1 m edge on each side of the
    node split into 0.1 / delta segments (delta, the node-adjacent segment)."""
    n = round(0.1 / delta)
    (_bz, nb), (_az, na) = _GRADES[1]["below"], _GRADES[1]["above"]
    below, above = [nb[0], nb[1], n], [n, na[1], na[2]]
    return [below, above, list(below), list(above)]


def _verdicts(separation, a, delta=0.05):
    """bs2's, sg's and razor2p's scope verdict on `two_node_deck`: None when
    served, else the refusal."""
    deck = two_node_deck(
        separation, wire_radius=a, n_per_edge_per_wire=_node_mesh(delta)
    )
    out = []
    for check in (
        lambda: BSplineSolver(**deck)._crossing_junctions(),
        lambda: SinusoidalGalerkinSolver(**deck)._crossing_junction_indices(),
        lambda: RazorSolver(**deck, n_qp_path=8)._crossing_junctions(),
    ):
        try:
            check()
            out.append(None)
        except NotImplementedError as e:
            out.append(str(e))
    return out


def test_the_constants_and_the_c_header_agree():
    """One source: the header the three C++ fronts include carries Python's
    numbers."""
    assert _below_interface.MIN_CROSSING_NODE_SEPARATION_M == 0.02
    assert _below_interface.MIN_CROSSING_NODE_SEPARATION_RADII == 6.0
    text = (SRC / "_crossing_node_floor.h").read_text()

    def const(name):
        m = re.search(rf"constexpr double {name} = ([0-9.eE+-]+);", text)
        assert m, name
        return float(m.group(1))

    assert const("kMinCrossingNodeSeparationM") == 0.02
    assert const("kMinCrossingNodeSeparationRadii") == 6.0
    for front in (
        "_bspline_front_core.cpp",
        "_sinusoidal_front_core.cpp",
        "_razor_front_core.cpp",
    ):
        cpp = (SRC / front).read_text()
        assert '#include "_crossing_node_floor.h"' in cpp, front
        assert "kMinCrossingNodeSeparationM = " not in cpp, front


@pytest.mark.parametrize(
    "a, expect",
    [(0.00025, 0.02), (0.001, 0.02), (0.003, 0.02), (0.004, 0.024), (0.01, 0.06)],
)
def test_the_floor_is_the_larger_term(a, expect):
    assert _below_interface.crossing_node_floor(a) == pytest.approx(expect, rel=1e-15)


# The double nearest 0.02 / 6: six times it is 0.02 exactly in binary.
TIE_A = 0.0033333333333333335


def test_the_two_terms_tie_at_a_fiftieth_over_six():
    """6 x TIE_A is 0.02 exactly in binary, so a = TIE_A (about 3.33 mm) is a
    true tie: `max` keeps its first argument (the C++ header matches), the
    floor is 0.02 m, and the sentence names the metre term, without the
    thinner-wire remedy. One ulp up, the radius term binds."""
    assert _below_interface.MIN_CROSSING_NODE_SEPARATION_RADII * TIE_A == 0.02
    assert _below_interface.crossing_node_floor(TIE_A) == 0.02
    assert _below_interface.crossing_node_floor(np.nextafter(TIE_A, 1.0)) > 0.02
    msg = _below_interface.crossing_node_floor_refusal(
        0, 1, (0.0, 0.0), (0.0199, 0.0), 0.0199, TIE_A
    )
    assert "Here the 0.02 m term binds (a = 0.00333333 m, separation / a = 5.97)" in msg
    assert "Move the two nodes at least 0.02 m apart, or bring" in msg
    assert "thinner wires" not in msg
    assert _verdicts(0.02, TIE_A) == [None, None, None]
    under = _verdicts(0.0199, TIE_A)
    assert all(v is not None for v in under) and len(set(under)) == 1, under


def test_the_binding_pair_is_the_first_argmin_of_separation_over_floor():
    """With several radii in a deck the pair named is the one closest against
    ITS OWN floor, not the closest: 1 mm nodes 0.015 m apart sit at 0.75 of
    0.02 m, 5 mm nodes 0.02 m apart at 0.667 of 0.03 m. Ties go to the first
    pair in `np.triu_indices` order. The C++ fronts are held to the same pair
    by `test_sinusoidal_front_core.py` and `test_razor_core_standalone.py`."""
    xs = [0.0, 0.015, 1.0, 1.02]
    polylines = [np.array([[x, 0.0, -0.5], [x, 0.0, 0.0]]) for x in xs]
    groups = [[(w, "end")] for w in range(4)]
    radii = [0.001, 0.001, 0.005, 0.005]
    sep, a, floor, i, j, _pts = _below_interface._binding_crossing_nodes(
        [0, 1, 2, 3], groups, polylines, radii
    )
    assert (i, j, a, floor) == (2, 3, 0.005, 0.03)
    assert sep == pytest.approx(0.02, rel=1e-12)
    # two pairs at exactly the same ratio (mirror images): the first in triu
    # order, (0, 2), wins over (1, 3)
    xs = [0.5, -0.5, 0.51, -0.51]
    polylines = [np.array([[x, 0.0, -0.5], [x, 0.0, 0.0]]) for x in xs]
    _s, _a, _f, i, j, _p = _below_interface._binding_crossing_nodes(
        [0, 1, 2, 3], groups, polylines, [0.001] * 4
    )
    assert (i, j) == (0, 2)


@pytest.mark.parametrize(
    "a, delta, floor",
    [
        (0.001, 0.0125, 0.02),  # the metre term binds
        (0.001, 0.1, 0.02),
        (0.004, 0.05, 0.024),  # the radius term binds
        (0.01, 0.0125, 0.06),
        (0.01, 0.1, 0.06),
    ],
)
def test_served_just_over_the_floor_and_refused_just_under_it(a, delta, floor):
    """Both sides of the new boundary for several (a, node segment) pairs,
    through all three trunks that take crossings. The node segment does not
    move it (momwire#2314 measured that it does not move the gates)."""
    assert _verdicts(floor * 1.001, a, delta) == [None, None, None]
    under = _verdicts(floor * 0.999, a, delta)
    assert all(v is not None and _CLOSE_NODES in v for v in under), under
    assert len(set(under)) == 1  # one sentence, whichever trunk
    binds = "wire radius binds" if floor > 0.02 else "0.02 m term binds"
    assert binds in under[0]


def test_ten_millimetre_wires_whose_surfaces_touch_are_refused():
    """The metre floor alone served 10 mm wires 0.02 m apart: their surfaces
    touch. Six radii refuses them and says why."""
    (msg, *_rest) = _verdicts(0.02, 0.01)
    assert msg is not None
    assert (
        "Here the wire radius binds: a = 0.01 m, so the floor is 6a = 0.06 m, "
        "and separation / a = 2 is under 6" in msg
    )
    assert "Move the two nodes at least 0.06 m apart, or use thinner wires" in msg
    assert "ONE crossing node" in msg


def test_a_two_radius_deck_takes_the_larger_radius_at_its_nodes():
    """Above members at 1 mm, buried at 5 mm (served as a two-radius deck):
    the node's radius is its largest member's, 5 mm, so the floor is 0.03 m."""
    radii = [0.005, 0.001, 0.005, 0.001]
    assert _verdicts(0.03, radii) == [None, None, None]
    under = _verdicts(0.025, radii)
    assert all(v is not None for v in under), under
    assert "a = 0.005 m, so the floor is 6a = 0.03 m" in under[0]
