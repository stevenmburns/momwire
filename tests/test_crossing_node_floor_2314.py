"""The crossing-node floor in wire radii as well as metres — momwire#2314.

`_below_interface.crossing_node_floor(a)` is `max(0.02 m, 10 a)`, `a` the
largest wire radius among both nodes' members. The study
(`scratch/2314-floor/`, PLAN.md and its four amendments) ran #2209's gates
over a = 0.25-20 mm, node-adjacent segments 0.0125-0.1 m and 7 / 21 MHz:

* the metre term does not move with a, with the segment AT the node, or with
  the wavelength (razor2p's rate gate holds at 0.02 m in 23 of 24 cells and
  fails at 1/64 m in all of them); it moves with the mesh along the wires'
  parallel run, which is a follow-up, so it stays 0.02 m here;
* on thick wires the two-node collapse climbs off bs2's class floor below
  8a (a = 4 mm, 0.05 m node segments: 1.11x at 6a, 1.31x at 5a = 0.02 m), a
  deck the metre floor alone served. Ten radii is that 8a rounded up.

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
from test_crossing_serve_524 import (  # noqa: E402
    _COLLAPSE_N_QP,
    _GRADES,
    WL7,
    two_node_deck,
)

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
    assert _below_interface.MIN_CROSSING_NODE_SEPARATION_RADII == 10.0
    text = (SRC / "_crossing_node_floor.h").read_text()

    def const(name):
        m = re.search(rf"constexpr double {name} = ([0-9.eE+-]+);", text)
        assert m, name
        return float(m.group(1))

    assert const("kMinCrossingNodeSeparationM") == 0.02
    assert const("kMinCrossingNodeSeparationRadii") == 10.0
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
    [(0.00025, 0.02), (0.001, 0.02), (0.002, 0.02), (0.004, 0.04), (0.01, 0.1)],
)
def test_the_floor_is_the_larger_term(a, expect):
    assert _below_interface.crossing_node_floor(a) == pytest.approx(expect, rel=1e-15)


@pytest.mark.parametrize(
    "a, delta, floor",
    [
        (0.001, 0.0125, 0.02),  # the metre term binds
        (0.001, 0.1, 0.02),
        (0.004, 0.05, 0.04),  # the radius term binds
        (0.01, 0.0125, 0.1),
        (0.01, 0.1, 0.1),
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
    touch. Ten radii refuses them and says why."""
    (msg, *_rest) = _verdicts(0.02, 0.01)
    assert msg is not None
    assert (
        "Here the wire radius binds: a = 0.01 m, so the floor is 10a = 0.1 m, "
        "and separation / a = 2 is under 10" in msg
    )
    assert "Move the two nodes at least 0.1 m apart, or use thinner wires" in msg
    assert "ONE crossing node" in msg


def test_a_two_radius_deck_takes_the_larger_radius_at_its_nodes():
    """Above members at 1 mm, buried at 5 mm (served as a two-radius deck):
    the node's radius is its largest member's, 5 mm, so the floor is 0.05 m."""
    radii = [0.005, 0.001, 0.005, 0.001]
    assert _verdicts(0.05, radii) == [None, None, None]
    under = _verdicts(0.04, radii)
    assert all(v is not None for v in under), under
    assert "a = 0.005 m, so the floor is 10a = 0.05 m" in under[0]


def _eps1_collapse(separation, a, delta):
    """`_two_node_eps1`'s construction (spelling A) at radius `a` and node
    segment `delta`: the 2x2 port Z at eps~ = 1 and the free-space truth."""
    below = np.array([(0.0, 0.0, z) for z in _GRADES[1]["below"][0] + [0.0]])
    above = np.array([(0.0, 0.0, z) for z in [0.0] + _GRADES[1]["above"][0]])
    nb, na, _nb2, _na2 = _node_mesh(delta)
    shift = np.array([separation, 0.0, 0.0])
    line = np.vstack([below, above[1:]])
    common = dict(wavelength=WL7, wire_radius=a, n_qp_pair=_COLLAPSE_N_QP)
    feed = 4.3333333333

    def zport(s):
        return np.linalg.inv(np.asarray(s.compute_port_solution().y, dtype=complex))

    z = zport(
        BSplineSolver(
            wires=[below, above, below + shift, above + shift],
            n_per_edge_per_wire=[nb, na, nb, na],
            junctions=[[(0, "end"), (1, "start")], [(2, "end"), (3, "start")]],
            feeds=[(1, feed, 1 + 0j), (3, feed, 1 + 0j)],
            ground_z=0.0,
            ground_eps=(1.0, 0.0),
            ground_model="sommerfeld",
            **common,
        )
    )
    zt = zport(
        BSplineSolver(
            wires=[line, line + shift],
            n_per_edge_per_wire=[nb + na, nb + na],
            feeds=[(0, 2.0 + feed, 1 + 0j), (1, 2.0 + feed, 1 + 0j)],
            **common,
        )
    )
    return float(np.abs(z - zt).max())


def test_the_thick_wire_deck_the_metre_floor_served_misses_the_collapse_gate(
    monkeypatch,
):
    """The deck that made the radius term: a = 4 mm, 0.05 m node segments,
    nodes 0.02 m (5a) apart. The metre floor served it; the two-node collapse
    residual there is 1.31x bs2's class floor at 8 m (#2209's bar is 1.1x),
    and at 16a it is back at the floor (`scratch/2314-floor/out/t_*`). Banked
    with the radius term switched off, to reach the fill."""
    assert _verdicts(0.02, 0.004)[0] is not None
    monkeypatch.setattr(_below_interface, "MIN_CROSSING_NODE_SEPARATION_RADII", 0.0)
    floor_8m = _eps1_collapse(8.0, 0.004, 0.05)
    assert _eps1_collapse(0.064, 0.004, 0.05) <= 1.1 * floor_8m
    worst = _eps1_collapse(0.02, 0.004, 0.05)
    assert worst > 1.2 * floor_8m, (worst, floor_8m)
