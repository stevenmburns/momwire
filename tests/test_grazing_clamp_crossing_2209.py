"""momwire#2209 G1: a crossing deck serves its sub-floor below/below pairs at
the grazing floor (owner decision, option B).

An elevated radial field whose legs cross the interface at a shallow slope
puts quadrature nodes a fraction of a millimetre below the plane beside every
crossing node, so pairs between legs of two DIFFERENT nodes sit under the
0.0167 deg floor of the below/below tables. The raised #1672 orders halve
first, as before; only then does a crossing deck take the floor clamp
(`_below_interface.grazing_clamp_rule`). Measured in
`scratch/2209-many-radials/` (PLAN.md G1 and Amendment 5): the sub-floor
pairs carry ~1e-3 ohm of Z.

The decks are invented: a 10 m vertical on a hub, four 1 mm radials reaching
the soil at 3 m and running on to 0.1 m deep.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _below_interface
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve


def _gw(tag, n, p, q, a=0.001):
    return "GW {},{},{}".format(tag, n, ",".join(f"{v:.9g}" for v in (*p, *q, a)))


def radial_field(n_rad=4, buried_slope=2.0, hub_h=0.2, seg_above=12, seg_below=8):
    """Hub `hub_h` up, `n_rad` radials crossing at 3 m, buried straight on to
    0.1 m deep at `buried_slope` degrees."""
    r_tip = 3.0 + 0.1 / math.tan(math.radians(buried_slope))
    lines = ["CM momwire#2209 G1 invented radial field", "CE"]
    lines.append(_gw(1, 40, (0, 0, hub_h), (0, 0, hub_h + 10.0)))
    tag = 2
    for i in range(n_rad):
        c = round(math.cos(2 * math.pi * i / n_rad), 12)
        s = round(math.sin(2 * math.pi * i / n_rad), 12)
        node, tip = (3.0 * c, 3.0 * s, 0.0), (r_tip * c, r_tip * s, -0.1)
        lines.append(_gw(tag, seg_above, (0, 0, hub_h), node))
        lines.append(_gw(tag + 1, seg_below, node, tip))
        tag += 2
    lines += ["GE -1", "FR 0,1,0,0,7.1", "GN 2,0,0,0,13,0.005", "EX 0,1,1,2,1.,0."]
    return "\n".join(lines + ["XQ", "EN"]) + "\n"


def buried_field():
    """No crossing node: two 1 m buried wires 1 mm deep, 20 m apart (inside
    the below/below cap at this soil), fed in the middle of one. Their pairs
    sit at atan(2 mm / 20 m) = 0.0057 deg, under the floor, with nothing to
    clamp them."""
    lines = ["CM momwire#2209 G1 invented: two shallow buried wires", "CE"]
    lines.append(_gw(1, 5, (-0.5, 0, -0.001), (0.5, 0, -0.001)))
    lines.append(_gw(2, 5, (-0.5, 20, -0.001), (0.5, 20, -0.001)))
    lines += ["GE -1", "FR 0,1,0,0,7.1", "GN 2,0,0,0,13,0.005", "EX 0,1,3,0,1.,0."]
    return "\n".join(lines + ["XQ", "EN"]) + "\n"


def serve(text, basis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return complex(_serve.serve(parse_nec5(text), basis=basis).sources[0].impedance)


@pytest.mark.parametrize("basis", ["bs2", "sg"])
def test_g2209_a_shallow_crossing_field_is_served_at_the_floor(basis):
    """Refused by name on the grazing floor before the rule (θ = 0.016° on
    bs2 at this mesh); served after, near razor2p's answer (which reads its
    own deeper remainder pairs and never needed the clamp here)."""
    text = radial_field()
    z = serve(text, basis)
    z_razor = serve(text, "razor2p")
    assert abs(z - z_razor) / abs(z_razor) < 0.03, (z, z_razor)


def test_g2209_the_plan_says_it_clamped():
    """The projection clamps only for a plan that took the clamp, so a deck
    served before keeps its bytes: the plan records it."""
    plan = _below_interface.serve_plan(
        0.0,
        None,
        None,
        np.empty(0, dtype=int),
        None,
        np.array([[0.0, 0.0, -1e-4], [5.0, 0.0, -1e-4]]),
        1.0,
        1.0,
        crossing=True,
        pair_extents=lambda x, y, d, **k: (5.0, math.atan2(2e-4, 5.0)),
        clamp_grazing=True,
    )
    assert plan["grazing_clamped"] is True
    with pytest.raises(ValueError, match="grazing floor"):
        _below_interface.serve_plan(
            0.0,
            None,
            None,
            np.empty(0, dtype=int),
            None,
            np.array([[0.0, 0.0, -1e-4], [5.0, 0.0, -1e-4]]),
            1.0,
            1.0,
            crossing=True,
            pair_extents=lambda x, y, d, **k: (5.0, math.atan2(2e-4, 5.0)),
        )


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_g2209_a_deck_with_no_crossing_node_still_refuses(basis):
    """The half not lifted: the clamp is a crossing deck's only."""
    with pytest.raises(_serve.ServeRefusal, match="grazing floor"):
        serve(buried_field(), basis)


def test_g2209_the_rule_is_crossing_only():
    exc = ValueError(
        _below_interface.BURIED_GRAZING_REFUSAL.format(
            th=0.01, floor=0.0167, depth=1e-4
        )
    )
    assert _below_interface.grazing_clamp_rule(True, exc)
    assert not _below_interface.grazing_clamp_rule(False, exc)
    cross = ValueError(
        _below_interface.BURIED_CROSS_GRAZING_REFUSAL.format(
            th=0.01, floor=0.05, r=1.0, depth=1e-3
        )
    )
    assert not _below_interface.grazing_clamp_rule(True, cross)


def test_g2209_razor_takes_the_clamp_on_a_crossing_deck_only(monkeypatch):
    """razor2p's plan (`_below_plane_grazing_refusal`) reads its remainder
    pairs deeper than bs2's nodes, so no invented radial field here reaches
    its floor. The floor is raised for the plan instead (read at call time;
    only the pre-flight runs, no grid is built), which puts `two_node_deck`'s
    pairs under it: served at the floor, and refused with the clamp off."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_crossing_serve_524 import two_node_deck
    from test_razor_multi_node_1149 import razor

    from momwire import _sommerfeld_below

    monkeypatch.setattr(_sommerfeld_below, "_SOMM_BELOW_TH_MIN_DEG", 3.0)
    s = razor(two_node_deck(2.0))
    assert s.buried_serve_refusal() is None
    assert s._grazing_clamped is True
    monkeypatch.setattr(_below_interface, "GRAZING_CLAMP", False)
    why = razor(two_node_deck(2.0)).buried_serve_refusal()
    assert why is not None and "grazing floor" in why, why


@pytest.mark.parametrize("basis", ["bs2", "sg"])
def test_g2209_with_the_clamp_off_the_shallow_field_refuses(monkeypatch, basis):
    """The switch is the rule: off, the field `test_g2209_a_shallow_crossing_
    field_is_served_at_the_floor` serves is refused by name again."""
    monkeypatch.setattr(_below_interface, "GRAZING_CLAMP", False)
    with pytest.raises(_serve.ServeRefusal, match="grazing floor"):
        serve(radial_field(), basis)
