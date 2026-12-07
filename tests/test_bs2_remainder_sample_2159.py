"""bs2's Sommerfeld remainder plan: the cap is its cost rule, and a sample
declines a deck the cap would decline before its census (momwire#2159, B20).

The remainder's classes are priced as #2249 prices the direct plan, in the
walk's unordered segment pairs; inside the 4/3 cap every plan repays its
fill (`remainder_plan_for`'s block comment has the fit), so the cap is the
rule. What a capped deck still paid was the whole census, once per geometry,
to learn that it declines. `pair_reuse::sample`'s draw bounds the classes
from below first; past the cap the plan declines in the cap's own sentence
with no census (`census_peak_bytes` 0). Every deck is invented.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _accel
from momwire.bspline import BSplineSolver

acc = _accel.acc
pytestmark = pytest.mark.skipif(
    acc is None or not hasattr(acc, "bspline_reuse_remainder_plan"),
    reason="needs the C++ accelerator",
)

SOMM = {"ground_z": 0.0, "ground_eps": (13.0, 0.005), "ground_model": "sommerfeld"}
CAP = "unordered pairs (the cap is 1.333x compression)"


def sloped(n_wires=12, segs=61, seed=1):
    """One short level wire and sloped wires at varied tilts: the remainder's
    height sum moves along every sloped wire, so little but reciprocity
    repeats. 753 segments at the defaults (567,009 pairs)."""
    rng = np.random.default_rng(seed)
    wires = [np.array([[0.0, -5.0, 4.0], [0.0, 5.0, 4.0]])]
    for i in range(n_wires):
        x0 = 3.0 + 2.5 * i
        z0, z1 = rng.uniform(1.0, 3.0), rng.uniform(4.0, 8.0)
        wires.append(np.array([[x0, -4.0, z0], [x0 + rng.uniform(-1, 1), 4.0, z1]]))
    return {
        "wires": wires,
        "n_per_edge_per_wire": [[21]] + [[segs]] * n_wires,
        "feed_wire_index": 0,
    }


def dipole(segs=701, height=3.0, length=10.0):
    """A low horizontal dipole: its remainder repeats along the wire."""
    return {
        "wires": [np.array([[0.0, -length / 2, height], [0.0, length / 2, height]])],
        "n_per_edge_per_wire": [[segs]],
        "feed_wire_index": 0,
    }


def radial(n_rad=16, nv=41, nrad=31, base=0.5, top=5.5, length=5.0, drop=0.3):
    """A vertical over elevated radials sloping down toward the ground."""
    wires = [np.array([[0.0, 0.0, base], [0.0, 0.0, top]])]
    for i in range(n_rad):
        a = 2 * math.pi * i / n_rad
        end = [length * math.cos(a), length * math.sin(a), base - drop]
        wires.append(np.array([[0.0, 0.0, base], end]))
    return {
        "wires": wires,
        "n_per_edge_per_wire": [[nv]] + [[nrad]] * n_rad,
        "feed_wire_index": 0,
    }


def solver(deck, **kw):
    return BSplineSolver(
        **deck, wavelength=20.0, wire_radius=0.002, **SOMM, pair_reuse=True, **kw
    )


def plan_of(deck, cost_rule=True, clear=True):
    geom = solver(deck)._build_geometry()
    if clear:
        acc.bspline_reuse_cache_clear()
    acc.bspline_reuse_set_cost_rule(cost_rule)
    return acc.bspline_reuse_remainder_plan(
        np.ascontiguousarray(geom["seg_l"], dtype=np.float64),
        np.ascontiguousarray(geom["seg_r"], dtype=np.float64),
        np.ascontiguousarray(geom["h_per_seg"], dtype=np.float64),
        0.0,
        np.zeros(0, dtype=np.int64),
        2,
    )


@pytest.fixture(autouse=True)
def _clean():
    acc.bspline_reuse_set_small_deck_segs(0)
    acc.bspline_reuse_cache_clear()
    yield
    acc.bspline_reuse_set_cost_rule(True)
    acc.bspline_reuse_set_small_deck_segs(-1)
    acc.bspline_reuse_cache_clear()


def test_the_sample_declines_a_capped_deck_before_its_census():
    sampled = plan_of(sloped())
    assert sampled.declined is not None and sampled.declined.endswith(CAP)
    assert sampled.census_peak_bytes == 0
    # The census, with the rule off, declines it in the same words.
    census = plan_of(sloped(), cost_rule=False)
    assert census.declined == sampled.declined
    assert census.census_peak_bytes > 0


@pytest.mark.parametrize("deck", [dipole, radial], ids=["dipole", "radial"])
def test_a_deck_that_repeats_is_served_as_the_census_serves_it(deck):
    on = plan_of(deck())
    assert on.declined is None and on.census_peak_bytes > 0
    cls_on = [np.array(a) for a in on.remainder_arrays()]
    off = plan_of(deck(), cost_rule=False)
    cls_off = [np.array(a) for a in off.remainder_arrays()]
    assert all(a.tobytes() == b.tobytes() for a, b in zip(cls_on, cls_off, strict=True))


def test_below_the_draw_the_census_decides():
    """279 segments (77,841 pairs): too few pairs for the draw to pay, so a
    capped deck still learns it from the census."""
    p = plan_of(sloped(n_wires=8, segs=31))
    assert p.declined is not None and p.declined.endswith(CAP)
    assert p.census_peak_bytes > 0


def test_the_plan_is_keyed_on_the_rule():
    """No cache clear between: the rule's state is part of the plan's key."""
    assert plan_of(sloped()).census_peak_bytes == 0
    assert plan_of(sloped(), cost_rule=False, clear=False).census_peak_bytes > 0
    assert plan_of(sloped(), clear=False).census_peak_bytes == 0


def test_a_sampled_decline_fills_as_the_census_decline_and_names_the_term():
    """The solve: Zin is the census decline's to the byte, and the fill report
    names the remainder term with the cap's sentence."""

    def fill(cost_rule):
        acc.bspline_reuse_cache_clear()
        acc.bspline_reuse_set_cost_rule(cost_rule)
        s = solver(sloped())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = np.asarray(s.compute_impedance()[0]).copy()
        return z, s.fill_report()["reuse"]

    z_sampled, rep = fill(True)
    z_census, rep_census = fill(False)
    assert z_sampled.tobytes() == z_census.tobytes()
    assert "the remainder term copied no block between edges" in rep["declined"]
    assert CAP in rep["declined"]
    assert rep["declined"] == rep_census["declined"]
