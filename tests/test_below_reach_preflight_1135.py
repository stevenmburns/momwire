"""`below_reach_refusal` answers what the fill would, before the fill.

antennaknobs#1135 wants a knob combination to fail at construction rather than
20 s into a solve. The pre-flight is only worth anything if its verdict is the
FILL's verdict, so that is what these gates measure -- both refuse or both
serve, on decks swept across the bound, with no false refusals.

The bound it reproduces is `_buried_serve_plan`'s own:

  * theta_min >= `_SOMM_BELOW_TH_MIN_DEG` (0.05 deg since momwire#935).

There were two until momwire#1053, which serves the below/below remainder as
zero past `_SOMM_BELOW_R1_CAP_LAMBDA_M` instead of refusing; the pre-flight
follows the fill.

One copy of the constant and the sentence: the helper formats the same
template the fill raises, which is what these gates hold together.
"""

import math
import sys

import numpy as np
import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import momwire  # noqa: E402
from momwire import _below_interface, _sommerfeld_below  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from test_crossing_serve_524 import fan_rise_deck  # noqa: E402

FREQ = 7.1e6
SOILS = {"A": (13.0, 0.005), "B": (20.0, 0.03), "C": (5.0, 0.001)}


def _verdict(pts, soil):
    """The helper takes the SAME `(eps_r, sigma)` a solver takes, plus the
    frequency — not a derived medium, so no caller carries a third copy of
    that conversion."""
    return momwire.below_reach_refusal(np.asarray(pts, float), 0.0, SOILS[soil], FREQ)


def _screen(radial, depth, n_radials=4):
    """The connected screen's VERTICES: N radial tips, the hub, the node."""
    pts = [(0.0, 0.0, -depth), (0.0, 0.0, 0.0)]
    for i in range(n_radials):
        th = 2 * math.pi * i / n_radials
        pts.append((radial * math.cos(th), radial * math.sin(th), -depth))
    return pts


def test_g1135_1_nothing_below_is_not_a_refusal():
    assert _verdict([(0.0, 0.0, 1.0), (5.0, 0.0, 2.0)], "A") is None


def test_g1135_2_the_grazing_bound_fires_by_name_and_range_does_not():
    # momwire#1053: 60 m apart is ~6 lambda_m at soil A, past the R1 cap, and
    # SERVED -- the remainder out there is zero, not a refusal.
    far = _verdict([(30.0, 0.0, -0.15), (-30.0, 0.0, -0.15)], "A")
    assert far is None, far
    graze = _verdict([(5.0, 0.0, -5e-4), (-5.0, 0.0, -5e-4)], "A")
    assert graze is not None and "pair elevation" in graze
    # the sentences are the FILL's, so the floor they quote is the live one
    assert f"{_sommerfeld_below._SOMM_BELOW_TH_MIN_DEG:g} deg grazing floor" in graze


def test_g1135_3_the_floor_it_quotes_follows_the_constant(monkeypatch):
    """A second copy of the floor would not move with momwire#935's; this
    one must, so the pre-flight can never advertise a stale domain."""
    monkeypatch.setattr(_sommerfeld_below, "_SOMM_BELOW_TH_MIN_DEG", 0.5)
    msg = _verdict([(5.0, 0.0, -0.02), (-5.0, 0.0, -0.02)], "A")
    assert msg is not None and "0.5 deg grazing floor" in msg


def _swept_rows():
    """The swept decks: `fan_rise_deck`'s four radials re-laid at each
    length and depth, with the screen's vertices the pre-flight is given."""
    for radial in (3.0, 6.0):
        for depth in (0.001, 0.01):
            build = fan_rise_deck(depth=depth)
            build["wires"] = [
                np.array(
                    [
                        (radial * dx, radial * dy, -depth),
                        (0.0, 0.0, -depth),
                        (0.0, 0.0, 0.0),
                    ]
                )
                for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1))
            ] + [build["wires"][-1]]
            build["ground_eps"] = SOILS["A"]
            yield f"A/r={radial}/d={depth}", build, _screen(radial, depth)


def _fill_verdict(build):
    try:
        BSplineSolver(**build).compute_impedance()
    except ValueError as e:
        return str(e)
    return None


@pytest.mark.slow
def test_g1135_4_the_preflight_agrees_with_the_fill(monkeypatch):
    """The gate that matters: sweep the bound and compare verdicts.

    Each deck is built for real and SOLVED far enough to reach
    `_buried_serve_plan`, which is where the fill raises. One test rather
    than a parametrisation because the sweep has to be scored as a WHOLE: a
    pre-flight that refused everything, or served everything, would pass
    every individual row of a one-sided sweep. The mix assertion at the end
    is what makes this a comparison.

    The swept bound is the grazing floor, by DEPTH, since momwire#1053: past
    the R1 cap the fill now serves, so the R1 sweep this gate used to run
    came out served on both sides -- exactly the one-sided sweep the mix
    assertion exists to catch. Soil cannot move an angle, so one soil
    carries it; the depths sit at least 1.9x either side of the floor at
    both lengths, clear of the vertex-versus-node margin the pre-flight is
    allowed.

    `slow` because it solves: five rows of the parametrised version breached
    the 20 s ceiling, and solving is the point.
    """
    # The swept deck is fan_rise_deck: its radials RISE to a node in the
    # plane and the monopole stands on it, so it crosses the interface, and
    # a crossing deck serves its sub-floor pairs AT the floor since
    # momwire#2209 G1. A pre-flight over vertices cannot see a crossing, so
    # the floor it reproduces is the one the fill applies with that clamp
    # off -- the way #2209 asked the floor's other pins. What the clamp does
    # to this sweep is held by the second gate below.
    monkeypatch.setattr(_below_interface, "GRAZING_CLAMP", False)
    served = refused = 0
    for row, build, screen in _swept_rows():
        pre = _verdict(screen, "A")
        fill = _fill_verdict(build)
        if fill is not None and "below/below pair" not in fill:
            continue  # refused for an unrelated reason; not this gate
        assert (pre is None) == (fill is None), (
            f"{row}: pre-flight "
            f"{'REFUSED' if pre else 'served'} but the fill "
            f"{'REFUSED' if fill else 'served'}\n  pre : "
            f"{str(pre)[:160]}\n  fill: {str(fill)[:160]}"
        )
        if pre is None:
            served += 1
        else:
            refused += 1
            # and for the SAME reason, not merely at the same time
            assert pre.split(",")[0][:40] == fill.split(",")[0][:40]
    assert served and refused, (
        f"the sweep is one-sided: {served} served, {refused} refused. "
        "A pre-flight that always says the same thing agrees with the fill "
        "on whichever half it happens to cover, which is not a comparison."
    )


@pytest.mark.slow
def test_g1135_4b_on_a_crossing_deck_the_vertex_preflight_errs_safe():
    """With momwire#2209 G1's clamp on (the shipped rule), the same sweep's
    sub-floor rows are SERVED by the fill. The vertex pre-flight cannot tell
    a crossing deck from a wholly buried one, so there it refuses what the
    fill serves -- the over-refusal its docstring allows, never the reverse.
    The solver's own pre-flight, `buried_serve_refusal`, runs the fill's
    plan and must agree with the fill exactly; that is the one callers with
    a solver use (antennaknobs#1464)."""
    assert _below_interface.GRAZING_CLAMP
    over = 0
    for row, build, screen in _swept_rows():
        pre = _verdict(screen, "A")
        exact = BSplineSolver(**build).buried_serve_refusal()
        fill = _fill_verdict(build)
        assert exact == fill, f"{row}: plan {exact!r} but the fill {fill!r}"
        assert fill is None or pre is not None, f"{row}: pre-flight under-refused"
        over += pre is not None and fill is None
    # the clamp reached this sweep, or the gate measures nothing
    assert over, "no row was clamped: the sweep no longer reaches the floor"


def test_g1135_5_the_shipped_screen_is_not_falsely_refused():
    """Vertices reach further and lie shallower than quadrature nodes, so the
    pre-flight is conservative -- the risk is over-refusal, and the deck the
    catalog actually ships is the one that must not trip it."""
    assert _verdict(_screen(5.0, 0.15), "A") is None


def test_g1135_6_a_deck_the_935_floor_just_made_servable_passes():
    """momwire#935 moved the grazing floor 0.1 deg -> 0.05. A 3 mm-class
    depth on a short radial sits between the two: theta = atan(d/L) with
    d = 3 mm and L = 3.17 m is 0.054 deg -- refused at the old floor, served
    at the new one. The pre-flight must agree with the floor as it IS.
    """
    depth, radial = 0.003, 3.17
    th = math.degrees(math.atan2(depth, radial))
    assert 0.05 < th < 0.1, f"the deck no longer straddles the two floors: {th}"
    assert _verdict(_screen(radial, depth), "A") is None
