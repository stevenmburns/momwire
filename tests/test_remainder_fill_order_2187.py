"""momwire#2187 lever 3: bs2's Sommerfeld remainder fill drops from Gauss
order 3 to 2 on a deck whose segments are short against both the wavelength
and twice its lowest height (`_quadrature.remainder_fill_order`).

The bar is Steve's (2026-11-29): |dZ_in| / |Z_in| <= 1e-10 against the q = 3
fill of the same build. These gates read the mechanism (which order the fill
ran, from `_last_remainder_orders`) as well as the answer, and the probe at
the end shows the drift gate can fail: lower everything, as a blanket q = 2
would, and the low deck it holds moves by 4.6e-7.
"""

import warnings

import numpy as np

from momwire import _quadrature
from momwire import bspline as _bs
from momwire.bspline import BSplineSolver

C0 = 299792458.0
F = 14.0e6
WL = C0 / F

DRIFT_BOUND = 1e-10


def _dipole(length, h, n_seg, soil=(13.0, 0.005)):
    """A centre-fed horizontal wire at height `h` over Sommerfeld ground."""
    return dict(
        wires=[[[-length / 2, 0.0, h], [length / 2, 0.0, h]]],
        n_per_edge_per_wire=[[n_seg]],
        feeds=[(0, length / 2, 1.0 + 0j)],
        junctions=None,
        wire_radius=1e-3,
        wavelength=WL,
        ground_z=0.0,
        ground_eps=soil,
        ground_model="sommerfeld",
        # momwire#2407: feed_break is opt-in (Steve, 12-22) and halves
        # the fed centre segment. Every gate here is about the remainder's
        # fill order and its census of segment pairs: this pins them on the
        # flag-off basis (measured with the break on: the same orders, the
        # census one segment larger, drift 3.9e-13 high and 0.0 low).
        feed_break=False,
    )


# Lowered: L = lambda/1601 and 2h = lambda, both past 800 L.
HIGH = _dipole(WL / 2, WL / 2, 801)
# Not lowered: L = lambda/42 and 2h = 4 L. Blanket q = 2 moves it 5e-7.
LOW = _dipole(WL / 2, 0.05 * WL, 21)


def _solve(kw, ratio=None):
    saved = _bs._REMAINDER_LOWER_RATIO
    try:
        if ratio is not None:
            _bs._REMAINDER_LOWER_RATIO = ratio
        s = BSplineSolver(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the near-ground advisory
            z, _ = s.compute_impedance()
        return complex(np.ravel(z)[0]), s
    finally:
        _bs._REMAINDER_LOWER_RATIO = saved


def _drift(kw, ratio=None):
    """`(|dZ_in| / |Z_in|, census)`: the shipped rule (or `ratio`) against
    the rule off (ratio 0, the q = 3 fill), same build."""
    z_ref, s_ref = _solve(kw, ratio=0.0)
    assert set(s_ref._last_remainder_orders) == {3}
    z, s = _solve(kw, ratio=ratio)
    return abs(z - z_ref) / abs(z_ref), s._last_remainder_orders


def test_rule_reads_both_lengths():
    """Lowered only when `ratio * L <= min(lambda, 2 h_min)`, only from the
    measured base, and never for a wire touching the plane."""
    k = 2 * np.pi / WL
    L = WL / 1000

    def order(h, length=L, base=3, kk=k):
        sl = np.array([[0.0, 0.0, h]])
        sr = np.array([[length, 0.0, h]])
        return _quadrature.remainder_fill_order(
            0.5 * (sl + sr), sl, sr, 0.0, kk, base, lower=2, ratio=800.0
        )

    assert order(h=WL) == 2
    assert order(h=400 * L * 0.99) == 3  # 2h just under 800 L
    assert order(h=WL, length=WL / 700) == 3  # L past lambda / 800
    assert order(h=WL, kk=2 * k) == 3  # the same L at twice the frequency
    assert order(h=WL, base=4) == 4  # an explicit order is served as asked
    assert order(h=0.0) == 3  # contact: h_min = 0


def test_a_fine_high_deck_is_lowered_within_the_bound():
    drift, census = _drift(HIGH)
    assert census == {2: 801 * 801}
    assert drift <= DRIFT_BOUND, drift


def test_a_low_deck_is_untouched():
    drift, census = _drift(LOW)
    assert census == {3: 21 * 21}
    assert drift == 0.0


def test_the_drift_gate_fails_on_a_blanket_lowering():
    """The adversarial probe: a ratio small enough to lower every deck above
    the plane is the blanket q = 2, and the gate above must catch it on the
    low deck rather than pass it."""
    drift, census = _drift(LOW, ratio=1e-9)
    assert census == {2: 21 * 21}  # the blanket really ran
    assert drift > DRIFT_BOUND, drift
