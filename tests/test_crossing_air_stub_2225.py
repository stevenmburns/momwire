"""A buried riser whose top rises a hair through the plane is continuous on bs2
(momwire#2225).

Under GE -1, a riser ending 0.1 mm BELOW z = 0 is a buried wire; ending
0.1 mm ABOVE it, the NEC-5 seam splits the card at the plane and the deck
becomes the crossing spelling with a 0.1 mm stub in air. The licensed NEC-5
and razor2p barely move across that step (221.69 + j52.20 ohm on deck A
either side). bs2 jumped 16 % on deck A (218.20 + j43.62 -> 227.10 + j79.19)
and 10-23 % on the issue's other decks.

The crossing physics was not the cause. The seam switched bs2's FEED
spelling with the deck: a deck with a crossing node used to take the
uncut knot delta gap (momwire#667, written when the crossing serve refused
any other junction on the above side) where every other deck cuts the card
at the addressed node and drives a node gap. On a buried wire the knot gap
is far from converged under bs2 (deck A, x1/x3/x9: 227.10/223.06/220.17 + j
79.19/56.91/48.30 uncut against 218.20/218.07/217.56 + j43.62/42.39/41.53
cut). Since the fix a crossing deck cuts like any other, in the Python seam
and in its C++ twin (`_nec5_seam_core.cpp`) alike. Invented decks only.
"""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import pytest

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve

ROOT = Path(__file__).resolve().parents[1]

# The issue's deck A: a buried radial fed at its middle node, its riser's top
# at {z}.
_DECK = """CE momwire#2225 air stub
GW 1 21 -5. 0. -0.3 5. 0. -0.3 0.001
GW 2 3 5. 0. -0.3 5. 0. {z} 0.001
GE -1
GN 2 0 0 0 13.0 0.005
FR 0 1 0 0 7.1 0.
EX 0 1 11 0 1. 0.
XQ 0
EN
"""


def _solver_kwargs(text):
    """The keyword arguments the seam hands BSplineSolver, and its impedance."""
    from momwire import BSplineSolver

    seen = {}
    orig = BSplineSolver.__init__

    def init(self, **kw):
        seen.update(kw)
        return orig(self, **kw)

    BSplineSolver.__init__ = init
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = _serve.serve(parse_nec5(text), basis="bs2").sources[0].impedance
    finally:
        BSplineSolver.__init__ = orig
    return seen, z


def test_bs2_is_continuous_through_the_plane():
    below_kw, below = _solver_kwargs(_DECK.format(z="-0.0001"))
    above_kw, above = _solver_kwargs(_DECK.format(z="0.0001"))
    # the step is the stub's own physics now: 9.5e-7 measured, 0.165 before
    assert abs(above - below) / abs(below) < 1e-5, (below, above)
    # both drive the addressed node as a node gap on the cut card
    assert below_kw["feeds"] == [] and above_kw["feeds"] == []
    assert len(below_kw["node_gaps"]) == len(above_kw["node_gaps"]) == 1
    # and the deck above really is the crossing spelling: the riser is split
    # at the plane, leaving one 0.1 mm stub in air
    air = [pl for pl in above_kw["wires"] if float(pl[:, 2].min()) >= 0.0]
    assert len(air) == 1 and abs(float(air[0][-1, 2]) - 1e-4) < 1e-12
    assert all(float(pl[:, 2].max()) < 0.0 for pl in below_kw["wires"])


def _compare_module():
    path = ROOT / "scripts" / "core_split" / "bspline_seam_compare.py"
    spec = importlib.util.spec_from_file_location("core_split_bspline_seam", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cxx_seam_cuts_the_crossing_deck_as_python_does():
    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec5_bspline_seam"):
        pytest.skip("no accelerator with the bspline seam hook loaded")
    row, bad = _compare_module().compare(_DECK.format(z="0.0001"), acc)
    assert row.get("compared"), row
    assert bad == []
