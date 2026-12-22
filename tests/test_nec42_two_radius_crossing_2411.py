"""The NEC-4.2 slot on a two-radius crossing node: a documented gap (momwire#2411).

A buried rod of one radius joined at the interface to an above-ground wire of
another is a crossing node with two radii. There licensed NEC-4.2's answer
does not settle with the rod's mesh: on the invented 6 mm rod below a 1 mm
vertical it moves 34 % between 6 and 24 rod segments, and its input
resistance goes negative. Licensed NEC-5 and nec42-bs2 each move by under one
ohm between the two meshes, and sit 1.3 % apart (7.5 ohm, nearly all in X).
Most of that is where the two dialects put the feed: the NEC-5 dialect drives
a knot, the NEC-4.2 dialect a segment centre, and the NEC-5 slot (nec5-bs2)
reads the same deck text 0.4 % from licensed NEC-5. Steve chose (2026-12-17) to keep
nec42-bs2's converged answer there rather than chase NEC-4.2's, so this file
pins the gap: a change that moves nec42-bs2 toward NEC-4.2 on this node fails
here and has to be made on purpose.

The uniform-radius control (a 1 mm rod) holds the other side: with one radius
on both sides of the node, the slot agrees with licensed NEC-4.2.

Fixtures and provenance: ``tests/fixtures/nec42_two_radius_crossing_2411/``.
The bisection: ``docs/2026-12-17-nec42-two-radius-crossing-2411.md``.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

from momwire.dropin.nec5._nec4 import render as render42

FIX = Path(__file__).resolve().parent / "fixtures" / "nec42_two_radius_crossing_2411"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def _input_z(printout: str) -> complex:
    """The first ANTENNA INPUT PARAMETERS row's impedance (columns 5 and 6)."""
    lines = printout.splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 6:
                    return complex(float(nums[4]), float(nums[5]))
    raise AssertionError("no ANTENNA INPUT PARAMETERS row in the printout")


def oracle(engine: str, stem: str) -> complex:
    return _input_z((FIX / f"{engine}_{stem}.out").read_text(encoding="latin-1"))


def nec42_bs2(stem: str) -> complex:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _input_z(render42((FIX / f"{stem}.nec").read_text(), basis="bs2"))


def rel(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b)


@pytest.fixture(scope="module")
def bs2() -> dict[str, complex]:
    return {s: nec42_bs2(s) for s in ("v5_r6p0_m6", "v5_r6p0_m24", "v4_uni_m6")}


@pytest.fixture(scope="module")
def bs2_off() -> dict[str, complex]:
    """The slot on the flag-off basis.

    momwire#2407: feed_break is opt-in (Steve, 12-22); this pins
    the two agreement gates, calibrated there, on that basis. Break on:
    m24 sits 1.66 % from licensed NEC-5 (1.27 % off) and the uniform control
    0.59 % from licensed NEC-4.2 (0.18 % off); the gap and the mesh
    settling are the same on both."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_FEED_BREAK", "0")
        return {s: nec42_bs2(s) for s in ("v5_r6p0_m6", "v5_r6p0_m24", "v4_uni_m6")}


def test_nec42_oracle_does_not_settle_on_the_two_radius_node():
    """The divergence the docs cite, read off licensed NEC-4.2's printouts."""
    coarse = oracle("N42", "v5_r6p0_m6")
    fine = oracle("N42", "v5_r6p0_m24")
    assert rel(fine, coarse) > 0.30
    assert fine.real < 0.0  # a negative input resistance at the fine mesh


def test_nec42_bs2_tracks_nec5_on_the_two_radius_node(bs2_off):
    bs2 = bs2_off
    fine = bs2["v5_r6p0_m24"]
    # 1.27 % measured; the feed-placement term between the dialects is most of it
    assert rel(fine, oracle("N5", "v5_r6p0_m24")) < 0.015
    # and it settles with the mesh where licensed NEC-4.2 does not
    assert rel(fine, bs2["v5_r6p0_m6"]) < 0.01


def test_nec42_bs2_keeps_away_from_nec42_on_the_two_radius_node(bs2):
    """The gap itself: moving toward NEC-4.2 here is a deliberate change."""
    assert rel(bs2["v5_r6p0_m6"], oracle("N42", "v5_r6p0_m6")) > 0.03
    assert rel(bs2["v5_r6p0_m24"], oracle("N42", "v5_r6p0_m24")) > 0.30


def test_nec42_bs2_agrees_with_nec42_on_the_uniform_control(bs2_off):
    assert rel(bs2_off["v4_uni_m6"], oracle("N42", "v4_uni_m6")) < 0.005
