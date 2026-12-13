"""Refusals by name, not INTERNAL ERROR (momwire#2057's second half, #2099's
RD_gw_zero_length and RD_gw_zero_radius).

Three invented decks that printed ``INTERNAL ERROR IN MOMWIRE ENGINE -
ValueError: ...`` (or a RuntimeError, from bs2's C++ front) before: two buried
wires whose ends meet at z = 0 with nothing above them to cross to, a wire
whose two ends are one point, and a wire with a radius of zero. Each is now a
refusal in one sentence, from Python and from the C++ seams, and the two say
the same words. The decks live with the refusal-coverage set
(`tests/fixtures/refusal_coverage_0800`), which is what holds the C++ seams
equal to Python's sentences on every PR.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from momwire.dropin.nec5._shell import render

OWN = Path(__file__).resolve().parent / "fixtures" / "refusal_coverage_0800"
SEAMS = {"razor2p": "nec5_razor_seam", "bs2": "nec5_bspline_seam"}

DECKS = {
    "ends_in_plane_no_junction.nec": (
        "wire 1 ends in the ground plane with no crossing junction there "
        "(polyline z runs -0.3 to 0 to ground_z = 0): momwire serves wires "
        "wholly at or above the interface"
    ),
    "zero_length_wire.nec": (
        "wire 1 has zero length: its two ends are the same point, so there "
        "is no conductor to mesh"
    ),
    "zero_radius_wire.nec": (
        "wire 1 has no radius to speak of: a wire's radius (GW field 8) must "
        "be greater than zero, and this deck writes 0"
    ),
}


def _python_line(deck: str, basis: str) -> str:
    out = render((OWN / deck).read_text(), basis=basis)
    assert "INTERNAL ERROR" not in out
    (line,) = [ln.strip() for ln in out.splitlines() if "NEC ERROR" in ln]
    return line.split("NEC ERROR - ", 1)[1]


@pytest.mark.parametrize("basis", sorted(SEAMS))
@pytest.mark.parametrize("deck", sorted(DECKS))
def test_python_refuses_by_name(deck, basis):
    expected = DECKS[deck]
    if deck == "ends_in_plane_no_junction.nec" and basis == "bs2":
        # the sentence names the solver polyline, and bs2 cuts the fed GW 1
        # at its addressed node (momwire#2225), so GW 2 is polyline 2 there
        expected = expected.replace("wire 1 ", "wire 2 ", 1)
    assert _python_line(deck, basis).startswith(expected)


@pytest.mark.parametrize("basis", sorted(SEAMS))
@pytest.mark.parametrize("deck", sorted(DECKS))
def test_the_cxx_seam_says_the_same_words(deck, basis):
    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, SEAMS[basis]):
        pytest.skip("no accelerator with the C++ seams loaded")
    answer = getattr(acc, SEAMS[basis])((OWN / deck).read_bytes())
    runs = [
        run
        for structure in answer.get("structures", [])
        for run in (
            structure.get("runs", []) if isinstance(structure, dict) else structure
        )
    ]
    messages = [answer["message"]] if answer["route"] == "refused" else []
    messages += [r["message"] for r in runs if r.get("kind") == "refused"]
    assert answer["route"] != "declined", (deck, basis, answer["message"])
    # the answer's message and the run's carry the one refusal
    assert set(messages) == {_python_line(deck, basis)}, (deck, basis)
