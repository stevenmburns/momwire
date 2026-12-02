"""GE 1 / GE 0 with a buried wire is refused by name (momwire#2210).

Invented decks only.  Every seam that reads GE answers the same bytes: the
NEC-5 slot, the NEC-4.2 slot and the nec2c front end, each through its C++
reader when the accelerators are loaded and through Python otherwise.
"""

from __future__ import annotations

import pytest

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import _nec4, _serve, _shell

_ROD = """CM invented: a vertical on a 1.5 m ground rod
CE
GW 1,20,0,0,0,0,0,10,0.001
GW 2,4,0,0,0,0,0,-1.5,0.001
GE {ge}
FR 0,1,0,0,7.1
GN {gn},0,0,0,13.,.005
EX 0,1,1,0,1.,0.
XQ 0
EN
"""
_ABOVE = _ROD.replace("GW 2,4,0,0,0,0,0,-1.5,0.001\n", "")

_SENTENCE = (
    "wire 2 runs below the ground plane (min z = -1.5 m) on a deck whose GE "
    "card says GE {ge}; GE {ge} declares a structure on or above the ground, "
    "and a structure with buried wires is written with GE -1 - write GE -1, "
    "or raise the wire to the surface"
)


def _lines(printout: str) -> list[str]:
    return [ln for ln in printout.splitlines() if "NEC ERROR" in ln]


@pytest.mark.parametrize("ge", ["1", "0"])
def test_nec5_refuses_ge_without_minus_one_on_a_buried_wire(ge):
    text = _ROD.format(ge=ge, gn=2)
    want = _SENTENCE.format(ge=ge)
    assert _serve.refusal(parse_nec5(text)) == want
    # the C++ reader prints the same bytes
    (line,) = _lines(_shell.render(text, basis="bs2"))
    assert line.endswith(want), line


@pytest.mark.parametrize("ge", ["1", "0"])
def test_nec42_and_nec2c_refuse_it_in_the_same_words(ge):
    text = _ROD.format(ge=ge, gn=2)
    want = _SENTENCE.format(ge=ge)
    (line,) = _lines(_nec4.render(text, basis="bs2"))
    assert line.endswith(want), line
    out, _err = run_deck(text)
    assert f"ERROR-NEC2C: {want}" in out.splitlines()


def test_ge_minus_one_buried_and_ge_one_above_ground_are_not_refused():
    buried = parse_nec5(_ROD.format(ge="-1", gn=2))
    assert _serve.refusal(buried) is None
    above = parse_nec5(_ABOVE.format(ge="1", gn=2))
    assert _serve.refusal(above) is None
    assert "NEC ERROR" not in _nec4.render(_ABOVE.format(ge="1", gn=2), basis="bs2")
    assert "NEC ERROR" not in run_deck(_ABOVE.format(ge="0", gn=2))[0]


def test_a_perfect_ground_keeps_its_own_sentence():
    refused = _serve.refusal(parse_nec5(_ROD.format(ge="1", gn=1)))
    assert refused is not None and "no lower medium" in refused
    assert "GE card says" not in refused
