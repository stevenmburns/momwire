"""The bs2 stand-off-floor refusal names the bases that serve the deck (momwire#1687).

A wording change only: the floor stays where momwire#1687 tracks it.
"""

from __future__ import annotations

from momwire.dropin.nec5 import _shell


def _lines(printout: str) -> list[str]:
    return [ln for ln in printout.splitlines() if "NEC ERROR" in ln]


_LOW = """CM invented: a vertical over a bare radial 1.5 mm up (h/a = 1.5)
CE
GW 1,20,0,0,0.0015,0,0,10,0.001
GW 2,10,0,0,0.0015,10,0,0.0015,0.001
GE -1
FR 0,1,0,0,7.1
GN 2,0,0,0,13.,.005
EX 0,1,1,0,1.,0.
XQ 0
EN
"""


def test_the_bs2_stand_off_floor_names_the_bases_that_serve_the_deck():
    (line,) = _lines(_shell.render(_LOW, basis="bs2"))
    assert "below the h/a = 2 validity floor for a BARE conductor" in line
    assert "the razor2p and sg bases serve a wire this low" in line
    assert line.endswith("See stevenmburns/momwire#865"), line
    for basis in ("razor2p", "sg"):
        assert not _lines(_shell.render(_LOW, basis=basis)), basis
