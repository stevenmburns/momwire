"""The NEC-2 portal refuses a wire listed twice, by GW tag (momwire#2115).

#2107 found that the NEC-4.2 slot's mesh cuts a wire into pieces, so the
#1042 merge catches the copy piece by piece and the pieces at its ends, joined
differently from their twins', stay in place: Z is singular and the printout
reads rounding residue. The NEC-2 portal's mesh does the same. Measured
(12-06, the #2107 decks, deck against deck-without-its-copy):

    bs2 portal    parasite listed twice   50.0 + 47.9j   against 43.5 + 65.6j
    sg portal     parasite listed twice   43.6 + 61.5j   against 43.5 + 65.4j
    sinusoidal    a tee arm listed twice  1832 + 788j    against 575 + 784j

bs1, hmatrix and arrayblock print the same kind of residue. The NEC-5 slot
does not cut a card into pieces and answers equal to the deck without the
copy, so it is not touched. `pulse` refuses the copy in its own words.

The refusal names the cards' own tags (here 7, 3 and 12, in that order, so a
tag, a line number and a solver index are three different numbers) and says
which to delete. A `GM` that moves without copying is no duplicate and prints.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_BIN = Path(sys.executable).parent

_FR = "FR 0 1 0 0 299.7925\n"
_DIPOLE = "GW 7 11 0 0 -.25 0 0 .25 .001\n"
_PARASITE = "GW 3 9 .2 0 -.23 .2 0 .23 .001\n"
_SAME = "GW 12 9 .2 0 -.23 .2 0 .23 .001\n"
_REVERSED = "GW 12 9 .2 0 .23 .2 0 -.23 .001\n"
_DRIVE = "EX 0 7 6 0 1\nXQ\nEN\n"


def _deck(*wires: str, extra: str = "") -> str:
    return "CM names\nCE\n" + "".join(wires) + "GE 0\n" + extra + _FR + _DRIVE


DUPLICATES = {
    "same_direction": _deck(_DIPOLE, _PARASITE, _SAME),
    "reversed": _deck(_DIPOLE, _PARASITE, _REVERSED),
}

# every basis the portal serves but pulse
REFUSING = ["bs2", "bs1", "hmatrix", "arrayblock", "sinusoidal", "sg"]

SENTENCE = (
    "the deck lists a wire more than once: the GW wires of tags 3 and 12 "
    "coincide, end for end in either direction, so each set is one conductor "
    "written more than once and the current has no unique split between the "
    "copies. This engine's NEC-2 portal meshes each wire in pieces on this "
    "basis and cannot merge the copies whole, so it would print rounding "
    "residue for the pieces left over: delete the copy (tag 12) and run the "
    "deck again - momwire#2115"
)


def _run(deck: str, basis: str) -> str:
    path = _BIN / f"momwire-nec2c-{basis}"
    if not path.exists():
        pytest.skip(f"{path.name} is not installed beside this interpreter")
    env = {"PATH": str(_BIN), "MOMWIRE_ADVISORIES": "deck"}
    done = subprocess.run(
        [str(path), "-", "-"],
        input=deck,
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=300,
    )
    return done.stdout


@pytest.mark.parametrize("basis", REFUSING)
@pytest.mark.parametrize("name", list(DUPLICATES))
def test_the_portal_refuses_a_wire_listed_twice_in_gw_tags(name, basis):
    out = _run(DUPLICATES[name], basis)
    assert f"ERROR: {SENTENCE}" in out, out[-900:]
    assert "ANTENNA INPUT PARAMETERS" not in out


@pytest.mark.parametrize("basis", REFUSING)
def test_a_gm_that_copies_nothing_still_prints(basis):
    deck = _deck(_DIPOLE, _PARASITE, extra="GM 0 0 0 0 0 0 0 0 3\n")
    out = _run(deck, basis)
    assert "ERROR" not in out, out[-600:]
    assert "ANTENNA INPUT PARAMETERS" in out


@pytest.mark.parametrize("basis", REFUSING)
def test_the_deck_without_its_copy_prints(basis):
    out = _run(_deck(_DIPOLE, _PARASITE), basis)
    assert "ERROR" not in out, out[-600:]
    assert "ANTENNA INPUT PARAMETERS" in out


def test_pulse_keeps_its_own_refusal():
    out = _run(DUPLICATES["same_direction"], "pulse")
    assert "momwire#2115" not in out
    assert "same wire listed twice" in out, out[-600:]


def test_the_nec42_sentence_is_unchanged():
    """The portal's clause is a keyword of the one builder; the NEC-4.2 slot's
    sentence, which its C++ run half repeats word for word, is untouched."""
    from momwire.dropin.nec2c import _portal
    from momwire.dropin.nec5._nec4 import duplicate_wire_refusal

    deck = _portal.parse_deck(DUPLICATES["reversed"], dialect="nec4")
    text = duplicate_wire_refusal(deck.structure)
    assert text is not None
    assert "This engine's NEC-4.2 slot does not merge them" in text
    assert text.endswith("- momwire#2107")
