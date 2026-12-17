"""``GE 0`` (and ``GE -1``) with a wire end standing on a ground
(momwire#1457).

nec2c, licensed NEC-4.2 and licensed NEC-5 all leave a wire end in the plane
UNCONNECTED under GE 0, exactly as under GE -1; only GE 1 connects it
(``tests/fixtures/ge_contact_1457/README.txt``: a 10 m vertical over GN 1
prints 47.902 - j6779.0 on nec2c under GE 0 and GE -1, 32.364 - j32.501 under
GE 1).  This engine connected it whatever the flag, the GE 1 answer, and has
no model of an open end touching its image, so every dialect refuses such a
deck by name: the nec2 and nec4 dialects already refused GE -1 there
(momwire#489) and now refuse GE 0 too; the nec5 dialect refuses both.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import (
    assert_nec2c_parity,
    assert_razor2p_parity,
    needs_nec2c,
    needs_razor2p,
)

from momwire.deck import DeckError, parse
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import render as render5
from momwire.dropin.nec5._nec4 import render as render42

FIX = Path(__file__).resolve().parent / "fixtures" / "ge_contact_1457"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def _quiet(fn, text: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(text)


PRINTOUT = {
    "N2": lambda text: run_deck(text)[0],
    "N42": lambda text: _quiet(lambda t: render42(t, basis="sinusoidal"), text),
    "N5": lambda text: _quiet(render5, text),
}
REFUSAL = {
    "N2": "GE {ge} declares",
    "N42": "GE {ge} declares",
    "N5": "on a deck whose GE card says GE {ge}; NEC-5 leaves that end unconnected",
}
# The nec2/nec4 dialects' GE -1 sentence is momwire#489's.
REFUSAL_GEM1_NEC2 = "GE -1 declares the ground plane without the ground-contact"


def deck(name: str) -> str:
    return (FIX / f"{name}.nec").read_text()


def drive_rows(name: str) -> list[str]:
    lines = (FIX / f"{name}.out").read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in line)
    return [line for line in lines[at + 1 : at + 8] if len(_NUM.findall(line)) >= 6]


@pytest.mark.parametrize("engine", ["N2", "N42", "N5"])
@pytest.mark.parametrize("ground", ["pec", "som", "gn0"])
def test_every_reference_reads_ge_0_as_ge_minus_1(engine, ground):
    """The oracles' own evidence: GE 0 prints GE -1's drive row to every
    digit, and GE 1's is a different antenna."""
    ge0 = drive_rows(f"{engine}_ge0_{ground}")
    assert ge0 and ge0 == drive_rows(f"{engine}_gem1_{ground}")
    assert ge0 != drive_rows(f"{engine}_ge1_{ground}")


@pytest.mark.parametrize("engine", ["N2", "N42", "N5"])
@pytest.mark.parametrize("ground", ["pec", "som", "gn0"])
@pytest.mark.parametrize("ge", ["0", "-1"])
def test_an_unconnected_end_in_the_plane_is_refused_by_name(engine, ground, ge):
    name = f"{engine}_{'ge0' if ge == '0' else 'gem1'}_{ground}"
    why = REFUSAL[engine].format(ge=ge)
    if ge == "-1" and engine != "N5":
        why = REFUSAL_GEM1_NEC2
    printout = PRINTOUT[engine](deck(name))
    assert why in printout and "ERROR" in printout
    assert "ANTENNA INPUT PARAMETERS" not in printout
    if engine != "N5":
        dialect = "nec2" if engine == "N2" else "nec4"
        with pytest.raises(DeckError, match=re.escape(why)):
            parse(deck(name), dialect=dialect)


SERVED = [
    (engine, name)
    for engine in ("N2", "N42", "N5")
    for name in ("ge1_pec", "ge1_som", "ge1_gn0", "ge0_free")
    # the NEC-2 and NEC-4.2 slots refuse a GN 0 ground on its own
    if not (name == "ge1_gn0" and engine != "N5")
]


@pytest.mark.parametrize("engine, name", SERVED)
def test_ge_1_and_free_space_are_still_served(engine, name):
    """GE 1 connects the end, which is what this engine serves; GE 0 with no
    ground has no plane to touch."""
    printout = PRINTOUT[engine](deck(f"{engine}_{name}"))
    assert "ANTENNA INPUT PARAMETERS" in printout
    assert "ERROR" not in printout


@needs_nec2c
@pytest.mark.parametrize("path", sorted(FIX.glob("N2_*.nec")), ids=lambda p: p.stem)
def test_the_nec2c_executable_answers_as_the_launcher(path, tmp_path):
    assert_nec2c_parity(path, tmp_path)


@needs_razor2p
@pytest.mark.parametrize("path", sorted(FIX.glob("N5_*.nec")), ids=lambda p: p.stem)
def test_the_razor2p_executable_answers_as_the_launcher(path, tmp_path):
    assert_razor2p_parity(path, tmp_path)
