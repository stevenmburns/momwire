"""The speed of light a ``TL`` card is phased at (momwire#2239).

nec2c, licensed NEC-4.2 and licensed NEC-5 all phase a line at c = 299.8
m·MHz (``tests/fixtures/tl_phase_2239/README.txt``): a 1000.125 m and a
100.125 m line at 299.8 MHz print the same drive row on each, which only a
1 m wavelength does.  The NEC-2 and NEC-4.2 slots solve the antenna at the SI
c and used to phase their lines there too, 25 ppm off; over 1000 wavelengths
that is 0.025 of a wavelength, and the two decks answered differently.  The
NEC-5 drop-in already solved at 299.8/f.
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

from momwire.deck._networks import NEC_C_MHZ_M, nec_line_wavelength
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import render as render5
from momwire.dropin.nec5._nec4 import render as render42

FIX = Path(__file__).resolve().parent / "fixtures" / "tl_phase_2239"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
# The NEC-2 / NEC-4.2 slots' gap on this 11-segment dipole (the bare dipole is
# about 1 % of |Z| from either oracle, tests/test_ld_runs_1812.py).
GAP = 0.012


def _quiet(fn, text: str) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(text).splitlines()


SLOTS = {
    "N2": lambda text: run_deck(text)[0].splitlines(),
    "N42": lambda text: _quiet(lambda t: render42(t, basis="sinusoidal"), text),
    "N42bs2": lambda text: _quiet(lambda t: render42(t, basis="bs2"), text),
    "N5": lambda text: _quiet(render5, text),
}
DECK = {"N2": "N2", "N42": "N42", "N42bs2": "N42", "N5": "N5"}


def deck(name: str) -> str:
    return (FIX / f"{name}.nec").read_text()


def oracle(name: str) -> list[str]:
    return (FIX / f"{name}.out").read_text().splitlines()


def drive_z(lines: list[str]) -> complex:
    at = next(i for i, line in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in line)
    for line in lines[at + 1 :]:
        v = _NUM.findall(line)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


@pytest.mark.parametrize("engine", ["N2", "N42", "N5"])
def test_every_reference_phases_its_lines_at_299_8(engine):
    """The oracles' own evidence: the two lines print one drive impedance
    (nec2c 32.448 + j5.6970, NEC-4.2 32.448 + j5.6969, NEC-5 31.110 +
    j4.0630)."""
    assert drive_z(oracle(f"{engine}_tl_long")) == drive_z(oracle(f"{engine}_tl_mid"))


@pytest.mark.parametrize("slot", list(SLOTS))
def test_ours_phases_them_at_299_8_too(slot):
    """At the SI c the two lines are 0.15 and 0.1275 wavelength past whole
    and the drive impedances differ by about 0.3 %; at 299.8 they agree to
    round-off."""
    long = drive_z(SLOTS[slot](deck(f"{DECK[slot]}_tl_long")))
    mid = drive_z(SLOTS[slot](deck(f"{DECK[slot]}_tl_mid")))
    assert abs(long - mid) <= 1e-6 * abs(mid)


@pytest.mark.parametrize("slot", ["N2", "N42"])
def test_ours_tracks_the_reference(slot):
    theirs = drive_z(oracle(f"{slot}_tl_long"))
    ours = drive_z(SLOTS[slot](deck(f"{slot}_tl_long")))
    assert abs(ours - theirs) <= GAP * abs(theirs)


def test_the_line_wavelength_is_necs():
    """299.8/f, read back from the SI wavelength c/f."""
    f_mhz = 14.175
    si = 299_792_458.0 / (f_mhz * 1e6)
    assert nec_line_wavelength(si) == pytest.approx(NEC_C_MHZ_M / f_mhz, rel=1e-15)


@needs_nec2c
@pytest.mark.parametrize("name", ["tl_long", "tl_mid"])
def test_the_nec2c_executable_answers_as_the_launcher(name, tmp_path):
    assert_nec2c_parity(FIX / f"N2_{name}.nec", tmp_path)


@needs_razor2p
@pytest.mark.parametrize("name", ["tl_long", "tl_mid"])
def test_the_razor2p_executable_answers_as_the_launcher(name, tmp_path):
    assert_razor2p_parity(FIX / f"N5_{name}.nec", tmp_path)
