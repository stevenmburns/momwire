"""`momwire-nec42-sinusoidal` against licensed NEC-4.2 across NEC-4.2's first
fine-mesh step (momwire#2135). A pin on a measured departure, not a fix.

Measured black box, decks in and printouts out (2026-12-17). On every deck
tried, licensed NEC-4.2's input reactance jumps when the mesh is refined
past the point where five segment lengths fall under 0.01 wavelength, and
again at six, seven, and so on. On a 5 m dipole of 0.5 mm wire at
28.47 MHz the jumps are +0.19, +0.11 and +0.07 ohm of X, at 235 -> 239,
283 -> 287 and 331 -> 335 segments. They are the same size at 0.25 and 1 mm
wire, and at 14 MHz they fall where 0.01 wavelength again holds five, six,
seven and eight segment lengths. At coarser meshes (one to four segment
lengths per 0.01 wavelength) no jump appears.
`momwire-nec42-sinusoidal` moves under 0.003 ohm across each of them.

So the slot follows NEC-4.2 to about 0.1 ohm while segments are longer
than about lambda/500, and below that the gap grows by NEC-4.2's steps and
levels off at 0.4 to 1.5 ohm of X on the decks measured (the catalog
hentenna: -1.27 ohm at x15, -1.46 at x41, where NEC-4.2's own ladder is
still falling, j36.47 at x11 to j34.47 at x41). Decision on #2135: the
slot does not emulate the steps.

This module holds the two sides of the first step: the slot within 0.1 ohm
of NEC-4.2 below it, NEC-4.2's own +0.19 ohm step read off its printouts,
and the slot's smoothness across it. A change that makes the slot chase the
step fails the last test; that is meant to be a deliberate decision.
"""

from __future__ import annotations

import gzip
import pathlib
import re
import warnings

import pytest

from momwire.dropin.nec5._nec4 import solve as nec4_solve

FIX = pathlib.Path(__file__).resolve().parent / "fixtures" / "nec42_fine_mesh_2135"
_NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d\d")


@pytest.fixture(autouse=True)
def _no_rule_override(monkeypatch):
    monkeypatch.delenv("MOMWIRE_JUNCTION_RULE", raising=False)


def _nec42(n):
    path = FIX / "nec42" / f"dipole_n{n}.out.gz"
    with gzip.open(path, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            v = _NUM.findall(lines[i + 4])
            return complex(float(v[4]), float(v[5]))
    raise AssertionError(f"dipole_n{n}: no ANTENNA INPUT PARAMETERS")


def _momwire(n):
    text = (FIX / "decks" / f"dipole_n{n}.nec").read_text()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nec4_solve(text, basis="sinusoidal").runs[0].sources[0].impedance


def test_the_slot_tracks_nec42_below_the_first_step():
    d = _momwire(235) - _nec42(235)
    # Measured: -0.012 - j0.079.
    assert abs(d.imag) <= 0.1 and abs(d.real) <= 0.02, d


def test_nec42_steps_across_the_first_step():
    step = _nec42(239) - _nec42(235)
    # Measured: +0.011 + j0.194.
    assert 0.17 <= step.imag <= 0.22, step


def test_the_slot_does_not_follow_the_step():
    step = _momwire(239) - _momwire(235)
    # Measured: +0.0000 + j0.0027, the slot's own smooth convergence.
    assert abs(step) <= 0.01, step
