"""The nec5 dialect's per-length ``LD 3`` / ``LD 2`` resistance against
licensed NEC-5 (momwire#2416).

Measured 2026-12-17, black box, numbers only, on invented decks
(``tests/fixtures/ld_dialect_2416/README.txt``).

The issue saw 2171 - j2245 ohm on bs2 in the nec5 dialect against 4466 - j2192
in the nec2 dialect on one heavy ``LD 3`` and asked whether the nec5 reader
misreads the card.  It does not.  Licensed NEC-5 reads the card as a per-length
resistance on the named wire, exactly as the series ``LD 2`` does, and answers
3375 - j2187 ohm at 11 segments, 2637 - j2440 at 21 and 2272 - j2492 at 41 (the
real part of nec2c's NEC-2 answer on the same load is 5241 at 11 segments).  The
nec5 dialect on razor2p, NEC-5's twin, answers 3744, 2743 and 2301: the gap to
the licensed real part falls from 11 % to 4 % to 1.3 % as segments are added,
and the copper ``LD 5`` control agrees to five figures.  bs2 is another basis
again (2171, 1950, 1814) and is further from NEC-5 than its twin at every
count.  So the two dialects' numbers differ because NEC-2 and NEC-5 answer a
load of 1e5 ohm/m differently at a coarse mesh, not because a reader misread a
field.  These tests pin that reading.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

from momwire.dropin.nec5._shell import main

FIX = Path(__file__).resolve().parent / "fixtures" / "ld_dialect_2416"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")

# (segments per wire, razor2p's allowed relative gap to licensed NEC-5)
COUNTS = [(11, 0.14), (21, 0.06), (41, 0.03)]


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = _NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def oracle(name: str) -> complex:
    return drive_z((FIX / f"N5_{name}.out").read_text())


def ours(name: str, basis: str) -> str:
    with tempfile.TemporaryDirectory() as t:
        deck, out = Path(t, "m.nec"), Path(t, "m.out")
        deck.write_text((FIX / f"N5_{name}.nec").read_text())
        main([str(deck), str(out)], basis=basis)
        return out.read_text()


@pytest.mark.parametrize(("n", "tol"), COUNTS)
def test_razor2p_tracks_licensed_nec5_on_a_heavy_ld3(n, tol):
    """The nec5 dialect's LD 3 on razor2p, NEC-5's twin, is within the
    stated gap of licensed NEC-5's, and the gap shrinks with segments."""
    z, ref = drive_z(ours(f"ld3_r_{n}", "razor2p")), oracle(f"ld3_r_{n}")
    assert abs(z.real - ref.real) / ref.real < tol, (z, ref)
    assert abs(z.imag - ref.imag) / abs(ref.imag) < 0.10, (z, ref)


@pytest.mark.parametrize("n", [11, 21, 41])
@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_an_r_only_ld3_is_the_r_only_ld2(n, basis):
    """An R-only parallel card is the R-only series card, on the licensed
    engine (the same printed drive row) and on ours."""
    assert oracle(f"ld3_r_{n}") == oracle(f"ld2_r_{n}")
    assert drive_z(ours(f"ld3_r_{n}", basis)) == drive_z(ours(f"ld2_r_{n}", basis))


@pytest.mark.parametrize("n", [11, 21, 41])
def test_bs2_is_not_nec5s_basis_on_a_heavy_load(n):
    """The issue's halved real part is bs2's: it is further from licensed
    NEC-5 than razor2p at every segment count, at about a third off at 11."""
    ref = oracle(f"ld3_r_{n}").real
    bs2 = drive_z(ours(f"ld3_r_{n}", "bs2")).real
    twin = drive_z(ours(f"ld3_r_{n}", "razor2p")).real
    assert abs(bs2 - ref) > abs(twin - ref)
    assert bs2 < 0.9 * ref


@pytest.mark.parametrize("n", [11, 21, 41])
def test_the_copper_control_agrees_with_nec5_to_five_figures(n):
    """LD 5 on the same deck: razor2p reads licensed NEC-5's to 1e-4."""
    z, ref = drive_z(ours(f"ld5_cu_{n}", "razor2p")), oracle(f"ld5_cu_{n}")
    assert abs(z - ref) / abs(ref) < 1e-4, (z, ref)


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
def test_a_nonzero_ld3_capacitance_is_refused_by_name(basis):
    """Licensed NEC-5 serves the RLC card (498.42 + j256.45); this dialect
    refuses a nonzero per-length capacitance, and the refusal reaches the
    printout as a NEC ERROR line naming the card and the value, not as a
    missing drive row without a reason."""
    text = ours("ld3_rlc_11", basis)
    assert "ANTENNA INPUT PARAMETERS" not in text
    err = [ln for ln in text.splitlines() if "NEC ERROR" in ln]
    assert err, "refused silently"
    assert "LD 3" in err[0]
    assert "capacitance of 1e-11" in err[0]
