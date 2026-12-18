"""The geometry-section ``TL`` card on the NEC-5 dialect (momwire#2426).

Before ``GE``, NEC-5's ``TL 0 0 TNODE`` is not a transmission line: TNODE is
the relative tolerance (a fraction of the segment length at a node) within
which two wire ends are one node, default ``1e-4``.  The dialect used to read
it as a network card and stop.  Measured on licensed NEC-5 (nec5-ripplefix),
black box, on invented decks: ``tests/fixtures/geometry_tl_2426/README.txt``
says how they were run.  Licensed NEC-4.2 has no such card and stops on it.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_razor2p_parity, needs_razor2p

from momwire.deck import DeckError
from momwire.deck._nec4 import parse_nec4
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._shell import render

FIX = Path(__file__).resolve().parent / "fixtures" / "geometry_tl_2426"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")

# The twin's tolerance: razor2p is NEC-5's formulation twin, measured
# 0.002-0.008 ohm off on single-object decks (test_junction_multi_gap_1300).
RAZOR_OHM = 0.05

# (deck, licensed NEC-5's drive impedance, connected?)
ROWS = {
    "gap": (12.615 - 951.94j, False),
    "tl001": (12.615 - 951.94j, False),
    "tl1": (90.384 - 80.207j, True),
    "tl1_between": (90.384 - 80.207j, True),
    "closed": (90.373 - 80.247j, True),
}


def deck(name: str) -> str:
    return (FIX / f"N5_{name}.nec").read_text()


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = _NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def ours(text: str, basis: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return render(text, basis=basis)


@pytest.mark.parametrize("name", list(ROWS))
def test_the_fixture_printouts_are_the_issues_numbers(name):
    """The oracle's rows, as #2426 reports them, from the committed printouts."""
    z = drive_z((FIX / f"N5_{name}.out").read_text())
    assert abs(z - ROWS[name][0]) <= 0.0011, z


@pytest.mark.parametrize("name", list(ROWS))
def test_the_card_decides_whether_the_ends_join(name):
    """Red without the reader: the card refused as a network card."""
    wires = parse_nec5(deck(name)).wires
    joined = wires[0].end2 == wires[1].end1
    assert joined == ROWS[name][1]
    if not joined:
        assert wires[1].end1 == (5.02, 0.0, 0.0)  # left where the deck put it


@pytest.mark.integration
@pytest.mark.parametrize("name", list(ROWS))
def test_razor2p_reproduces_each_row(name):
    z = drive_z(ours(deck(name), "razor2p"))
    assert abs(z - ROWS[name][0]) <= RAZOR_OHM, z


@pytest.mark.integration
def test_bs2_shows_the_same_connection_decision():
    """bs2 sits well off NEC-5 on this coarse mesh (it is not the twin), but
    the card moves it the same way: connected or not."""
    gap, tl001, tl1, closed = (
        drive_z(ours(deck(n), "bs2")) for n in ("gap", "tl001", "tl1", "closed")
    )
    assert gap == tl001
    assert abs(tl1 - gap) > 50
    assert abs(tl1 - closed) < 1.0, (tl1, closed)


def test_the_card_is_echoed_in_place():
    out = ours(deck("tl1_between"), "razor2p")
    echo = [ln for ln in out.splitlines() if ln.startswith((" TL", " GW", " GE"))]
    assert [ln[:3] + ln[3:9].strip() for ln in echo[:4]] == [
        " GW1",
        " TL0",
        " GW2",
        " GE0",
    ]
    assert echo[1] == " TL    0     0  1.00000E-01"


def test_a_tl_after_ge_is_still_a_line():
    text = deck("gap").replace("EX 0 1 3", "TL 1 3 2 3 50 5\nEX 0 1 3")
    parsed = parse_nec5(text)
    assert len(parsed.transmission_lines) == 1
    assert parsed.transmission_lines[0].z0 == 50.0
    # ... and it carries no tolerance: the gap stays open
    assert parsed.wires[0].end2 != parsed.wires[1].end1


def test_a_later_card_replaces_an_earlier_one():
    text = deck("tl1").replace("TL 0 0 0.1", "TL 0 0 0.1\nTL 0 0 0.001")
    wires = parse_nec5(text).wires
    assert wires[0].end2 != wires[1].end1


# A 5e-5 m gap on 1 m segments: inside the default 1e-4 tolerance, outside 1e-5.
# Licensed NEC-5 joins it under no card, a missing, zero or negative TNODE (the
# default), and leaves it open under TNODE 1e-5 (N5_near_*.out).
NEAR = {
    "near_default": True,
    "near_zero": True,
    "near_neg": True,
    "near_short": True,
    "near_tiny": False,
}


@pytest.mark.parametrize("name", list(NEAR))
def test_a_missing_zero_or_negative_tnode_is_the_default(name):
    wires = parse_nec5(deck(name)).wires
    assert (wires[0].end2 == wires[1].end1) == NEAR[name]
    z = drive_z((FIX / f"N5_{name}.out").read_text())
    assert (abs(z - (90.373 - 80.247j)) < 0.002) == NEAR[name]


@pytest.mark.parametrize(
    "name", ["near_default", "near_zero", "near_neg", "near_short"]
)
def test_those_answer_as_the_default_on_razor2p(name):
    assert drive_z(ours(deck(name), "razor2p")) == drive_z(
        ours(deck("near_default"), "razor2p")
    )


def test_a_tnode_past_a_segment_is_refused_as_nec5_stops():
    """``TL 0 0 5`` and ``TL 0 0 2``: NEC-5 stops, "Edge length ... is zero
    after applying tolerance" (N5_big.out); one segment (1) and 0.9 solve."""
    assert "ANTENNA INPUT PARAMETERS" not in (FIX / "N5_big.out").read_text()
    assert "zero after applying tolerance" in (FIX / "N5_big.out").read_text()
    with pytest.raises(DeckError, match="no edge length"):
        parse_nec5(deck("big"))
    for t in ("1", "0.9"):
        parse_nec5(deck("closed").replace("GW 1", f"TL 0 0 {t}\nGW 1", 1))


def test_a_non_finite_tnode_is_refused_by_name():
    text = deck("tl1").replace("TL 0 0 0.1", "TL 0 0 1e999")
    with pytest.raises(DeckError, match="geometry tolerance card TL needs a finite"):
        parse_nec5(text)


def test_nec42_refuses_the_card_by_name():
    """Licensed NEC-4.2 stops on a TL in the geometry section (N42_tl1)."""
    assert "ANTENNA INPUT PARAMETERS" not in (FIX / "N42_tl1.out").read_text()
    assert "ANTENNA INPUT PARAMETERS" in (FIX / "N42_gap.out").read_text()
    for name in ("tl1", "tl1_between"):
        with pytest.raises(DeckError, match="TL arrives before GE"):
            parse_nec4(deck(name))
    parse_nec4(deck("gap"))  # the same deck without the card reads


@needs_razor2p
@pytest.mark.parametrize(
    "path", sorted(FIX.glob("N5_*.nec")), ids=lambda p: p.stem.removeprefix("N5_")
)
def test_the_razor2p_executable_answers_as_the_launcher(path, tmp_path):
    assert_razor2p_parity(path, tmp_path)
