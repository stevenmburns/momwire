"""LD cards that stack on one wire, LD -1 inside a run, and the loading
table's LOCATION columns (momwire#1814, momwire#1661).

Measured 2026-12-17 on licensed NEC-4.2 (the release build) and nec2c 1.3.1,
black box, on invented decks (``tests/fixtures/ld_stacking_1814/README.txt``
says how they were run, and lists the numbers).

* **A second material on one wire.**  Two ``LD 5`` conductivities on one
  wire, a structure-wide one included, and two ``LD 2`` / ``LD 3`` per-metre
  RLCs: both engines ADD the two and print the "LOADED TWICE" note.  This
  engine carries one material of each kind per wire and kept only the last
  card's (84.08 where NEC-4.2 answers 87.42), so it now refuses by name.
* **A material beside another load.**  An ``LD 5`` or ``LD 2`` on a wire
  that also carries a lumped load, or an ``LD 5`` beside an ``LD 2``: served
  before, and still served; both engines print the note, and now so do we.
* **LD -1 inside a run.**  Neither engine clears there: 10 ohm then ``LD -1``
  answers 148.53 + j37.58 against 89.45 + j45.04 for the 10 ohm alone, a load
  the table never prints.  A number with no defined meaning, so refused by
  name (CLAUDE.md, "Dialects", rule 3); this engine used to clear.  An
  ``LD -1`` that opens a run clears, as before.
* **LOCATION columns.**  A THRU of 0 prints as FROM, tag 0 prints blank,
  FROM and THRU both 0 print blank, and all three 0 print ``ALL``, in each
  engine's own layout; nec2c names LD 2 / LD 3 rows "(PER METER)".
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_nec2c_parity, needs_nec2c

from momwire.deck import DeckError, parse
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5._nec4 import render

FIX = Path(__file__).resolve().parent / "fixtures" / "ld_stacking_1814"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
TWICE = "SOME OF THE ABOVE SEGMENTS HAVE BEEN LOADED TWICE - IMPEDANCES ADDED"
# The slot's gap on this 11-segment dipole (tests/test_ld_runs_1812.py): the
# bare dipole alone is 0.97 % of |Z| from NEC-4.2.
GAP = 0.012


def deck(name: str) -> str:
    return (FIX / f"{name}.nec").read_text()


def oracle(name: str) -> list[str]:
    return (FIX / f"{name}.out").read_text().splitlines()


def ours42(text: str) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return render(text, basis="sinusoidal").splitlines()


def ours2(text: str) -> list[str]:
    stdout, _err = run_deck(text)
    return stdout.splitlines()


def drive_rows(lines: list[str]) -> list[str]:
    at = next(i for i, line in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in line)
    rows = []
    for line in lines[at + 1 :]:
        if len(_NUM.findall(line)) >= 6:
            rows.append(line)
        elif rows:
            break
    return rows


def drive_z(lines: list[str]) -> complex:
    v = _NUM.findall(drive_rows(lines)[0])
    return complex(float(v[4]), float(v[5]))


def loading(lines: list[str], until: str) -> list[str]:
    start = next(i for i, line in enumerate(lines) if "IMPEDANCE LOADING" in line)
    stop = next(i for i in range(start, len(lines)) if until in lines[i])
    return lines[start:stop]


# Each dialect's printout, and where its loading table ends.
SLOTS = {
    "N2": (ours2, "ANTENNA ENVIRONMENT"),
    "N42": (ours42, "MATRIX TIMING"),
}
DIALECT = {"N2": "nec2", "N42": "nec4"}

# -- what NEC adds and this engine refuses -------------------------------------

# (deck, refusal, the oracle's evidence: a deck whose drive row it is NOT, or
# IS, and which)
REFUSED = [
    ("two_ld5", "a second conductivity", "ld5_second_alone", False),
    ("ld5_structure_and_wire", "a second conductivity", "two_ld5", True),
    ("two_ld2", "a second per-unit-length RLC", "ld2_sum_alone", True),
    ("ld0_then_clear", "LD -1 directly after another LD card", "ld0_alone", False),
    ("clear_between", "LD -1 directly after another LD card", "ld0_alone", False),
]


@pytest.mark.parametrize("slot", ["N2", "N42"])
@pytest.mark.parametrize("name, why, other, same", REFUSED, ids=[r[0] for r in REFUSED])
def test_what_nec_adds_or_hides_is_refused_by_name(slot, name, why, other, same):
    """The oracle's evidence first: NEC stacked the cards (its note is
    printed, and the drive row is, or is not, the other deck's).  Then ours:
    the dialect refuses at the parse, and the printout is that refusal."""
    theirs = oracle(f"{slot}_{name}")
    assert any(TWICE in line for line in theirs)
    assert (drive_rows(theirs) == drive_rows(oracle(f"{slot}_{other}"))) == same
    with pytest.raises(DeckError, match=re.escape(why)):
        parse(deck(f"{slot}_{name}"), dialect=DIALECT[slot])
    printout, _until = SLOTS[slot]
    text = "\n".join(printout(deck(f"{slot}_{name}")))
    assert why in text and "ERROR" in text
    assert "ANTENNA INPUT PARAMETERS" not in text


def test_the_issue_numbers():
    """momwire#1814's own figures, NEC-4.2 release build: two LD 5 at 1e6
    and 2e6 S/m 87.4149 + j50.6035 (the last alone 84.0795 + j47.9115); 10
    ohm, LD -1, 20 ohm 163.472 + j33.9091 (nec2c 163.47 + j33.909)."""
    assert drive_z(oracle("N42_two_ld5")) == complex(87.4149, 50.6035)
    assert drive_z(oracle("N42_ld5_second_alone")) == complex(84.0795, 47.9115)
    assert drive_z(oracle("N42_clear_between")) == complex(163.472, 33.9091)
    assert drive_z(oracle("N2_clear_between")) == complex(163.47, 33.909)


# -- a material beside another load: served, and the note ----------------------

STACKED = ["ld5_and_ld0", "ld2_and_ld0", "ld5_and_ld2"]


@pytest.mark.parametrize("slot", ["N2", "N42"])
@pytest.mark.parametrize("name", STACKED)
def test_a_material_beside_another_load_prints_the_note(slot, name):
    printout, until = SLOTS[slot]
    theirs = oracle(f"{slot}_{name}")
    ours = printout(deck(f"{slot}_{name}"))
    assert any(TWICE in line for line in theirs)
    assert loading(ours, until) == loading(theirs, until)


@pytest.mark.parametrize("name", STACKED)
def test_a_material_beside_another_load_tracks_nec42(name):
    theirs = drive_z(oracle(f"N42_{name}"))
    assert abs(drive_z(ours42(deck(f"N42_{name}"))) - theirs) <= GAP * abs(theirs)


def test_ld2_beside_ld0_tracks_nec2c(monkeypatch):
    """The nec2 dialect's LD 5 is not held to nec2c here: its skin-effect
    reading differs from nec2c's at these conductivities on its own (the
    single card already does), which is not this issue."""
    # momwire#2407: feed_break is opt-in (Steve, 12-22); this pins
    # stacked LD against nec2c (same mesh) on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    theirs = drive_z(oracle("N2_ld2_and_ld0"))
    assert abs(drive_z(ours2(deck("N2_ld2_and_ld0"))) - theirs) <= GAP * abs(theirs)


# -- LD -1 that opens a run ----------------------------------------------------


@pytest.mark.parametrize("slot", ["N2", "N42"])
def test_ld_minus_one_opening_a_run_clears(slot):
    printout, _until = SLOTS[slot]
    alone = f"{slot}_ld0_seg3_alone"
    assert drive_rows(oracle(f"{slot}_clear_opens_run")) == drive_rows(oracle(alone))
    assert drive_rows(printout(deck(f"{slot}_clear_opens_run"))) == drive_rows(
        printout(deck(alone))
    )


# -- the LOCATION columns (momwire#1661, momwire#1814 item 4) ------------------

ADDRESSES = [
    "addr_thru0",
    "addr_ld5_all",
    "addr_ld5_wire",
    "addr_ld2_all",
    "addr_ld3_wire",
    "addr_small_all",
    "addr_small_wires",
]


@pytest.mark.parametrize("slot", ["N2", "N42"])
@pytest.mark.parametrize("name", ADDRESSES)
def test_the_loading_table_is_the_oracles_byte_for_byte(slot, name):
    printout, until = SLOTS[slot]
    theirs = loading(oracle(f"{slot}_{name}"), until)
    assert loading(printout(deck(f"{slot}_{name}")), until) == theirs


@pytest.mark.parametrize("slot", ["N2", "N42"])
def test_a_thru_of_zero_loads_from_alone(slot):
    """``LD 0 1 8 0`` is segment 8 alone: written that way, ld0_alone printed
    89.451 + j45.044 on both engines, its ``LD 0 1 8 8`` row to every digit
    (the same probe run).  Ours reads it so too, and the addr_thru0 deck's
    two THRU-0 cards are two one-segment loads."""
    printout, _until = SLOTS[slot]
    text = deck(f"{slot}_ld0_alone")
    assert "LD 0,1,8,8," in text
    assert drive_rows(printout(text.replace("LD 0,1,8,8,", "LD 0,1,8,0,"))) == (
        drive_rows(printout(text))
    )
    model = parse(deck(f"{slot}_addr_thru0"), dialect=DIALECT[slot])
    assert len(model.loads) == 2


# -- the C++ route answers as the launcher -------------------------------------


@needs_nec2c
@pytest.mark.parametrize(
    "path", sorted(FIX.glob("N2_*.nec")), ids=lambda p: p.stem.removeprefix("N2_")
)
def test_the_nec2c_executable_answers_as_the_launcher(path, tmp_path):
    assert_nec2c_parity(path, tmp_path)
