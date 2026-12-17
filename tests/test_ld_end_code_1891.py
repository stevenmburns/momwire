"""An ``LD`` card's end code outside {0, 1, 2} on the NEC-5 dialect
(momwire#1891).

Measured 2026-12-17 on licensed NEC-5 (nec5-ripplefix), black box, on
invented decks (``tests/fixtures/ld_end_code_1891/README.txt`` says how they
were run and lists the numbers).  NEC-5 reads the fourth field of an ``LD``
card as: 0, the signed-node spelling; 1, end 1 of segment ``|LDTAGF|``; ANY
other value, end 2 of segment ``|LDTAGF|``.  The segment's sign is ignored
once the field is nonzero.  This dialect used to refuse every value but 0,
1 and 2, and every negative segment with a nonzero end code; it now reads
them as NEC-5 does.  A zero segment with a nonzero end code still refuses
(NEC-5 stops on it), and so does a segment past the wire's end.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_razor2p_parity, needs_razor2p

from momwire.deck import DeckError
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._shell import render

FIX = Path(__file__).resolve().parent / "fixtures" / "ld_end_code_1891"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")

# (deck, the deck NEC-5 answers it as, digit for digit)
SAME = [
    ("s5t3", "s5t2"),
    ("s5t7", "s5t2"),
    ("s5tm1", "s5t2"),
    ("s5t2", "s5t0"),
    ("sm3t1", "s3t1"),
    ("sm3t2", "s3t2"),
    ("ld0s5t7", "ld0s5t2"),
]


def deck(name: str) -> str:
    return (FIX / f"N5_{name}.nec").read_text()


def oracle(name: str) -> str:
    return (FIX / f"N5_{name}.out").read_text()


def ours(text: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return render(text)


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = _NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def loading_rows(printout: str) -> list[str]:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "IMPEDANCE LOADING" in ln)
    return [ln for ln in lines[at:] if "FIXED IMPEDANCE" in ln or "SERIES" in ln]


@pytest.mark.parametrize(("name", "twin"), SAME)
def test_nec5_answers_the_two_spellings_alike(name, twin):
    """The oracle fact the reading rests on: the two printouts' drive rows
    are the same digits, and differ from the other end of the segment."""
    assert drive_z(oracle(name)) == drive_z(oracle(twin))
    assert drive_z(oracle("s5t1")) != drive_z(oracle("s5t2"))
    assert drive_z(oracle("s3t1")) != drive_z(oracle("s3t2"))


@pytest.mark.parametrize(("name", "twin"), SAME)
def test_the_dialect_reads_them_alike(name, twin):
    """Red before the fix: ``s5t3``/``s5t7``/``s5tm1`` refused on the end
    code, ``sm3t1``/``sm3t2`` on the negative segment."""
    (load,) = parse_nec5(deck(name)).loads
    (ref,) = parse_nec5(deck(twin)).loads
    assert (load.at, load.spec) == (ref.at, ref.spec)
    assert drive_z(ours(deck(name))) == drive_z(ours(deck(twin)))


# The node NEC-5 puts each load on (README: the drive row says which).
NODE = {
    "s5t0": 5,
    "s5t1": 4,
    "s5t2": 5,
    "s5t3": 5,
    "s5t7": 5,
    "s5tm1": 5,
    "s3t1": 2,
    "s3t2": 3,
    "sm3t1": 2,
    "sm3t2": 3,
    "ld0s5t2": 5,
    "ld0s5t7": 5,
}


@pytest.mark.parametrize("name", list(NODE))
def test_the_load_lands_where_nec5_puts_it(name):
    """The node, and the loading table's row byte for byte (FROM = THRU =
    ``|LDTAGF|``, one row: never a range)."""
    (load,) = parse_nec5(deck(name)).loads
    assert (load.at.tag, load.at.node) == (1, NODE[name])
    assert loading_rows(ours(deck(name))) == loading_rows(oracle(name))


@pytest.mark.parametrize("name", list(NODE))
def test_the_load_moves_the_drive_as_on_nec5(name):
    """What the load adds to the bare dipole's drive impedance, against
    NEC-5's.  The bare 11-segment dipole itself sits about 15 ohm from
    NEC-5 on this basis, so the load's own shift is what is compared; it
    tracks to under 9 %, where the next node over moves it by 30 % or more
    (README)."""
    bare_ours, bare_nec5 = drive_z(ours(deck("bare"))), drive_z(oracle("bare"))
    shift = drive_z(ours(deck(name))) - bare_ours
    ref = drive_z(oracle(name)) - bare_nec5
    assert abs(shift - ref) / abs(ref) < 0.09, (shift, ref)


def test_a_zero_segment_refuses_as_nec5_stops():
    assert "ANTENNA INPUT PARAMETERS" not in oracle("s0t3")
    with pytest.raises(DeckError, match="names segment 0 with 3 in its LDTAGT"):
        parse_nec5(deck("s0t3"))


def test_a_segment_past_the_wire_refuses():
    """NEC-5 runs ``LD 4,1,12,2`` on an 11-segment wire as no load at all;
    an answer with no meaning, so refused by name."""
    text = deck("s5t3").replace("LD 4,1,5,3,", "LD 4,1,-12,3,")
    with pytest.raises(DeckError, match="addresses segment 12 of tag 1"):
        parse_nec5(text)


def test_ex_keeps_the_strict_end_code():
    """NEC-5 stops on an ``EX`` with 3 in the same field (README), so the
    EX reading is unchanged."""
    text = deck("s5t0").replace("EX 4,1,6,0,", "EX 4,1,6,3,")
    with pytest.raises(DeckError, match="carries 3 in its EX's own end-code field"):
        parse_nec5(text)


# -- the C++ route answers as the launcher -------------------------------------


@needs_razor2p
@pytest.mark.parametrize(
    "path", sorted(FIX.glob("N5_*.nec")), ids=lambda p: p.stem.removeprefix("N5_")
)
def test_the_razor2p_executable_answers_as_the_launcher(path, tmp_path):
    """The C++ deck reader's twin of the reading, through a Python-free
    executable (``s0t3`` refuses on both routes alike)."""
    assert_razor2p_parity(path, tmp_path)
