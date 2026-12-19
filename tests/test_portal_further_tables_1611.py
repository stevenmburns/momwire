"""The nec2 portal prints every RP, NE and NH card of a run (momwire#1611
stage 2; momwire#1465, #1482).

An ``RP``/``NE``/``NH`` card with nothing new since the run before it runs
nothing.  nec2c prints its table of that run all the same, under the card's
own echo and with nothing else: no FREQUENCY block, no input parameters,
currents or power budget of its own.  Until momwire#1611 the portal echoed
such a card and printed nothing for it, exit 0, so ``RP`` then ``NE`` lost the
near field and ``NE`` then ``RP`` the pattern.

The plan, which card prints which table, is the NEC-4.2 printout's
(:func:`momwire.dropin.nec5._nec4_printout.further_tables`, momwire#1463); the
layout is nec2c's.  The four shapes #1465 measured are corpus decks
(``tests/fixtures/nec_portal/dipole_further_*``, captured from the corpus's
own oracle, ``5b4az.ae6ty.1.17``), so the corpus gates in ``test_portal.py``
hold them line for line and column for column like every other fixture.
This module holds what those gates do not: the blank lines of the four
captures, that a further table is the run's own table and is solved from the
run's own solve, and the shapes around them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import run_deck

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "nec_portal"

FURTHER = {
    "dipole_further_rp_ne": ("RADIATION PATTERNS", "NEAR ELECTRIC FIELDS"),
    "dipole_further_ne_rp": ("NEAR ELECTRIC FIELDS", "RADIATION PATTERNS"),
    "dipole_further_xq_rp_ne": ("RADIATION PATTERNS", "NEAR ELECTRIC FIELDS"),
    "dipole_further_rp_rp": ("RADIATION PATTERNS", "RADIATION PATTERNS"),
}

_TABLES = ("RADIATION PATTERNS", "NEAR ELECTRIC FIELDS", "NEAR MAGNETIC FIELDS")
_NUMBER = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")

_DIPOLE = "CE further tables\nGW 1 9 0. 0. -2.5 0. 0. 2.5 0.001\nGE 0\nEX 0 1 5 0 1.\n"
_RP = "RP 0 3 1 1001 0 0 45 0 1000\n"
_NE = "NE 0 2 1 1 -1. 0. 0. 2. 0. 0.\n"


@pytest.fixture(autouse=True)
def _one_engine_per_test():
    with nec_portal.engine_scope():
        yield


def _deck(name: str) -> str:
    return (FIXTURE_DIR / f"{name}.deck").read_text().split("\nNX")[0]


def _oracle(name: str) -> str:
    return (FIXTURE_DIR / f"{name}.out").read_text()


def _tables(text: str) -> list[str]:
    return [
        line.strip(" -") for line in text.splitlines() if line.strip(" -") in _TABLES
    ]


def _shape(line: str) -> tuple:
    """`test_portal.layout_signature`: each token's end column, and the token
    itself unless it is a number."""
    return tuple(
        (m.end(), "N" if _NUMBER.match(m.group()) else m.group())
        for m in re.finditer(r"\S+", line)
    )


def _frame(text: str) -> list[str]:
    """The deck's frame, from the comment heading through the NX echo: what
    the oracle and the portal print for the deck, banners aside."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if "COMMENTS" in ln)
    end = next(
        i for i, ln in enumerate(lines) if re.search(r"DATA CARD No:\s+\d+ NX", ln)
    )
    return lines[start : end + 1]


def _table_rows(text: str, heading: str, which: int) -> list[str]:
    """The ``which``-th table under ``heading``, its lines to the compute-time
    line."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.strip(" -") == heading]
    start = starts[which]
    end = next(i for i in range(start, len(lines)) if "Compute Time" in lines[i])
    return lines[start : end + 1]


# --------------------------------------------------------------------------
# the four shapes of momwire#1465, against the oracle
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FURTHER))
def test_every_table_prints_in_card_order(name):
    text = run_deck(_deck(name))[0]
    assert tuple(_tables(text)) == FURTHER[name]
    assert tuple(_tables(_oracle(name))) == FURTHER[name]
    # One run: one block of input parameters, currents and power budget.
    for heading in (
        "ANTENNA INPUT PARAMETERS",
        "CURRENTS AND LOCATION",
        "POWER BUDGET",
    ):
        assert text.count(heading) == 1, heading


@pytest.mark.parametrize("name", sorted(FURTHER))
def test_the_frame_matches_the_oracle_blank_lines_included(name):
    """Stricter than the corpus gate, which drops blank lines: every line of
    the frame, blanks included, has the oracle's shape.  The further table's
    two blanks above and four below are nec2c's."""
    ours = _frame(run_deck(_deck(name))[0])
    theirs = _frame(_oracle(name))
    assert len(ours) == len(theirs)
    for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        if "FILL:" in b:
            continue
        assert _shape(a) == _shape(b), f"{name} frame line {i}\n  {a!r}\n  {b!r}"


def test_a_further_table_is_the_runs_own_table():
    """RP then NE prints the same near field NE then RP prints for its run,
    byte for byte, and the same pattern: one solve, read twice."""
    rp_ne = run_deck(_deck("dipole_further_rp_ne"))[0]
    ne_rp = run_deck(_deck("dipole_further_ne_rp"))[0]
    for heading in ("NEAR ELECTRIC FIELDS", "RADIATION PATTERNS"):
        assert _table_rows(rp_ne, heading, 0) == _table_rows(ne_rp, heading, 0)


@pytest.mark.parametrize("name", sorted(FURTHER))
def test_nothing_is_solved_twice(name, monkeypatch):
    calls = []
    real = nec_portal._run_records

    def counted(*args, **kwargs):
        calls.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(nec_portal, "_run_records", counted)
    run_deck(_deck(name))
    assert calls == [30.0]


# --------------------------------------------------------------------------
# around the four shapes
# --------------------------------------------------------------------------


def test_a_further_table_after_a_sweep_reads_the_last_frequency():
    """nec2c prints a further card's table once, after the sweep's last
    frequency (oracle 1.17, 2026-12-19, FR 0 3 0 0 28 1 then RP then NE)."""
    sweep = run_deck(_DIPOLE + "FR 0 3 0 0 28. 1.\n" + _RP + _NE)[0]
    assert _tables(sweep) == ["RADIATION PATTERNS"] * 3 + ["NEAR ELECTRIC FIELDS"]
    assert sweep.count("ANTENNA INPUT PARAMETERS") == 3
    at_30 = run_deck(_DIPOLE + "FR 0 1 0 0 30. 0\n" + _NE)[0]
    assert _table_rows(sweep, "NEAR ELECTRIC FIELDS", 0) == _table_rows(
        at_30, "NEAR ELECTRIC FIELDS", 0
    )


def test_three_further_cards_and_an_idle_xq_between():
    text = run_deck(
        _DIPOLE
        + "FR 0 1 0 0 30. 0\n"
        + _NE
        + "XQ\n"
        + "NH 0 2 1 1 -1. 0. 0. 2. 0. 0.\n"
        + "PT -1 0 0 0\n"
        + _RP
    )[0]
    assert _tables(text) == [
        "NEAR ELECTRIC FIELDS",
        "NEAR MAGNETIC FIELDS",
        "RADIATION PATTERNS",
    ]
    assert text.count("ANTENNA INPUT PARAMETERS") == 1
    echoes = re.findall(r"DATA CARD No:\s+\d+ (\w\w)", text)
    assert echoes == ["EX", "FR", "NE", "XQ", "NH", "PT", "RP", "NX"]
    # The idle XQ still prints only its echo: the NH echo follows it.
    lines = text.splitlines()
    xq = next(i for i, ln in enumerate(lines) if re.search(r"No:\s+4 XQ", ln))
    assert re.search(r"No:\s+5 NH", lines[xq + 1])


def test_a_further_card_is_read_as_strictly_as_the_card_that_ran():
    """A form the dialect refuses is refused after a run too, by the deck
    reader: before momwire#1611 an idle RP 1 was echoed and skipped."""
    text = run_deck(
        _DIPOLE + "FR 0 1 0 0 30. 0\n" + _RP + "RP 1 3 1 1001 0 0 45 0 1000\n"
    )[0]
    assert "ERROR: RP mode 1 is not supported by this engine" in text
    assert "ANTENNA INPUT PARAMETERS" not in text
    sph = run_deck(
        _DIPOLE + "FR 0 1 0 0 30. 0\n" + _RP + "NE 1 1 1 1 10. 0. 0. 0. 0. 0.\n"
    )[0]
    assert "ERROR: NE coordinate system 1 (spherical)" in sph


_OVER_GROUND = (
    "CE further cliff\n"
    "GW 1 9 0. 0. 3. 0. 0. 8. 0.001\n"
    "GE 0\n"
    "GN 2 0 0 0 13. .005\n"
    "EX 0 1 5 0 1.\n"
    "FR 0 1 0 0 30. 0\n"
    "RP 0 3 1 1001 0 0 30 0 1000\n"
)


def test_a_further_cliff_after_a_gd_read_since_the_run_is_refused_where_it_stands():
    """The run did not read the GD card, so its pattern is refused in place,
    with the run's own tables printed above it.  A further RP 0 there does
    not read the second medium and prints."""
    text = run_deck(
        _OVER_GROUND + "GD 0 0 0 0 13. .005 10. 0.\nRP 2 3 1 1001 0 0 30 0 1000\n"
    )[0]
    assert _tables(text) == ["RADIATION PATTERNS"]
    assert "ERROR: RP 2 after a GD card read since the run it reports on" in text
    assert text.count("ANTENNA INPUT PARAMETERS") == 1
    plain = run_deck(
        _OVER_GROUND + "GD 0 0 0 0 13. .005 10. 0.\nRP 0 3 1 1001 0 0 30 0 1000\n"
    )[0]
    assert _tables(plain) == ["RADIATION PATTERNS", "RADIATION PATTERNS"]
    assert "ERROR" not in plain


def test_a_further_cliff_with_its_gd_before_the_run_prints_the_block():
    """GD before the run: the further RP 2 prints FAR FIELD GROUND PARAMETERS
    over the run's medium, as nec2c does (oracle 1.17, 2026-12-19)."""
    deck = _OVER_GROUND.replace("EX 0", "GD 0 0 0 0 13. .005 10. 0.\nEX 0")
    text = run_deck(deck + "RP 2 3 1 1001 0 0 30 0 1000\n")[0]
    assert _tables(text) == ["RADIATION PATTERNS", "RADIATION PATTERNS"]
    assert text.count("FAR FIELD GROUND PARAMETERS") == 1
    assert "--- LINEAR CLIFF ---" in text
    assert "EDGE DISTANCE=     10.00 METERS" in text


def test_a_deck_with_no_idle_card_never_loads_the_nec5_package(monkeypatch):
    """The plan lives in the NEC-5 drop-in package; a deck whose every
    execute card runs does not ask for it."""
    import sys

    monkeypatch.delitem(
        sys.modules, "momwire.dropin.nec5._nec4_printout", raising=False
    )
    deck = nec_portal.parse_deck(_DIPOLE + "FR 0 1 0 0 30. 0\n" + _RP)
    assert nec_portal._further_cards(deck) == {}
    assert "momwire.dropin.nec5._nec4_printout" not in sys.modules


@pytest.mark.parametrize(
    ("card", "sentence"),
    [
        (
            "RP 1 3 1 1001 0 0 45 0 1000",
            "RP mode 1 is not supported by this engine (modes 0, 2, 3 only)",
        ),
        (
            "NE 1 1 1 1 10. 0. 0. 0. 0. 0.",
            "NE coordinate system 1 (spherical) is not supported by this engine; "
            "rectangular (0) only",
        ),
    ],
)
def test_the_cxx_reader_refuses_an_idle_card_as_python_does(card, sentence):
    """`_nec4_deck_core.cpp` reads a further card as strictly as `deck._nec2`
    does, in the nec2 dialect as well as nec4 (momwire#1611)."""
    import importlib.util

    from momwire import _accel

    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec4_deck_dump"):
        pytest.skip("no compiled accelerator with the C++ deck readers")
    path = (
        Path(__file__).resolve().parents[1] / "scripts/core_split/nec4_deck_compare.py"
    )
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_deck_compare_1611", path
    )
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    text = _DIPOLE + "FR 0 1 0 0 30. 0\n" + _RP + card + "\n"
    first = acc.nec4_deck_dump(text.encode("latin-1"), "nec2").split("\n")[0]
    assert first.startswith("parse ! DeckError "), first
    assert bytes.fromhex(first.split(" ")[3]).decode("utf-8") == sentence
    assert (
        nc.dc.first_difference(
            nc.py_parse(text, "nec2"), nc.cxx_parse(text, "nec2", acc)
        )
        is None
    )
