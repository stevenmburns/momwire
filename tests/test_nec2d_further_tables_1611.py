"""The NEC-2D layout prints every RP, NE and NH card of a run (momwire#1611).

`test_portal_further_tables_1611.py` holds this for the nec2c layout.  The
NEC-2D one, which 4nec2 reads, has its own card loop (NEC-2D's main program),
and until this change it echoed a card with nothing new and printed nothing
for it, exit 0.  Under a frequency sweep it lost more: an NE card waits there
for the next execute card, and that card found nothing new, so the whole
sweep printed no answer at all.

The reference is NEC-2D itself: `fixtures/nec2d_further_1611` holds the
printouts of `nec2dx.f` (its README names the build).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from test_nec2d_launchers_2138 import _printout, _stdin_names, layout_mismatches

from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import engine_scope, main

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "nec2d_further_1611"
DECKS = sorted(p.stem for p in FIXTURES.glob("*.deck"))
PROG = "momwire-nec2d-sinusoidal"

_HEADING = re.compile(
    r"- - - (RADIATION PATTERNS|NEAR ELECTRIC FIELDS|NEAR MAGNETIC FIELDS"
    r"|ANTENNA INPUT PARAMETERS) - - -"
)
_SHORT = {
    "RADIATION PATTERNS": "RP",
    "NEAR ELECTRIC FIELDS": "NE",
    "NEAR MAGNETIC FIELDS": "NH",
    "ANTENNA INPUT PARAMETERS": "Z",
}

_DIPOLE = "CE further\nGW 1 9 0. 0. -2.5 0. 0. 2.5 0.001\nGE 0\nEX 0 1 5 0 1.\n"
_GROUND = "CE further\nGW 1 9 0. 0. 3. 0. 0. 8. 0.001\nGE 0\n{gn}EX 0 1 5 0 1.\n"
_AT_30 = "FR 0 1 0 0 30. 0\n"
_SWEEP = "FR 0 3 0 0 28. 1.\n"
_RP = "RP 0 3 1 1000 0. 0. 45. 0.\n"
_NE = "NE 0 2 1 1 -1. 0. 0. 2. 0. 0.\n"
_GD = "GD 0 0 0 0 13. .005 10. 0.\n"


def _deck(name: str) -> str:
    return (FIXTURES / f"{name}.deck").read_text()


def _oracle(name: str) -> str:
    return (FIXTURES / f"{name}.out").read_text()


def _tables(text: str) -> list[str]:
    return [_SHORT[m.group(1)] for m in _HEADING.finditer(text)]


def _table(text: str, kind: str, which: int = 0) -> list[str]:
    """One table, from its heading to the next card echo or section."""
    lines = text.split("\n")
    at = [
        i
        for i, ln in enumerate(lines)
        if (m := _HEADING.search(ln)) and _SHORT[m[1]] == kind
    ][which]
    end = next(
        i
        for i in range(at + 1, len(lines))
        if re.search(r"DATA CARD NO\.|- - - [A-Z ]+(?: - - -)+$", lines[i])
    )
    return [ln for ln in lines[at:end] if ln.strip()]


def test_the_oracle_decks_are_all_here():
    assert len(DECKS) == 12


@pytest.mark.parametrize("name", DECKS)
def test_the_printout_is_nec2d_s_line_for_line(name, tmp_path):
    ours, theirs = _printout(PROG, _deck(name), tmp_path), _oracle(name)
    assert _tables(ours) == _tables(theirs)
    bad = layout_mismatches(ours, theirs)
    assert not bad, "\n".join(f"{n}:\n  {a!r}\n  {b!r}" for n, a, b in bad[:8])


@pytest.mark.parametrize("name", ["rp_ne", "ne_rp", "sweep_ne_rp"])
def test_every_call_form_prints_them(name, tmp_path):
    """The deck file form, 4nec2's two names on stdin, and decks on stdin."""
    want = _tables(_oracle(name))
    assert _tables(_stdin_names(PROG, _deck(name), tmp_path)) == want
    out = io.StringIO()
    chain = _deck(name).replace("EN\n", "NX\n") + _deck(name)
    with engine_scope():
        main(["-", "-"], stdin=io.StringIO(chain), stdout=out, prog=PROG)
    assert _tables(out.getvalue()) == want * 2


def test_a_further_table_is_the_runs_own_and_solves_nothing(tmp_path, monkeypatch):
    solves = []
    real = nec_portal._run_records

    def counted(*args, **kwargs):
        solves.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(nec_portal, "_run_records", counted)
    both = _printout(PROG, _DIPOLE + _AT_30 + _RP + _NE, tmp_path)
    assert solves == [30.0]
    alone = _printout(PROG, _DIPOLE + _AT_30 + _NE, tmp_path)
    assert _table(both, "NE") == _table(alone, "NE")
    # After a sweep, the last frequency's.
    solves.clear()
    swept = _printout(PROG, _DIPOLE + _SWEEP + _RP + _NE, tmp_path)
    assert solves == [28.0, 29.0, 30.0]
    assert _table(swept, "NE") == _table(alone, "NE")


def test_a_waiting_sweep_prints_each_frequency_s_own_tables(tmp_path):
    text = _printout(PROG, _DIPOLE + _SWEEP + _NE + _RP, tmp_path)
    for i, mhz in enumerate((28.0, 29.0, 30.0)):
        for kind, card in (("NE", _NE), ("RP", _RP)):
            one = _printout(PROG, _DIPOLE + f"FR 0 1 0 0 {mhz} 0\n" + card, tmp_path)
            assert _table(text, kind, i) == _table(one, kind), (mhz, kind)


def test_a_cliff_after_a_gd_read_since_the_run_is_refused_in_place(tmp_path):
    """The nec2c layout's refusal: the run did not read the GD card.  The
    cards after the refusal still print."""
    head = _GROUND.format(gn="GN 1\n") + _AT_30
    cliff = _RP.replace("RP 0", "RP 2")
    text = _printout(PROG, head + _RP + _GD + cliff + _NE, tmp_path)
    assert _tables(text) == ["Z", "RP", "NE"]
    assert "NEC ERROR - RP 2 after a GD card read since the run" in text
    swept = _GROUND.format(gn="GN 1\n") + _SWEEP + _NE + _GD + cliff
    assert "NEC ERROR - RP 2 after a GD card" in _printout(PROG, swept, tmp_path)
    before = _printout(
        PROG, _GROUND.format(gn="GN 1\n" + _GD) + _AT_30 + _RP + cliff, tmp_path
    )
    assert _tables(before) == ["Z", "RP", "RP"]
    assert "NEC ERROR" not in before


def test_a_refused_near_field_does_not_take_the_next_pattern_with_it(
    tmp_path, monkeypatch
):
    """A near field refused as its table is drawn prints its reason; the RP
    after it still reads the run."""

    def refuse(*_args):
        raise nec_portal.PortalError("no near field here")

    monkeypatch.setattr(nec_portal, "near_field_values", refuse)
    text = _printout(PROG, _DIPOLE + _AT_30 + _RP + _NE + _RP, tmp_path)
    assert _tables(text) == ["Z", "RP", "RP"]
    assert text.count("NEC ERROR - no near field here") == 1
