"""The nec2c layout prints a swept NE or NH with the card after it, at every
frequency (momwire#2557).

Under a multi-frequency ``FR`` nec2c runs nothing at an ``NE``/``NH`` card.
The next execute card runs the sweep and prints the near field, then its own
table, at each frequency.  This engine ran the sweep at the ``NE``, so the
``RP`` after it had only the last frequency's solve to read.

``NEC2C`` records the tables nec2c 1.3.1 printed for each deck (black-box
runs, 2027-01-01).  ``KEPT`` are the decks where nec2c prints nothing for a
near-field card and says nothing about it; this engine still answers them.
"""

from __future__ import annotations

import re

import pytest

from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import run_deck

_TABLE = re.compile(
    r"-- (RADIATION PATTERNS|NEAR ELECTRIC FIELDS|NEAR MAGNETIC FIELDS"
    r"|ANTENNA INPUT PARAMETERS|FREQUENCY) --|(ONLY ONE NEAR)"
)
_SHORT = {
    "RADIATION PATTERNS": "RP",
    "NEAR ELECTRIC FIELDS": "NE",
    "NEAR MAGNETIC FIELDS": "NH",
    "ANTENNA INPUT PARAMETERS": "Z",
    "FREQUENCY": "F",
}

_DIPOLE = "CE swept near\nGW 1 9 0. 0. -2.5 0. 0. 2.5 0.001\nGE 0\nEX 0 1 5 0 1.\n"
_RAISED = (
    "CE swept near\nGW 1 9 0. 0. 3. 0. 0. 8. 0.001\nGE 0\nGN 1\n{gd}EX 0 1 5 0 1.\n"
)
_SWEEP = "FR 0 3 0 0 28. 1.\n"
_RP = "RP 0 3 1 1000 0. 0. 45. 0.\n"
_NE = "NE 0 2 1 1 -1. 0. 0. 2. 0. 0.\n"
_NH = _NE.replace("NE", "NH")
_LD = "LD 4 1 5 5 50. 0.\n"
_EX = "EX 0 1 5 0 1.\n"
_GD = "GD 0 0 0 0 13. .005 10. 0.\n"
_RP2 = "RP 2 3 1 1000 0. 0. 30. 0.\n"
_START = _DIPOLE + _SWEEP

NEC2C = {
    "ne_rp": (_START + _NE + _RP, "F Z NE RP " * 3),
    "nh_rp": (_START + _NH + _RP, "F Z NH RP " * 3),
    "ne_xq": (_START + _NE + "XQ\n", "F Z NE " * 3),
    "ne_ex_rp": (_START + _NE + _EX + _RP, "F Z NE RP " * 3),
    "ne_ek_rp": (_START + _NE + "EK\n" + _RP, "F Z NE RP " * 3),
    "ne_ld_rp_ne": (_START + _NE + _LD + _RP + _NE, "F Z NE RP " * 3 + "NE"),
    "ne_pt_rp": (_START + _NE + "PT -1 0 0 0\n" + _RP, "F Z NE RP " * 3),
    "ne_gd_rp": (_START + _NE + _GD + _RP, "F Z NE RP " * 3),
    "ne_nh_xq": (_START + _NE + _NH + "XQ\n", "ONLY " + "F Z NH " * 3),
    "ne_rp_nh_rp": (_START + _NE + _RP + _NH + _RP, "F Z NE RP " * 3 + "NH RP"),
    "two_sweeps": (
        _START + _NE + _RP + _SWEEP + _NH + _RP + _NE,
        "F Z NE RP " * 3 + "F Z NH RP " * 3 + "NE",
    ),
    "cliff": (
        _RAISED.format(gd=_GD) + _SWEEP + _NE + _RP2,
        "F Z NE RP " * 3,
    ),
}

KEPT = {
    # No execute card before the next FR, or the end: nec2c prints no answer.
    "ne": (_START + _NE, "F Z NE " * 3),
    "ne_fr_rp": (
        _START + _NE + "FR 0 1 0 0 30. 0\n" + _RP,
        "F Z NE " * 3 + "F Z RP",
    ),
    "ne_nh": (_START + _NE + _NH, "ONLY " + "F Z NH " * 3),
    # An XQ after new state: nec2c runs the sweep and drops the near field.
    "ne_ld_xq": (_START + _NE + _LD + "XQ\n", "F Z NE " * 3),
    # A near field replaced after new state: nec2c gives no notice.
    "ne_ld_ne_xq": (_START + _NE + _LD + _NE + "XQ\n", "ONLY " + "F Z NE " * 3),
    # The pattern is refused (its GD card came later); the near field is not.
    "ne_gd_cliff": (_RAISED.format(gd="") + _SWEEP + _NE + _GD + _RP2, "F Z NE " * 3),
}

DECKS = {name: deck for name, (deck, _want) in {**NEC2C, **KEPT}.items()}


@pytest.fixture(autouse=True)
def _one_engine_per_test():
    with nec_portal.engine_scope():
        yield


def _tables(text: str) -> list[str]:
    return ["ONLY" if m[2] else _SHORT[m[1]] for m in _TABLE.finditer(text)]


def _table(text: str, kind: str, which: int = 0) -> list[str]:
    """The ``which``-th table of a kind, its heading to the blank after it."""
    lines = text.splitlines()
    at = [
        i
        for i, ln in enumerate(lines)
        if (m := _TABLE.search(ln)) and m[1] and _SHORT[m[1]] == kind
    ][which]
    end = next(
        i
        for i in range(at + 2, len(lines))
        if not lines[i].strip() or "Compute Time" in lines[i]
    )
    return lines[at:end]


@pytest.mark.parametrize("name", sorted(DECKS))
def test_the_tables_and_their_order(name):
    deck, want = {**NEC2C, **KEPT}[name]
    assert _tables(run_deck(deck)[0]) == want.split()


def test_each_frequency_prints_its_own_tables():
    text = run_deck(NEC2C["ne_rp"][0])[0]
    for i, mhz in enumerate((28, 29, 30)):
        for kind, card in (("NE", _NE), ("RP", _RP)):
            one = run_deck(_DIPOLE + f"FR 0 1 0 0 {mhz}. 0\n" + card)[0]
            assert _table(text, kind, i) == _table(one, kind), (mhz, kind)


def test_the_sweep_runs_once_and_under_the_state_at_the_card_that_runs_it(monkeypatch):
    solves = []
    real = nec_portal._run_records

    def counted(*args, **kwargs):
        solves.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(nec_portal, "_run_records", counted)
    loaded = run_deck(_START + _NE + _LD + _RP)[0]
    assert solves == [28.0, 29.0, 30.0]
    before = run_deck(_DIPOLE + _LD + _SWEEP + _NE + _RP)[0]
    for which in range(3):
        for kind in ("Z", "NE", "RP"):
            assert _table(loaded, kind, which) == _table(before, kind, which)


def test_a_print_control_read_while_the_sweep_waits_governs_it():
    text = run_deck(NEC2C["ne_pt_rp"][0])[0]
    assert "CURRENTS AND LOCATION" not in text
    charges = run_deck(_START + _NE + "PQ 0 1 2 4\n" + _RP)[0]
    assert charges.count("CHARGE DENSITIES") == 3


def test_a_refused_pattern_leaves_the_near_field_and_the_sweep(monkeypatch):
    def refuse(*_args):
        raise nec_portal.PortalError("no pattern here")

    monkeypatch.setattr(nec_portal, "_pattern_lines", refuse)
    text = run_deck(NEC2C["ne_rp"][0])[0]
    assert _tables(text) == ["F", "Z", "NE"] * 3
    assert text.count("ERROR: no pattern here") == 3


def test_a_late_gd_still_refuses_the_cliff_by_name():
    text = run_deck(KEPT["ne_gd_cliff"][0])[0]
    assert "ERROR: RP 2 after a GD card read since the run" in text
    # The same GD card, with an NH card between, is no less late.
    deck = _RAISED.format(gd="") + _SWEEP + _NE + _GD + _NH + _RP2
    text = run_deck(deck)[0]
    assert _tables(text) == ["ONLY", *["F", "Z", "NH"] * 3]
    assert "ERROR: RP 2 after a GD card read since the run" in text
