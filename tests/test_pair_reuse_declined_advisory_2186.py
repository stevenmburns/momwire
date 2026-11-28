"""momwire#2186: a pair-reuse decline is an advisory, and advisories print clean.

Line 2 of a printout still means "tried" (`+pair_reuse`); what was missing is
the reason a deck ran the ordinary fill, said on stderr under
``MOMWIRE_ADVISORIES`` as rotational symmetry's decline is. The advisory text
is the category and the message: no path, no source line.

Every run here goes through the real launcher entry (`_shell.main` in a
subprocess) or `_shell.render`, so the constructors are the production ones.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from momwire import _fill_report
from momwire.dropin.nec5 import _shell
from test_rotational_symmetry_dropin_1338 import screen

SHELL = (
    "import sys; from momwire.dropin.nec5._shell import main; "
    "sys.exit(main(sys.argv[1:], basis=sys.argv.pop(1), dialect='nec5'))"
)
REUSE = "MOMWIRE_X_PAIR_REUSE"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
_CLOCK = re.compile(r"msec|SEC\.|TIME|Time|FILL|FACTOR", re.I)


def dipole(n: int) -> str:
    return (
        f"CM d\nCE\nGW 1,{n},0,0,-2.5,0,0,2.5,0.001\nGE 0,-1\nFR 0,1,0,0,14.\n"
        f"EX 0,1,{n // 2 + 1},0,1,0\nPQ 0\nRP 0,19,1,1000,0.,0.,5.,0.,0.\nEN\n"
    )


def launch(tmp_path: Path, deck: str, basis: str = "bs2", **env: str):
    """`(stderr, printout)` of one launcher process over `deck`."""
    src, out = tmp_path / "deck.nec", tmp_path / "deck.out"
    src.write_text(deck)
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MOMWIRE_X_") and k not in ("MOMWIRE_ADVISORIES",)
    }
    base.pop("PYTHONWARNINGS", None)
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            SHELL.replace("sys.argv.pop(1)", f"'{basis}'"),
            str(src),
            str(out),
        ],
        capture_output=True,
        text=True,
        env={**base, **env},
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    return done.stderr, out.read_text()


def unclocked(text: str) -> list[str]:
    return [s for s in text.splitlines() if not _CLOCK.search(s)]


def test_a_small_deck_names_the_segment_floor(tmp_path):
    err, _ = launch(tmp_path, dipole(21), MOMWIRE_ADVISORIES="deck", **{REUSE: "1"})
    lines = [ln for ln in err.splitlines() if "PairReuseDeclined" in ln]
    assert len(lines) == 1, err
    assert "too few segments to repay the plan (N < 200)" in lines[0]


def test_a_served_deck_prints_no_decline(tmp_path):
    err, out = launch(tmp_path, dipole(400), MOMWIRE_ADVISORIES="deck", **{REUSE: "1"})
    assert "PairReuseDeclined" not in err, err
    assert "+pair_reuse" in out


def test_line_2_still_says_tried_on_a_declined_deck(tmp_path):
    _, out = launch(tmp_path, dipole(21), MOMWIRE_ADVISORIES="deck", **{REUSE: "1"})
    assert "+pair_reuse" in out.splitlines()[1]


@pytest.mark.parametrize("setting", [None, "off"])
def test_off_is_silent_and_the_printout_is_unchanged(tmp_path, setting):
    env = {} if setting is None else {"MOMWIRE_ADVISORIES": setting}
    err, out = launch(tmp_path, dipole(21), **env, **{REUSE: "1"})
    assert err == ""
    _, loud = launch(tmp_path, dipole(21), MOMWIRE_ADVISORIES="deck", **{REUSE: "1"})
    assert unclocked(out) == unclocked(loud)


def test_advisory_lines_carry_no_path_and_no_source_line(tmp_path):
    reuse_err, _ = launch(
        tmp_path, dipole(21), MOMWIRE_ADVISORIES="deck", **{REUSE: "1"}
    )
    rot_err, _ = launch(
        tmp_path,
        screen("nec5", long_radial=True),
        MOMWIRE_ADVISORIES="deck",
        **{ROT: "1"},
    )
    for err, category in (
        (reuse_err, "PairReuseDeclined"),
        (rot_err, "RotationalSymmetryDeclined"),
    ):
        body = [
            ln for ln in err.splitlines() if not ln.startswith("momwire: advisories")
        ]
        assert body, err
        assert any(ln.startswith(f"{category}: ") for ln in body), err
        assert not any(".py" in ln for ln in body), err
        # one line per advisory: nothing indented (the source line) follows
        assert not any(ln.startswith(" ") for ln in body), err


def test_the_format_is_category_and_message():
    assert _shell.advisory_text("why", UserWarning) == "UserWarning: why\n"


# --- every decline reason, where it is raised ---------------------------------

JUNCTION = """CM y
CE
GW 1,11,0,0,5,0,0,10,0.001
GW 2,11,0,0,5,3,0,8,0.001
GW 3,11,0,0,5,-3,0,8,0.001
GW 4,11,0,0,5,0,3,8,0.001
GE 1,-1
GN 1
EX 0,1,2,0,1,0
FR 0,1,0,0,7.
RP 0,3,1,1000,0.,0.,45.,0.,0.
EN
"""


def declined(deck: str, basis: str, dialect: str, monkeypatch) -> list[str]:
    monkeypatch.setenv(REUSE, "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        text = _shell.render(deck, basis=basis, dialect=dialect)
    assert "ERROR" not in text, text[-400:]
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, _fill_report.PairReuseDeclined)
    ]


@pytest.mark.parametrize(
    ("deck", "basis", "dialect", "reason"),
    [
        (dipole(21), "bs2", "nec5", "too few segments to repay the plan (N < 200)"),
        (dipole(20), "razor2p", "nec5", "too few segments to repay the plan (N < 400)"),
        (
            dipole(20),
            "sinusoidal",
            "nec4",
            "too few segments to repay the plan (N < 400)",
        ),
        (JUNCTION, "sinusoidal", "nec4", "the NEC-4 junction kernel"),
    ],
    ids=["bs2-floor", "razor-floor", "sinusoidal-floor", "nec4-junction"],
)
def test_each_decline_names_its_reason(deck, basis, dialect, reason, monkeypatch):
    (message,) = declined(deck, basis, dialect, monkeypatch)
    assert message == f"MOMWIRE_X_PAIR_REUSE: filled the ordinary way; {reason}"


def test_a_reason_is_said_once_per_solver():
    class S:
        _pair_reuse_from_registry = True

    ledger = _fill_report.FillLedger()
    ledger.reuse = _fill_report.declined_entry("path-rule")
    s = S()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fill_report._warn_declined(s, ledger)
        _fill_report._warn_declined(s, ledger)
    assert len(caught) == 1
    assert "integration path rule" in str(caught[0].message)


def test_a_cm_pragma_reaches_the_advisory(tmp_path):
    """No env var: the deck's own `CM momwire: pair_reuse` asks, and is told."""
    err, _ = launch(
        tmp_path, "CM momwire: pair_reuse\n" + dipole(21), MOMWIRE_ADVISORIES="deck"
    )
    assert "PairReuseDeclined: " in err and "(N < 200)" in err, err


def _small_bs2(**kw):
    from momwire.bspline import BSplineSolver

    wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
    return BSplineSolver(wires=wire, n_per_edge_per_wire=[[21]], wire_radius=1e-3, **kw)


def _advised(solver) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.compute_impedance()
    return [w for w in caught if issubclass(w.category, _fill_report.PairReuseDeclined)]


def test_an_explicit_keyword_is_never_advised(monkeypatch):
    """Only the registry's request is advised: `pair_reuse=True` (what a front
    end passes when its checkbox is ticked) stays silent."""
    monkeypatch.delenv(REUSE, raising=False)
    solver = _small_bs2(pair_reuse=True)
    assert not _advised(solver)
    assert "too few segments" in solver.pair_reuse_declined


def test_the_registry_request_is_advised(monkeypatch):
    monkeypatch.setenv(REUSE, "1")
    assert len(_advised(_small_bs2())) == 1
