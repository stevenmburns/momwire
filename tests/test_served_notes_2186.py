"""momwire#2186 ask 3: the printout says whether a tried feature served.

Line 2 keeps meaning TRIED (`+pair_reuse`, `+rotational_symmetry`); the blank
lines under it carry one note per such feature saying whether it was used,
measured from the solves (`momwire._served`). Everything from the banner on,
and the line count, are the printout without the notes.

Every deck here is invented. The one-shot runs go through the launcher
entry (`_shell.main` in a subprocess, `test_pair_reuse_declined_advisory_2186.launch`),
so the solvers are the production ones; the rest through `_shell.render`.
"""

from __future__ import annotations

import math

import pytest

from momwire import _features, _served
from momwire.dropin.nec5 import _printout, _shell
from test_pair_reuse_declined_advisory_2186 import dipole, launch, unclocked

REUSE = "MOMWIRE_X_PAIR_REUSE"
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"


def vertical(radials: int = 32) -> str:
    """A ground-plane vertical in free space over `radials` level radials
    from its base, fed at the base segment on the axis: N copies of one
    sector about the z axis."""
    lines = ["CM invented: a vertical over a radial screen", "CE"]
    lines.append("GW 1,11,0,0,1.,0,0,6.,0.001")
    for i in range(radials):
        phi = 2 * math.pi * i / radials
        x, y = 5.0 * math.cos(phi), 5.0 * math.sin(phi)
        lines.append(f"GW {i + 2},7,0,0,1.,{x:.8f},{y:.8f},1.,0.001")
    lines += ["GE 0,-1", "FR 0,1,0,0,14.", "EX 0,1,1,0,1,0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def pair(steps: int = 1) -> str:
    """Two parallel 201-segment dipoles (402 segments, past every small-deck
    floor): the reuse serves it on bs2, razor2p and sinusoidal."""
    return (
        "CM invented: two parallel dipoles\nCE\n"
        "GW 1 201 0 -5 10 0 5 10 0.001\nGW 2 201 3 -5 10 3 5 10 0.001\nGE 0\n"
        f"EX 0 1 101 0 1 0\nFR 0 {steps} 0 0 14.0 0.5\nXQ\nEN\n"
    )


def head(printout: str, n: int = 6) -> list[str]:
    return printout.split("\n")[:n]


@pytest.fixture
def features(monkeypatch):
    """No feature variable but the ones a test sets."""
    import os

    for key in list(os.environ):
        if key.startswith(_features.ENV_PREFIX):
            monkeypatch.delenv(key)

    def on(*names):
        for name in names:
            monkeypatch.setenv(name, "1")

    return on


# --- the entry: served and declined, both features --------------------------


def test_a_radial_screen_is_served_by_rotational_symmetry(tmp_path):
    _, text = launch(tmp_path, vertical(), basis="bs2", **{ROT: "1"})
    lines = text.splitlines()
    # line 2 may go on to say "uncertified on this platform" (macOS)
    assert " +rotational_symmetry" in lines[1], lines[1]
    # 32 radials at eight decimals about the origin: exact only at 4 sectors,
    # which the route took before momwire#2340; now all 32, idealised.
    assert lines[2].startswith(
        " momwire: rotational_symmetry used (32 sectors, deck snapped by up to "
    ), lines[2]
    assert lines[3:5] == ["", ""]


def typed_vertical(radials: int = 7, cx: float = 0.3, cy: float = 0.2) -> str:
    """`vertical`'s screen about an off-origin axis, every coordinate written
    to seven significant digits as a hand-typed deck is: its rotated copies
    miss by ~1e-7 of its extent, inside the route's 1e-6 bar and outside the
    1e-9 one, so it is solved as its symmetric idealisation."""
    lines = ["CM invented: a hand-typed vertical over a radial screen", "CE"]
    lines.append(f"GW 1,11,{cx:.7g},{cy:.7g},1.,{cx:.7g},{cy:.7g},6.,0.001")
    for i in range(radials):
        phi = 2 * math.pi * i / radials
        x, y = cx + 5.0 * math.cos(phi), cy + 5.0 * math.sin(phi)
        lines.append(f"GW {i + 2},7,{cx:.7g},{cy:.7g},1.,{x:.7g},{y:.7g},1.,0.001")
    lines += ["GE 0,-1", "FR 0,1,0,0,14.", "EX 0,1,1,0,1,0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def test_a_snapped_screen_says_how_far_it_was_moved(tmp_path):
    _, text = launch(tmp_path, typed_vertical(), basis="bs2", **{ROT: "1"})
    note = text.splitlines()[2]
    assert note.startswith(
        " momwire: rotational_symmetry used (7 sectors, deck snapped by up to "
    ), note
    moved = float(note.split("up to ")[1].split(" m)")[0])
    assert 1e-9 < moved < 1e-5, note


def test_a_dipole_is_declined_by_both_and_each_says_why(tmp_path):
    _, text = launch(tmp_path, dipole(21), basis="bs2", **{REUSE: "1", ROT: "1"})
    lines = text.splitlines()
    assert " +pair_reuse+rotational_symmetry" in lines[1], lines[1]
    assert lines[2] == (
        " momwire: pair_reuse not used - too few segments to repay the plan (N < 200)"
    )
    assert lines[3].startswith(" momwire: rotational_symmetry not used - "), lines[3]
    assert "rotational symmetry:" not in lines[3]
    assert len(lines[3]) <= _served.WIDTH
    assert lines[4] == ""


@pytest.mark.parametrize(
    ("basis", "dialect"),
    [("bs2", "nec5"), ("razor2p", "nec5"), ("sinusoidal", "nec4"), ("bs2", "nec4")],
)
def test_pair_reuse_served_says_used(basis, dialect, features):
    features(REUSE)
    text = _shell.render(pair(), basis=basis, dialect=dialect)
    assert "ERROR" not in text, text[-400:]
    assert head(text, 3)[2] == " momwire: pair_reuse used"


@pytest.mark.parametrize(
    ("basis", "dialect", "reason"),
    [
        ("bs2", "nec5", "too few segments to repay the plan (N < 200)"),
        ("razor2p", "nec5", "too few segments to repay the plan (N < 400)"),
        ("sinusoidal", "nec4", "too few segments to repay the plan (N < 400)"),
    ],
)
def test_pair_reuse_declined_names_the_advisorys_reason(
    basis, dialect, reason, features
):
    features(REUSE)
    text = _shell.render(dipole(20), basis=basis, dialect=dialect)
    assert head(text, 3)[2] == f" momwire: pair_reuse not used - {reason}"


# --- what the notes leave alone -----------------------------------------------


@pytest.mark.parametrize("dialect", ["nec5", "nec4"])
def test_the_notes_replace_blank_lines_and_move_nothing_else(dialect, features):
    """On against off on a deck both features decline (the same numbers):
    the same line count, line 1 and every line from the banner on equal."""
    deck = dipole(21)
    off = _shell.render(deck, basis="bs2", dialect=dialect).split("\n")
    features(REUSE, ROT)
    on = _shell.render(deck, basis="bs2", dialect=dialect).split("\n")
    blanks = 3 if dialect == "nec5" else 2
    assert len(on) == len(off)
    assert on[0] == off[0]
    assert off[2 : 2 + blanks] == [""] * blanks
    assert on[2].startswith(" momwire: pair_reuse not used")
    assert on[3].startswith(" momwire: rotational_symmetry not used")
    # the NEC-4.2 slot prints measured seconds: masked
    assert unclocked("\n".join(on[2 + blanks :])) == unclocked(
        "\n".join(off[2 + blanks :])
    )


def test_a_deck_that_tries_nothing_has_no_note(features):
    text = _shell.render(pair(), basis="bs2")
    assert head(text, 5)[2:5] == ["", "", ""]


def test_a_switch_the_basis_ignores_gets_no_note(features):
    """sg (the Galerkin sinusoidal) ignores rotational symmetry: line 2
    does not name it, so no note does either."""
    features(ROT)
    text = _shell.render(vertical(), basis="sg")
    assert "+rotational_symmetry" not in head(text)[1]
    assert head(text, 5)[2:5] == ["", "", ""]


def test_a_refusal_before_any_solve_gets_no_note(features):
    features(REUSE)
    text = _shell.render("CM x\nCE\nGW 1 0 0 0 0 0 0 1 0.001\nGE 0\nEN\n", basis="bs2")
    assert "NEC ERROR" in text
    assert head(text, 3)[1].endswith("+pair_reuse")
    assert head(text, 3)[2] == ""


# --- several solves under one header, and one header per structure ---------


def test_a_sweep_says_used_at_every_solve(features):
    features(REUSE)
    text = _shell.render(pair(steps=3), basis="bs2")
    assert head(text, 3)[2] == " momwire: pair_reuse used at all 3 solves"


def test_each_chained_structure_says_its_own(features):
    """An NX chain prints one header per structure; each header reports the
    solves of its own structure."""
    features(REUSE)
    served = pair().replace("XQ\nEN\n", "XQ\nNX\n")
    text = _shell.render(served + dipole(21), basis="bs2")
    notes = [
        line for line in text.split("\n") if line.startswith(" momwire: pair_reuse")
    ]
    assert notes == [
        " momwire: pair_reuse used",
        " momwire: pair_reuse not used - too few segments to repay the plan (N < 200)",
    ]


def test_the_stream_writes_the_notes(features):
    features(REUSE)
    pieces = []
    data = iter([pair().replace("XQ\nEN\n", "XQ\nNX\n").encode("latin-1"), b""])
    _shell.stream(lambda: next(data), pieces.append, basis="bs2")
    first = b"".join(pieces).split(b"\r\n")
    assert first[2] == b" momwire: pair_reuse used"


def test_the_nec2d_printout_writes_the_notes(features):
    """NEC-2D's banner is printed before its solves; its notes are written
    over its two blank lines once they are made."""
    from momwire.dropin.nec2c import _nec2d
    from momwire.dropin.nec2c import _portal as _p

    features(REUSE)
    before = (_p._active_basis_name, _p._active_basis_spelled)
    _p._active_basis_name, _p._active_basis_spelled = "bs2", None
    try:
        text = _nec2d.render(dipole(21).replace(",", " "))
    finally:
        _p._active_basis_name, _p._active_basis_spelled = before
    lines = text.split("\n")
    assert lines[1].endswith("+pair_reuse"), lines[1]
    assert lines[2] == (
        " momwire: pair_reuse not used - too few segments to repay the plan (N < 200)"
    )
    assert lines[4].startswith(" " * 33 + "*")


# --- the note's text ------------------------------------------------------------


def test_the_wording_of_every_case():
    used, no = _served.Outcome(True), _served.Outcome(False, "the reason")
    assert _served.note("pair_reuse", [used]) == " momwire: pair_reuse used"
    assert _served.note("pair_reuse", [no]) == (
        " momwire: pair_reuse not used - the reason"
    )
    assert _served.note("pair_reuse", [used, used]) == (
        " momwire: pair_reuse used at all 2 solves"
    )
    assert _served.note("pair_reuse", [no, no, no]) == (
        " momwire: pair_reuse not used at any of 3 solves - the reason"
    )
    assert _served.note("pair_reuse", [used, no, used]) == (
        " momwire: pair_reuse used at 2 of 3 solves; not used at the rest - the reason"
    )
    sectors = _served.Outcome(True, detail="8 sectors")
    assert _served.note("rotational_symmetry", [sectors]) == (
        " momwire: rotational_symmetry used (8 sectors)"
    )
    assert _served.note("pair_reuse", []) is None


def test_a_long_reason_is_cut_to_the_width_and_spelt_in_latin_1():
    long = _served.Outcome(False, "λ " + "x" * 300)
    text = _served.note("pair_reuse", [long], _shell.transliterate)
    assert len(text) == _served.WIDTH and text.endswith("...")
    text.encode("latin-1")
    assert "lambda" in text


def test_razor2ps_tokens_read_as_the_advisorys_words():
    assert _served._reason("chop") == (
        "the fill's moments are chopped, which reuse does not serve"
    )
    assert _served._reason("unfused") == "this fill does not take the fused kernel"
    assert _served._reason("") == _served.NO_REASON


def test_every_note_fits_the_fewest_blank_lines(features):
    """At most one note per noted feature, and every writer has at least that
    many blank lines under line 2 (NEC-5 three, NEC-4.2 and NEC-2D two)."""
    from momwire.dropin.nec2c import _nec2d

    def blanks(lines):
        n = 0
        while lines[2 + n] == "":
            n += 1
        return n

    counts = {
        "nec5": blanks(_printout.render_header(None).split("\n")),
        "nec4": blanks(_printout.render_header(None, dialect="nec4").split("\n")),
        "nec2d": blanks(_nec2d._banner()),
    }
    assert counts == {"nec5": 3, "nec4": 2, "nec2d": 2}
    assert len(_served.NOTED) <= min(counts.values())


def test_place_never_adds_a_line():
    lines = ["1", "stamp", "", "*"]
    _served.place(lines, 2, ["a", "b"])
    assert lines == ["1", "stamp", "a", "*"]


def test_nothing_is_recorded_outside_a_scope(features):
    """A library solve (no drop-in) records nothing and pays one read."""
    features(REUSE)
    assert _served._SCOPE.get() is None
    assert _served.take() == {}
