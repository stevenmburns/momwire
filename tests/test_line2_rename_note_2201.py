"""Line 2 keeps the "(renamed from ...)" note when a feature is stamped
(momwire#2201).

A deprecated executable name (`momwire-nec5-razor2p-sse2`, `-avx2`; #2090,
standalone/exe_name.h) ends line 2 with "(renamed from <old name>)". The note
is 40 columns, so after a feature stamp (+pair_reuse, 12) the whole line is 81
columns and the cut order (#2158) dropped the note outright: nothing in the
executables lost it, the overflow rule took it. The rename note now gives up
its old name first, keeping the tail after the basis name
("(renamed from -sse2)"), and only then goes.

The fat executable's own path (a Windows file name) cannot be exercised here,
so what is held is the one function both copies build line 2 with, Python's
`compose_stamp` and the C++ `engine_stamp`, on the lines a deprecated name
makes. `deprecation_note` is the executable's (exe_name.h), read from source.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from momwire import _accel
from momwire.dropin.nec5._printout import compose_stamp

ROOT = Path(__file__).resolve().parents[1]
PAIR = "+pair_reuse"
PRAGMA = "(pragma ignored: rotational_symmetry)"


def old_name(launcher: str, variant: str) -> str:
    """exe_name.h's `deprecation_note`."""
    return f"(renamed from {launcher}-{variant})"


NAMES = [
    ("momwire-nec5-razor2p", "razor2p", "sse2"),
    ("momwire-nec5-razor2p", "razor2p", "avx2"),
    ("momwire-nec5-bs2", "bs2", "sse2"),
    ("momwire-nec5-bs2", "bs2", "avx2"),
]
VERSIONS = ["0.99.0", "0.101.0"]


@pytest.fixture
def cxx():
    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec5_engine_stamp"):
        pytest.skip("the compiled writer is not loaded")
    return acc.nec5_engine_stamp


def both(cxx, *args):
    line = compose_stamp(*args)
    assert cxx(*args) == line, args
    return line


def test_the_note_text_is_the_executables():
    # the helper above is exe_name.h's, character for character
    src = (ROOT / "standalone" / "exe_name.h").read_text()
    assert '"(renamed from " + launcher + "-" + variant + ")"' in src


@pytest.mark.parametrize(("launcher", "basis", "variant"), NAMES)
@pytest.mark.parametrize("version", VERSIONS)
def test_no_feature_keeps_the_whole_note(cxx, launcher, basis, variant, version):
    note = old_name(launcher, variant)
    line = both(cxx, basis, version, variant, "", "", note)
    assert line == f" momwire {version} {basis} {variant} {note}"
    assert len(line) <= 79


@pytest.mark.parametrize(("launcher", "basis", "variant"), NAMES[:2])
@pytest.mark.parametrize("version", VERSIONS)
def test_razor2p_with_a_stamped_feature_keeps_a_rename_note(
    cxx, launcher, basis, variant, version
):
    note = old_name(launcher, variant)
    line = both(cxx, basis, version, variant, PAIR, "", note)
    # the measured case: 81 columns whole (0.99.0), so the note gives up its
    # old name, never the whole note
    assert line.endswith(f" {PAIR} (renamed from -{variant})"), line
    assert len(line) <= 79
    assert line.split()[2] == basis


@pytest.mark.parametrize(("launcher", "basis", "variant"), NAMES[2:])
@pytest.mark.parametrize("version", VERSIONS)
def test_bs2_with_a_stamped_feature_fits_the_whole_note(
    cxx, launcher, basis, variant, version
):
    note = old_name(launcher, variant)
    line = both(cxx, basis, version, variant, PAIR, "", note)
    assert line.endswith(f" {PAIR} {note}"), line
    assert len(line) <= 79


@pytest.mark.parametrize(("launcher", "basis", "variant"), NAMES[:2])
def test_the_whole_note_stays_where_it_fits(cxx, launcher, basis, variant):
    # a feature stamp short enough that the whole line is <= 79 columns
    note = old_name(launcher, variant)
    line = both(cxx, basis, "0.99.0", variant, "+x", "", note)
    assert line.endswith(f" +x {note}")


def test_the_pragma_notes_go_before_the_rename_note(cxx):
    note = old_name("momwire-nec5-razor2p", "avx2")
    line = both(cxx, "razor2p", "0.101.0", "avx2", PAIR, PRAGMA, note)
    assert line.endswith(f" {PAIR} (renamed from -avx2)"), line
    assert "pragma" not in line


def test_the_measured_line_at_0_101_0(cxx):
    note = old_name("momwire-nec5-razor2p", "sse2")
    line = both(cxx, "razor2p", "0.101.0", "sse2", PAIR, "", note)
    assert line == " momwire 0.101.0 razor2p sse2 +pair_reuse (renamed from -sse2)"
    assert len(line) == 62


def test_an_old_name_without_the_basis_in_it_falls_back_to_renamed(cxx):
    line = both(
        cxx,
        "razor2p",
        "0.101.0",
        "sse2",
        PAIR,
        "",
        "(renamed from foo-sse2-bar-baz-quux-quuz-corge)",
    )
    assert line.endswith(f" {PAIR} (renamed)"), line


def test_the_rename_note_goes_before_the_basis(cxx):
    note = old_name("momwire-nec5-razor2p", "avx2")
    line = both(cxx, "razor2p", "0.101.0", "avx2", "+" + "f" * 48, "", note)
    assert "renamed" not in line
    assert line.split()[2] == "razor2p"
    assert len(line) <= 79
