"""The fat executables' by-name gate (scripts/windows_fat/fat_compare.py
--by-name) accepts the rename note in every form line 2's 79-column rule
leaves it, and only at the end of line 2.

momwire#2237: the first fixture deck with a `CM momwire: pair_reuse` card
(tests/fixtures/bs2_buried_cross_reuse_2237) adds "+pair_reuse" to a razor2p
line 2, and a copy named `momwire-nec5-razor2p-avx2.exe` then writes
"(renamed from -avx2)" (`_printout.compose_stamp`, momwire#2201), as the
launcher would: no executable bug, but the gate looked for the whole note
only. Pinned here against `compose_stamp` itself, so the gate and the rule
cannot part.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from momwire.dropin.nec5._printout import compose_stamp

ROOT = Path(__file__).resolve().parents[1]


def _fat_compare():
    spec = importlib.util.spec_from_file_location(
        "windows_fat_compare", ROOT / "scripts" / "windows_fat" / "fat_compare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("basis", ["razor2p", "bs2"])
@pytest.mark.parametrize("variant", ["avx2", "sse2"])
@pytest.mark.parametrize("fixed", ["", "+pair_reuse", "+pair_reuse+kcl_nullspace"])
def test_every_form_compose_stamp_writes_is_stripped(basis, variant, fixed):
    fc = _fat_compare()
    stem = f"momwire-nec5-{basis}-{variant}"
    plain = compose_stamp(basis, "0.101.1", variant, fixed)
    renamed = compose_stamp(
        basis, "0.101.1", variant, fixed, rename=f"(renamed from {stem})"
    )
    assert renamed != plain
    body = b"1\r\n" + renamed.encode() + b"\r\n rest\r\n"
    stripped, noted = fc.strip_rename(body, fc.rename_notes(stem))
    assert noted, renamed
    assert stripped == b"1\r\n" + plain.encode() + b"\r\n rest\r\n"


def test_the_pragma_deck_line_is_the_short_form():
    line = compose_stamp(
        "razor2p",
        "0.101.1",
        "avx2",
        "+pair_reuse",
        rename="(renamed from momwire-nec5-razor2p-avx2)",
    )
    assert line == " momwire 0.101.1 razor2p avx2 +pair_reuse (renamed from -avx2)"


def test_a_missing_note_or_one_elsewhere_is_not_stripped():
    fc = _fat_compare()
    notes = fc.rename_notes("momwire-nec5-razor2p-sse2")
    plain = b"1\r\n momwire 0.101.1 razor2p sse2\r\n"
    assert fc.strip_rename(plain, notes) == (plain, False)
    elsewhere = b"1\r\n momwire 0.101.1 razor2p sse2\r\n (renamed from -sse2)\r\n"
    assert fc.strip_rename(elsewhere, notes) == (elsewhere, False)


def test_every_header_of_a_chained_deck_is_stripped():
    """A chained (NX) or streamed deck writes one header per structure: the
    note comes off each line 2, and one header without it fails the gate."""
    fc = _fat_compare()
    notes = fc.rename_notes("momwire-nec5-bs2-sse2")
    head = b" momwire 0.101.1 bs2 sse2"
    noted = head + b" (renamed from momwire-nec5-bs2-sse2)"
    served = b" momwire: pair_reuse used"
    body = b"\r\n".join([b"1", noted, served, b" x", b"1", noted, b"", b" y", b""])
    want = b"\r\n".join([b"1", head, served, b" x", b"1", head, b"", b" y", b""])
    assert fc.strip_rename(body, notes) == (want, True)
    half = b"\r\n".join([b"1", noted, b" x", b"1", head, b" y", b""])
    assert fc.strip_rename(half, notes)[1] is False
