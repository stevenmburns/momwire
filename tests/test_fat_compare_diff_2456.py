"""The fat gate (scripts/windows_fat/fat_compare.py) prints the lines of a
printout that differs, not just the deck's name.

momwire#2456: windows-nopython-fat (bs2) reported `DIFFER printout policy
...ground_rod_efhw_wa7ark.nec` twice on 2026-12-20, passed on the re-run, and
the differing bytes went with the runner. Each flake seen so far is a deck
with EZNEC's 1e10-ohm virtual-segment wire, whose printed reactance and power
cells are round-off that one last-bit change flips; the log of the run that
saw a difference must name the cell, so the next one can be told apart.
"""

from __future__ import annotations

import importlib.util
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fat_compare():
    spec = importlib.util.spec_from_file_location(
        "windows_fat_compare_2456", ROOT / "scripts" / "windows_fat" / "fat_compare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROW = b"  21   207 1 -9.7134E-03 -6.4487E-01  1.0000E+10 %s  1.0000E-10\r"


def test_the_differing_lines_name_both_sides_and_drop_the_cr():
    fc = _fat_compare()
    fat = b"\n".join([b" head\r", ROW % b"-2.6894E-08", b" tail\r"])
    one = b"\n".join([b" head\r", ROW % b"-0.0000E+00", b" tail\r"])
    out = fc.differing_lines(fat, one)
    assert out == [
        "  line 2 fat: " + (ROW % b"-2.6894E-08").rstrip(b"\r").decode(),
        "  line 2 one: " + (ROW % b"-0.0000E+00").rstrip(b"\r").decode(),
    ]


def test_a_longer_side_reads_none_and_the_rest_is_counted():
    fc = _fat_compare()
    assert fc.differing_lines(b"a\nb", b"a") == [
        "  line 2 fat: b",
        "  line 2 one: <none>",
    ]
    fat = b"\n".join(b"x%d" % k for k in range(10))
    one = b"\n".join(b"y%d" % k for k in range(10))
    out = fc.differing_lines(fat, one, limit=3)
    assert len(out) == 7
    assert out[:2] == ["  line 1 fat: x0", "  line 1 one: y0"]
    assert out[-1] == "  ... 7 more differing lines"
    assert fc.differing_lines(b"same\r\n", b"same\r\n") == []


@pytest.mark.skipif(
    sys.platform == "win32", reason="the stand-in executables are sh scripts"
)
def test_the_gate_prints_the_differing_cell(tmp_path, capsys, monkeypatch):
    """End to end: two stand-in executables that write the same printout but
    for the reactance cell; the gate fails and its output carries the cell."""
    fc = _fat_compare()
    deck = tmp_path / "pins.nec"
    deck.write_text("CE\nEN\n")
    exes = []
    for name, cell in (("fat", "-2.6894E-08"), ("one", "-0.0000E+00")):
        exe = tmp_path / name
        exe.write_text(
            "#!/bin/sh\n"
            f"printf ' head\\r\\n  21   207 1  1.0000E+10 {cell}\\r\\n tail\\r\\n' > \"$2\"\n"
        )
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        exes.append(str(exe))
    monkeypatch.delenv("MW_EXE_COPY", raising=False)
    rc = fc.main(
        [exes[0], "avx2", exes[1], str(deck), "--copies", "policy", "--workers", "1"]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert f"DIFFER printout policy {deck}" in out
    assert "  line 2 fat:   21   207 1  1.0000E+10 -2.6894E-08" in out
    assert "  line 2 one:   21   207 1  1.0000E+10 -0.0000E+00" in out
    assert "0 identical" in out and "1 different" in out
