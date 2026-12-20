"""The fat gate (scripts/windows_fat/fat_compare.py) reads the reactance and
susceptance of an EZNEC probe row as `<x>` on both sides.

momwire#2456: windows-nopython-fat (bs2) failed on two consecutive runs, each
time on one deck in ~2100, and both times only those two cells of an ANTENNA
INPUT PARAMETERS row at a 1e10-ohm probe differed (the rows below are the
two captures, verbatim). The probe's current is ~1e-9 A, so X and B are
round-off. Everything else in the row is still compared.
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
        "windows_fat_compare_mask_2456",
        ROOT / "scripts" / "windows_fat" / "fat_compare.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# the two captures: (fat, one)
CAPTURES = [
    (
        b"   21   206 1 -9.7659E-03 -6.4486E-01 -9.7659E-13 -6.4486E-11"
        b"  1.0000E+10 -2.6895E-08  1.0000E-10  3.1309E-28  2.0797E-11\r",
        b"   21   206 1 -9.7659E-03 -6.4486E-01 -9.7659E-13 -6.4486E-11"
        b"  1.0000E+10 -0.0000E+00  1.0000E-10 -0.0000E+00  2.0797E-11\r",
    ),
    (
        b"   21   207 1 -9.7134E-03 -6.4487E-01 -9.7134E-13 -6.4487E-11"
        b"  1.0000E+10  2.6894E-08  1.0000E-10 -3.1309E-28  2.0797E-11\r",
        b"   21   207 1 -9.7134E-03 -6.4487E-01 -9.7134E-13 -6.4487E-11"
        b"  1.0000E+10 -2.6894E-08  1.0000E-10 -0.0000E+00  2.0797E-11\r",
    ),
    (
        b"    7   209 1  7.1520E+01 -1.9473E-01  7.1520E-09 -1.9473E-11"
        b"  1.0000E+10  0.0000E+00  1.0000E-10  0.0000E+00  2.5576E-07\r",
        b"    7   209 1  7.1520E+01 -1.9473E-01  7.1520E-09 -1.9473E-11"
        b"  1.0000E+10 -3.8808E-09  1.0000E-10  4.5178E-29  2.5576E-07\r",
    ),
]


@pytest.mark.parametrize("fat,one", CAPTURES)
def test_each_capture_reads_the_same_after_the_mask(fat, one):
    fc = _fat_compare()
    assert fat != one
    assert fc.mask_probe_cells(fat) == fc.mask_probe_cells(one)
    masked = fc.mask_probe_cells(fat)
    assert masked.count(b"<x>") == 2
    # every cell but X and B is still there, in its column
    cells = fat.split()
    kept = cells[:8] + cells[9:10] + cells[11:]
    assert masked.split() == [*cells[:8], b"<x>", *cells[9:10], b"<x>", *cells[11:]]
    assert len(kept) == 10


def test_every_other_cell_of_a_probe_row_is_still_compared():
    fc = _fat_compare()
    fat, _ = CAPTURES[0]
    for old, new in (
        (b"-9.7659E-03", b"-9.7658E-03"),  # voltage
        (b"-9.7659E-13", b"-9.7658E-13"),  # current
        (b"2.0797E-11", b"2.0798E-11"),  # power
    ):
        assert fc.mask_probe_cells(fat) != fc.mask_probe_cells(fat.replace(old, new))


def test_a_row_that_is_not_a_probe_is_left_alone():
    fc = _fat_compare()
    rows = [
        # an ordinary feed: R and G are not the probe's
        b"    1     1 1  1.0000E+00  0.0000E+00  1.3E-02 -2.0E-03"
        b"  7.3100E+01  4.2500E+01  1.0230E-02 -5.9480E-03  6.8E-03\r",
        # R is 1e10 but G is not 1e-10
        b"   21   206 1 -9.7659E-03 -6.4486E-01 -9.7659E-13 -6.4486E-11"
        b"  1.0000E+10 -2.6895E-08  1.0001E-10  3.1309E-28  2.0797E-11\r",
        # a loading row: R 1e10 and nothing after it
        b"       4    1    1        1.0000E+10      FIXED IMPEDANCE \r",
    ]
    for row in rows:
        assert fc.mask_probe_cells(row) == row


@pytest.mark.skipif(
    sys.platform == "win32", reason="the stand-in executables are sh scripts"
)
@pytest.mark.parametrize("fat,one", CAPTURES[:1])
def test_the_gate_passes_a_masked_difference_and_names_it(
    fat, one, tmp_path, capsys, monkeypatch
):
    """End to end: two stand-in executables that differ only in a probe
    row's X and B; the gate passes, names the deck on a MASKED line, and
    counts it."""
    fc = _fat_compare()
    deck = tmp_path / "probe.nec"
    deck.write_text("CE\nEN\n")
    exes = []
    for name, row in (("fat", fat), ("one", one)):
        body = tmp_path / f"{name}.body"
        body.write_bytes(b" head\r\n" + row + b"\n tail\r\n")
        exe = tmp_path / name
        exe.write_text(f'#!/bin/sh\ncat "{body}" > "$2"\n')
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        exes.append(str(exe))
    monkeypatch.delenv("MW_EXE_COPY", raising=False)
    rc = fc.main(
        [exes[0], "avx2", exes[1], str(deck), "--copies", "policy", "--workers", "1"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert f"MASKED probe cells policy {deck}" in out
    assert "1 identical" in out and "0 different" in out
    assert "1 equal only after the probe-cell mask" in out
