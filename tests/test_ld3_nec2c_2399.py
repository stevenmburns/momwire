"""The nec2 dialect's ``LD 3`` against nec2c (momwire#2399).

Measured 2026-12-17 on nec2c 1.3.1, black box, numbers only, on invented
decks (``tests/fixtures/ld_dialect_2399_2400/README.txt``).

Not a reading: on NEC-2's own basis the nec2 dialect answers nec2c's LD 3 to
the bare deck's gap, at 11 and 21 segments, R alone and R, L and C together.
The issue's 4466 against 5241 is the default bs2 basis against NEC-2's
sinusoidal one on a load of 1e5 ohm/m, and an ``LD 2`` of the same R' gives
the same 4466 (an R-only parallel RLC is the R-only series one), so nothing
about LD 3 is involved.  These tests pin the reading so it stays nec2c's.
"""

from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_nec2c_parity, needs_nec2c

from momwire.dropin.nec2c import _portal, engine_scope

FIX = Path(__file__).resolve().parent / "fixtures" / "ld_dialect_2399_2400"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")

LD3 = ["ld3_r", "ld3_rlc", "ld3_rlc_21"]


def deck(name: str) -> str:
    return (FIX / f"N2_{name}.nec").read_text()


def drive_row(printout: str) -> list[str]:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = _NUM.findall(ln)
        if len(v) >= 6:
            return v
    raise AssertionError("no drive row")


def drive_z(printout: str) -> complex:
    v = drive_row(printout)
    return complex(float(v[4]), float(v[5]))


def oracle(name: str) -> str:
    return (FIX / f"N2_{name}.out").read_text()


def ours(name: str, basis: str) -> str:
    """The deck through the nec2 dialect's launcher on ``basis``."""
    out = io.StringIO()
    with warnings.catch_warnings(), engine_scope():
        warnings.simplefilter("ignore")
        code = _portal.main(
            ["--basis", basis],
            stdin=io.StringIO(deck(name)),
            stdout=out,
            stderr=io.StringIO(),
        )
    assert code == 0
    return out.getvalue()


@pytest.mark.parametrize("name", LD3)
def test_ld3_tracks_nec2c_on_nec2s_basis(name):
    """momwire#2399: the dialect's LD 3 reading is nec2c's.  Within the bare
    two-wire deck's own gap (0.01 %)."""
    z, ref = drive_z(ours(name, "sinusoidal")), drive_z(oracle(name))
    assert abs(z - ref) / abs(ref) < 2e-4, (z, ref)


@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_an_r_only_ld3_is_the_r_only_ld2(basis):
    """The issue's 4466 on bs2 is not LD 3's: the same R' as an ``LD 2``
    answers the same digits, on nec2c and on either basis here."""
    assert drive_row(oracle("ld3_r")) == drive_row(oracle("ld2_r"))
    assert drive_row(ours("ld3_r", basis)) == drive_row(ours("ld2_r", basis))


# -- the C++ route answers as the launcher -------------------------------------


@needs_nec2c
@pytest.mark.parametrize(
    "path",
    [FIX / f"N2_{n}.nec" for n in [*LD3, "ld2_r"]],
    ids=lambda p: p.stem.removeprefix("N2_"),
)
def test_the_nec2c_executable_answers_as_the_launcher(path, tmp_path):
    assert_nec2c_parity(path, tmp_path)
