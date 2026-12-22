"""The nec2 dialect's ``LD 5`` against nec2c (momwire#2400).

Measured 2026-12-17 on nec2c 1.3.1, black box, numbers only, on invented
decks (``tests/fixtures/ld_dialect_2399_2400/README.txt`` says how they were
run and lists the numbers).

nec2c answers a conductivity with the strong-skin-effect surface impedance
(1 + j)·sqrt(w·mu/(2·sigma))/(2·pi·a) Ohm/m at every skin depth, never the
exact internal impedance, with mu = 120·pi / 2.998e8: an ``LD 2`` of exactly
that R' and X' answers as the ``LD 5`` does on nec2c, digit for digit.  The
nec2 dialect read it as the exact impedance, NEC-4.2's reading, and answered
124.60 where nec2c answers 114.87 on ``ld5_s1e4``; it now reads it as nec2c
does.  The nec4 dialect keeps the exact impedance, which is what NEC-4.2
answers.
"""

from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_nec2c_parity, needs_nec2c

from momwire._wire_loading import nec2c_skin
from momwire.deck import parse
from momwire.dropin.nec2c import _portal, engine_scope

FIX = Path(__file__).resolve().parent / "fixtures" / "ld_dialect_2399_2400"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")

LD5 = ["ld5_s1e4", "ld5_s30", "ld5_cu", "ld5_ld2", "ld5_5m"]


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


def test_nec2c_answers_ld5_as_the_surface_impedance():
    """The oracle fact: on nec2c the ``LD 2`` carrying R' = X'
    = sqrt(w·mu/(2·sigma))/(2·pi·a) answers as ``ld5_s1e4``'s ``LD 5``, to
    every printed digit (16 decks agree, README).  And the dialect's skin
    is that R' at that frequency."""
    assert drive_row(oracle("ld2eq")) == drive_row(oracle("ld5_s1e4"))
    omega = 2 * 3.141592653589793 * 299.7925e6
    r = nec2c_skin(0.0005, 1e4) * omega**0.5
    assert f"{r:.10E}" in deck("ld2eq")
    assert f"{r / omega:.10E}" in deck("ld2eq")


@pytest.mark.parametrize("name", LD5)
def test_ld5_tracks_nec2c_on_nec2s_basis(name):
    """Red before the fix: ``ld5_s1e4`` answered 124.60 + j65.33 (0.03 %
    here is the bare dipole's own gap; the exact impedance is 8 % off)."""
    z, ref = drive_z(ours(name, "sinusoidal")), drive_z(oracle(name))
    assert abs(z - ref) / abs(ref) < 6e-4, (z, ref)


@pytest.mark.parametrize("name", ["ld5_s1e4", "ld5_cu", "ld5_ld2", "ld5_5m"])
def test_ld5_tracks_nec2c_on_the_default_basis(name, monkeypatch):
    """The issue's own route (bs2): within the basis's usual 1 %.  Red before
    the fix (125.5 against 114.9 on ``ld5_s1e4``)."""
    # momwire#2407: feed_break is opt-in (Steve, 12-22); this pins
    # LD 5 against nec2c (an oracle at the SAME mesh) on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    z, ref = drive_z(ours(name, "bs2")), drive_z(oracle(name))
    assert abs(z - ref) / abs(ref) < 0.012, (z, ref)


@pytest.mark.parametrize("basis", ["sinusoidal", "bs2"])
def test_ld5_is_the_ld2_nec2c_answers_it_with(basis):
    """The dialect's LD 5 and the oracle's equivalent LD 2 print the same
    drive row: the reading IS that series term."""
    assert drive_row(ours("ld5_s1e4", basis)) == drive_row(ours("ld2eq", basis))


def test_the_nec4_dialect_keeps_the_exact_impedance():
    """NEC-4.2 answers LD 5 with the exact internal impedance (its slot
    tracks it in ``test_ld_stacking_1814``), so the nec4 dialect still
    carries the conductivity, and the nec2 dialect carries nec2c's term."""
    text = deck("ld5_s1e4")
    (w42,) = parse(text, dialect="nec4").wires
    (w2,) = parse(text, dialect="nec2").wires
    assert w42.material.conductivity == 1e4
    assert w42.material.distributed_rlc is None
    assert w2.material.conductivity is None
    assert w2.material.distributed_rlc.skin == nec2c_skin(0.0005, 1e4)


def test_ld5_beside_ld2_on_one_wire_still_adds():
    (wire,) = parse(deck("ld5_ld2"), dialect="nec2").wires
    rlc = wire.material.distributed_rlc
    assert (rlc.kind, rlc.r, rlc.skin) == ("series", 50.0, nec2c_skin(0.0005, 1e4))


# -- the C++ route answers as the launcher -------------------------------------


@needs_nec2c
@pytest.mark.parametrize(
    "path",
    [FIX / f"N2_{n}.nec" for n in [*LD5, "ld2eq"]],
    ids=lambda p: p.stem.removeprefix("N2_"),
)
def test_the_nec2c_executable_answers_as_the_launcher(path, tmp_path):
    assert_nec2c_parity(path, tmp_path)
