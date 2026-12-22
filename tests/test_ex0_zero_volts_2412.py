"""``EX 0`` at zero volts drives at 1 V on every slot (momwire#2412).

nec2c, licensed NEC-4.2 and licensed NEC-5 all drive an `EX 0` card written
with zero volts at 1 V, with another source driving or not and on a network
port too (`tests/fixtures/ex0_zero_volts_2412/`, README there). The dialect's
own read has said so since momwire#1041, but the NEC-2 portal and the NEC-4.2
slot read the card's fields again for the printout's V column and the drive,
and applied 0 V: the printout's V read 0 and its impedance 0/0.

Held here, per slot: the printout's V column is the oracle's, the zero-volt
deck prints the control deck's rows to the byte, and the rows sit near the
oracle's at the precision the surrounding tests use for the dialect (a basis
is not the oracle's, so Z is held to a bar, V and the 1:1 control exactly).
The C++ seam and run core print what Python prints.
"""

from __future__ import annotations

import importlib.util
import io
import re
from pathlib import Path

import pytest

from momwire.deck._cards import parse_card
from momwire.deck._nec2 import ex0_volts
from momwire.dropin.nec2c import _portal
from momwire.dropin.nec5._shell import render

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "ex0_zero_volts_2412"
DECKS = FIX / "decks"
ZERO = ("single_zero", "two_sources", "tl_zero")
CONTROL = {
    "single_zero": "single_one",
    "two_sources": "two_sources_one",
    "tl_zero": "tl_one",
}
NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d\d")
# The input-impedance bar per slot, relative to the oracle's |Z|. Measured
# 2026-12-17 on Rocketlake over the three zero-volt decks: the NEC-2 portal
# (sinusoidal) is within 1.3 % of nec2c, the NEC-4.2 slot (bs2) within 1.6 %
# of NEC-4.2, the NEC-5 slot (razor2p) within 1e-4 of NEC-5. The bars are
# that with headroom; the bug itself moved Z to 0/0.
Z_REL = {"nec2c": 0.02, "nec42": 0.025, "nec5": 1e-3}


def _deck(name: str) -> str:
    return (DECKS / f"{name}.nec").read_text()


def _oracle(engine: str, name: str) -> str:
    return (FIX / engine / f"{name}.out").read_bytes().decode("latin-1")


def aip_rows(text: str) -> list[list[float]]:
    """The ANTENNA INPUT PARAMETERS rows, as [V re, V im, I re, I im, Z re,
    Z im, Y re, Y im, P]. NEC-5 prints an extra integer column, which the
    float pattern skips."""
    lines = text.replace("\r\n", "\n").splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            rows: list[list[float]] = []
            for row in lines[i + 1 :]:
                nums = NUM.findall(row)
                if len(nums) == 9:
                    rows.append([float(x) for x in nums])
                elif rows:
                    break
            return rows
    raise AssertionError("no ANTENNA INPUT PARAMETERS block")


def _nec2c_slot(name: str) -> str:
    out, err = io.StringIO(), io.StringIO()
    rc = _portal.main(
        [], stdin=io.StringIO(_deck(name) + "\nNX\n"), stdout=out, stderr=err
    )
    assert rc == 0, err.getvalue()
    return out.getvalue()


def _nec42_slot(name: str, basis: str = "bs2") -> str:
    return render(_deck(name), basis=basis, dialect="nec4")


def _nec5_slot(name: str) -> str:
    return render(_deck(name), basis="razor2p", dialect="nec5")


SLOTS = {
    "nec2c": (_nec2c_slot, "nec2c"),
    "nec42": (_nec42_slot, "nec42"),
    "nec5": (_nec5_slot, "nec5"),
}


def _close(got: list[list[float]], want: list[list[float]], rel: float) -> None:
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g[0:2] == w[0:2], (g, w)  # V column: the oracle's, exactly
        zg, zw = complex(g[4], g[5]), complex(w[4], w[5])
        assert abs(zg - zw) <= rel * abs(zw), (zg, zw)


def test_the_oracles_drive_zero_volts_at_one():
    for engine in ("nec2c", "nec42", "nec5"):
        for zero in ZERO:
            assert aip_rows(_oracle(engine, zero)) == aip_rows(
                _oracle(engine, CONTROL[zero])
            ), (engine, zero)
        first = aip_rows(_oracle(engine, "two_sources"))
        assert first[0][0:2] == [1.0, 0.0] and first[1][0:2] == [1.5, 0.5]


@pytest.mark.parametrize("zero", ZERO)
@pytest.mark.parametrize("slot", SLOTS)
def test_a_zero_volt_source_prints_the_oracles_rows(slot, zero, monkeypatch):
    # momwire#2407: feed_break is opt-in (Steve, 12-22); this pins
    # EX 0 against nec2c / NEC-4.2 (same mesh) on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    render_slot, engine = SLOTS[slot]
    rows = aip_rows(render_slot(zero))
    assert all(r[0:2] != [0.0, 0.0] for r in rows)
    _close(rows, aip_rows(_oracle(engine, zero)), Z_REL[engine])


@pytest.mark.parametrize("zero", ZERO)
@pytest.mark.parametrize("slot", SLOTS)
def test_a_zero_volt_source_prints_its_control_decks_rows(slot, zero):
    render_slot, _engine = SLOTS[slot]
    assert aip_rows(render_slot(zero)) == aip_rows(render_slot(CONTROL[zero]))


def test_the_two_source_deck_applies_both():
    for slot, (render_slot, _e) in SLOTS.items():
        rows = aip_rows(render_slot("two_sources"))
        assert [r[0:2] for r in rows] == [[1.0, 0.0], [1.5, 0.5]], slot
        # the driving source is not the lone one: its row is the oracle's
        assert abs(complex(rows[1][2], rows[1][3])) > 0


def test_the_rule_is_one_function_for_ex0_only():
    zero = parse_card("EX 0 1 6 0 0 0")
    assert ex0_volts(zero) == 1 + 0j
    assert ex0_volts(parse_card("EX 0 1 6 0 0 0.5")) == 0.5j
    assert ex0_volts(parse_card("EX 0 1 6 0 2 0")) == 2 + 0j


def test_an_ex6_current_is_not_read_as_one_volt():
    # the NEC-4.2 slot's EX 6 keeps the card's amperes (a zero one is refused
    # by the dialect, not turned into one)
    deck = _deck("single_one").replace("EX 0 1 6 0 1 0", "EX 6 1 6 0 0 0")
    out = render(deck, basis="bs2", dialect="nec4")
    assert "zero" in out and "open circuit" in out


# --- the C++ twins print Python's bytes ----------------------------------------


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def acc():
    from momwire import _accel

    if _accel.acc is None or not hasattr(_accel.acc, "nec4_render_printout"):
        pytest.skip("no compiled accelerator with the NEC-4.2 printout writer")
    return _accel.acc


def _paths() -> list[Path]:
    return [DECKS / f"{n}.nec" for n in ZERO]


@pytest.mark.parametrize("basis", ("bs2", "sinusoidal"))
def test_the_cxx_printout_core_prints_the_same(basis, acc):
    nc = _load(
        "core_split_nec4_printout_compare_2412",
        ROOT / "scripts" / "core_split" / "nec4_printout_compare.py",
    )
    counts, mismatches = nc.compare(_paths(), basis)
    assert not mismatches, mismatches[:2]
    assert counts["printout"] == len(ZERO), counts


@pytest.mark.parametrize("basis", ("bs2", "sinusoidal"))
def test_the_cxx_run_half_prints_the_same(basis, acc, monkeypatch):
    rc = _load(
        "core_split_nec4_run_compare_2412",
        ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
    )
    try:
        rc.blas_addresses(basis)
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")
    from threadpoolctl import threadpool_limits

    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    with threadpool_limits(limits=1):
        counts, mismatches = rc.compare(_paths(), basis=basis)
    assert not mismatches, mismatches[:2]
    assert counts["py_raised"] == 0, counts
    assert counts["printed"] == len(ZERO), counts
