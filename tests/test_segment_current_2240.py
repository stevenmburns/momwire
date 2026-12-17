"""Where the NEC-2 and NEC-4.2 slots read a segment's current (momwire#2240,
#2241), and a beverage station deck's phantom wire (momwire#2241).

nec2c and licensed NEC-4.2 print each segment's current at its CENTRE, where
a gap feed sits: a fed segment's row is the ANTENNA INPUT PARAMETERS current,
and an undriven port's row is the cross admittance superposition reads
(``tests/fixtures/segment_current_2240/README.txt``).  The two slots printed
the mean of the element's two end-knot currents instead, which is not the
centre value: on the invented 21-segment dipole the fed row read 0.5 % from
the input current on the NEC-2 slot (#2240), an end segment 4 % from nec2c,
and the undriven port's row, which antennaknobs reads a multi-port Y from,
missed superposition by 2.2e-3 to 2.4e-3 of the input current on both
slots. That is #2241's ``lumped_coupled_pair``: antennaknobs' route on the
NEC-4.2 launcher read 1.20e-3 from the deck's own answer, 2.6e-5 now.

NEC-5 prints its fed row apart from its input current itself, and its slot
already follows it; nothing here moves it.
"""

from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import pytest
from _launcher_parity import assert_nec2c_parity, needs_nec2c

from momwire.dropin.nec2c import _portal
from momwire.dropin.nec2c._portal import engine_scope
from momwire.dropin.nec5._nec4 import render as render42

FIX = Path(__file__).resolve().parent / "fixtures" / "segment_current_2240"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
# The port segments of the pair decks: wire 1's segment 11, wire 2's (global 32).
PORTS = (11, 32)
# Five printed figures on the NEC-2 rows, rounding on both sides of a sum.
PRINTED = 2e-4


def deck(name: str) -> Path:
    return FIX / f"{name}.nec"


def oracle(engine: str, name: str) -> list[str]:
    return (FIX / f"{engine}_{name}.out").read_text().splitlines()


def _nec2(prog: str):
    def run(name: str, tmp_path: Path) -> list[str]:
        out = tmp_path / f"{prog}-{name}.out"
        with engine_scope():
            code = _portal.main(
                [str(deck(name)), str(out)],
                stdin=io.StringIO(""),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                prog=prog,
            )
        assert code == 0
        return out.read_text(encoding="latin-1").splitlines()

    return run


def _nec42(basis: str):
    def run(name: str, _tmp_path: Path) -> list[str]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return render42(deck(name).read_text(), basis=basis).splitlines()

    return run


SLOTS = {
    "nec2c-bs2": _nec2("momwire-nec2c-bs2"),
    "nec2c-sinusoidal": _nec2("momwire-nec2c-sinusoidal"),
    "nec42-bs2": _nec42("bs2"),
    "nec42-sinusoidal": _nec42("sinusoidal"),
}
# The slots whose basis is NEC's own (sinusoidal), held to the references'
# whole currents table; bs2 is held to its own input current and to
# superposition, which need no reference.
SINUSOIDAL = {"nec2c-sinusoidal": "N2", "nec42-sinusoidal": "N42"}


def input_currents(lines: list[str]) -> dict[int, complex]:
    """Global segment -> the ANTENNA INPUT PARAMETERS current."""
    at = next(i for i, s in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in s)
    out = {}
    for s in lines[at + 1 :]:
        v = _NUM.findall(s)
        if len(v) >= 6:
            out[int(s.split()[1])] = complex(float(v[2]), float(v[3]))
        elif out and not s.strip():
            break
    return out


def currents(lines: list[str]) -> dict[int, complex]:
    """Global segment -> the CURRENTS AND LOCATION row's current."""
    at = next(
        i
        for i, s in enumerate(lines)
        if "CURRENTS AND LOCATION" in s or "Wire Currents" in s
    )
    out = {}
    for s in lines[at + 1 :]:
        v = s.split()
        if len(v) == 10 and v[0].isdigit() and v[1].isdigit():
            out[int(v[0])] = complex(float(v[6]), float(v[7]))
        elif out and not s.strip():
            break
    return out


def rel(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b)


def superposition_gaps(run) -> list[float]:
    """Per port, |both fed - (own run's input current + the other run's
    currents row there)|, over the own input current (the two terms nearly
    cancel at the second port, so |both fed| would scale the printed
    rounding up 6x)."""
    both = input_currents(run("pair_12"))
    runs = {PORTS[0]: run("pair_1"), PORTS[1]: run("pair_2")}
    gaps = []
    for port, other in zip(PORTS, PORTS[::-1], strict=True):
        own = input_currents(runs[port])[port]
        gaps.append(abs(own + currents(runs[other])[port] - both[port]) / abs(own))
    return gaps


# -- the references' own evidence ------------------------------------------


@pytest.mark.parametrize("engine", ["N2", "N42"])
def test_the_references_print_a_fed_segment_at_its_input_current(engine):
    lines = oracle(engine, "dip")
    assert rel(currents(lines)[11], input_currents(lines)[11]) <= 1e-4


def test_nec5_prints_its_fed_segment_apart_from_its_input_current():
    """Why the NEC-5 slot is not touched: its reference's fed row is not
    its input current (1.37175E-02 + j2.54409E-03 against 1.3717E-02 +
    j2.6435E-03)."""
    lines = oracle("N5", "dip")
    assert rel(currents(lines)[11], input_currents(lines)[11]) > 5e-3


@pytest.mark.parametrize("engine", ["N2", "N42", "N5"])
def test_the_references_print_the_cross_admittance_on_an_undriven_port(engine):
    gaps = superposition_gaps(lambda name: oracle(engine, name))
    assert max(gaps) <= PRINTED, gaps


# -- ours -------------------------------------------------------------------


@pytest.mark.parametrize("slot", list(SLOTS))
def test_ours_prints_a_fed_segment_at_its_input_current(slot, tmp_path):
    """#2240's headline: the NEC-2 slot's bs2 row 11 was 1.3915E-02 +
    j1.1859E-03 under an input current of 1.3951E-02 + j1.2470E-03. (The
    NEC-4.2 slot has printed a port's own gap current on its row since
    before #2240; it is held here so the two slots stay one convention.)"""
    lines = SLOTS[slot]("dip", tmp_path)
    assert rel(currents(lines)[11], input_currents(lines)[11]) <= 1e-4


@pytest.mark.parametrize("slot", list(SLOTS))
def test_ours_prints_the_cross_admittance_on_an_undriven_port(slot, tmp_path):
    """#2241: the undriven port's row is what a multi-port Y is read from.
    Read as the knot mean it missed superposition by 2.2e-3 to 2.4e-3 on
    every slot."""
    gaps = superposition_gaps(lambda name: SLOTS[slot](name, tmp_path))
    assert max(gaps) <= PRINTED, gaps


@pytest.mark.parametrize("slot", list(SINUSOIDAL))
@pytest.mark.parametrize("name", ["dip", "pair_1"])
def test_ours_tracks_the_references_currents_table(slot, name, tmp_path):
    """Every row of the sinusoidal slots against the reference on the same
    basis: within 1 % of the row (the worst, an end segment, is 4.9e-3 on
    the NEC-4.2 slot). The knot mean put the end segments 4.0 % to 4.6 %
    low (nec2c's row 1 1.2468E-03, the knot mean 1.1936E-03)."""
    theirs = currents(oracle(SINUSOIDAL[slot], name))
    ours = currents(SLOTS[slot](name, tmp_path))
    assert ours.keys() == theirs.keys()
    worst = max(rel(ours[k], theirs[k]) for k in theirs)
    assert worst <= 1e-2, worst


@needs_nec2c
@pytest.mark.parametrize("name", ["dip", "pair_1", "pair_2", "pair_12"])
def test_the_nec2c_executable_answers_as_the_launcher(name, tmp_path):
    assert_nec2c_parity(deck(name), tmp_path)


# -- #2241: a phantom wire of another radius in a crossing deck ---------------


def _row(lines: list[str]) -> str:
    at = next(i for i, s in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in s)
    return next(s for s in lines[at + 1 :] if len(_NUM.findall(s)) >= 6)


def test_the_reference_reads_the_phantoms_radius_as_nothing():
    assert _row(oracle("N42", "bev_phantom")) == _row(oracle("N42", "bev_phantom_same"))


@pytest.mark.slow
def test_a_pinned_phantom_of_another_radius_is_served_and_moves_nothing(tmp_path):
    """#2241's beverage: two crossing nodes (the rods), and a phantom wire
    whose radius is neither side's. Served since momwire#2209 (several
    crossing nodes take the node members' radius when they agree), and the
    phantom's radius moves no printed digit, as on the licensed NEC-4.2."""
    run = SLOTS["nec42-bs2"]
    other, same = run("bev_phantom", tmp_path), run("bev_phantom_same", tmp_path)
    assert not any("NEC ERROR" in s for s in other), [
        s for s in other if "NEC ERROR" in s
    ]
    assert _row(other) == _row(same)
