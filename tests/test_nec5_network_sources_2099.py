"""Sources at network ends and across one cut, as licensed NEC-5 serves them.

Four shapes the NEC-5 seams refused until momwire#2095-#2098 (umbrella
#2099), each now served and gated on invented decks with licensed NEC-5's
printout beside them (tests/fixtures/nec5_network_sources_2099/, README
there):

* **#2095, a repeated EX 0 at a TL/NT end.** The network's end is held at the
  FIRST card's volts; the later cards are generators in series inside the
  wire's gap, so the structure is driven by the sum; every card's row prints
  the one current, antenna plus network. The connection row prints the first
  card's volts and the structure's current.
* **#2096, an EX 0 on each side of one cut.** Generators in series across
  the one port: a row per card under its own address, each the current of
  one card carrying the summed volts.
* **#2097, EZNEC's 1e-10 V load probe at a loaded TL/NT end beside an EX 4.**
  The probe holds the network's end at nearly zero volts with the LD in
  series in the wire, which moves the drive rows by ohms.
* **#2098, the connection-point table.** Points whose address carries an
  EX 0 print after the rest, each group in card order; with an EX 0 at every
  point there is no table.
* **#2274, the power budget.** An EX 0 at a network connection point is HELD
  there rather than counted as feeding the structure, and so is an EX 4
  whose nearest EX 0 card above it is held. NETWORK LOSS is the held rows'
  watts less what the connection points deliver, and RADIATED is INPUT less
  both losses, negative when the held rows outweigh the structure's share.

razor2p is NEC-5's formulation twin and is held to the rows at 1e-3, the
tolerance tests/test_nec5_series_ex_one_gap.py holds the off-network repeat
to. bs2 is a different basis; it is held to the shape of every table and to
the identities the readings imply, which are exact up to round-off.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve
from momwire.dropin.nec5._shell import render

FIXTURES = Path(__file__).parent / "fixtures" / "nec5_network_sources_2099"
TWIN = "razor2p"
BASES = (TWIN, "bs2")
TWIN_TOLERANCE = 1e-3

SERVED = sorted(p.stem for p in FIXTURES.glob("*.nec"))
INPUT = "ANTENNA INPUT PARAMETERS"
CONNECTION = "STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS"


def deck(name: str) -> str:
    return (FIXTURES / f"{name}.nec").read_text()


def oracle(name: str) -> list[str]:
    return (FIXTURES / f"{name}.out").read_text(encoding="latin-1").splitlines()


def _table(lines: list[str], title: str) -> list[str]:
    for i, line in enumerate(lines):
        if title in line:
            rows = []
            for row in lines[i + 4 :]:
                if not row.strip():
                    break
                rows.append(row)
            return rows
    return []


def _currents(lines: list[str]) -> list[complex]:
    out: list[complex] = []
    start = next(i for i, line in enumerate(lines) if "Wire Currents" in line)
    for line in lines[start + 1 :]:
        fields = line.split()
        if len(fields) == 10 and fields[0].isdigit():
            out.append(complex(float(fields[6]), float(fields[7])))
        elif out:
            break
    return out


def _complex(row: str, k: int) -> complex:
    cells = [float(x) for x in row[12:].split()]
    return complex(cells[2 * k], cells[2 * k + 1])


def _rel(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b)


def _refusal(text: str, basis: str) -> str:
    printout = render(text, basis=basis)
    assert " ***** NEC ERROR - " in printout, "this deck was SERVED"
    return printout.rsplit(" ***** NEC ERROR - ", 1)[1].strip()


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("name", SERVED)
def test_every_deck_is_served_with_the_oracles_tables(name, basis):
    """Both excitation tables: the same rows, in the same order, under the
    same TAG / SEG. / end digit, each with the oracle's printed volts where
    the volts are a card's own; no table where the oracle prints none."""
    ours = render(deck(name), basis=basis).splitlines()
    assert not any("NEC ERROR" in line for line in ours)
    for title in (INPUT, CONNECTION):
        mine, theirs = _table(ours, title), _table(oracle(name), title)
        assert [r[:12] for r in mine] == [r[:12] for r in theirs], title
    kinds = [source.kind for source in parse_nec5(deck(name)).sources]
    rows = zip(_table(ours, INPUT), _table(oracle(name), INPUT), kinds, strict=True)
    for a, b, kind in rows:
        # the quantity each card SET prints as written: an EX 0's volts, an
        # EX 4's current
        cells = slice(12, 36) if kind == 0 else slice(36, 60)
        assert a[cells] == b[cells]


@pytest.mark.parametrize("name", SERVED)
def test_razor_2p_lands_on_the_licensed_rows(name):
    ours = render(deck(name), basis=TWIN).splitlines()
    for title in (INPUT, CONNECTION):
        for a, b in zip(_table(ours, title), _table(oracle(name), title), strict=True):
            for k in range(3):  # V, I, Z
                assert _rel(_complex(a, k), _complex(b, k)) < TWIN_TOLERANCE, (a, b)
    mine, theirs = _currents(ours), _currents(oracle(name))
    scale = max(abs(c) for c in theirs)
    assert max(abs(a - b) for a, b in zip(mine, theirs, strict=True)) < (
        TWIN_TOLERANCE * scale
    )


SERIES = Path(__file__).parent / "fixtures" / "nec5_series_ex"
SERIES_AT_NETWORK = ("network_one_card", "network_two_halves", "nt_two_halves")
BUDGET = ("INPUT POWER", "RADIATED POWER", "WIRE LOSS", "NETWORK LOSS", "EFFICIENCY")
# the seam's presence floor for the NETWORK LOSS line, relative to INPUT
# POWER (`_serve._NETWORK_LOSS_DUST`); NEC-5 prints its round-off crumbs
NETWORK_LOSS_DUST = 1e-9


def _budget(lines: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in lines:
        for label in BUDGET:
            if line.strip().startswith(label):
                out[label] = float(line.split("=")[1].split()[0])
    out.setdefault("NETWORK LOSS", 0.0)
    if out["NETWORK LOSS"] < NETWORK_LOSS_DUST * max(out["INPUT POWER"], 1.0):
        out["NETWORK LOSS"] = 0.0
    return out


@pytest.mark.parametrize(
    "path",
    [FIXTURES / f"{name}.nec" for name in SERVED]
    + [SERIES / f"{name}.nec" for name in SERIES_AT_NETWORK],
    ids=lambda path: path.stem,
)
def test_razor_2p_lands_on_the_licensed_budget(path):
    """#2274: every line of the budget, the negative radiated powers of
    `probe_loaded_tl_end` and `tl_end_probe_pair_ex4` included, each held to
    the twin's tolerance of the input power, and the NETWORK LOSS line present
    exactly where the oracle prints one above the dust."""
    ours = _budget(render(path.read_text(), basis=TWIN).splitlines())
    lines = path.with_suffix(".out").read_text(encoding="latin-1").splitlines()
    theirs = _budget(lines)
    scale = theirs["INPUT POWER"]
    for label in BUDGET[:4]:
        assert abs(ours[label] - theirs[label]) < TWIN_TOLERANCE * scale, label
    assert abs(ours["EFFICIENCY"] - theirs["EFFICIENCY"]) < 100 * TWIN_TOLERANCE
    assert (ours["NETWORK LOSS"] > 0) == (theirs["NETWORK LOSS"] > 0)


@pytest.mark.parametrize("basis", BASES)
def test_an_ex4_below_a_held_probe_is_held_too(basis):
    """#2274's card order, exact inside one basis. `probe_loaded_tl_end` cards
    a probe at a TL end above an off-network EX 4, and NEC-5 holds the EX 4
    with it: its whole row is NETWORK LOSS and the efficiency prints -25.60 %.
    `order_ex4_above_tl_end_probe` is the same deck with the two cards
    swapped, and there the EX 4 feeds the structure."""
    held = serve(parse_nec5(deck("probe_loaded_tl_end")), basis=basis)
    counted = serve(parse_nec5(deck("order_ex4_above_tl_end_probe")), basis=basis)
    kinds = [s.kind for s in parse_nec5(deck("probe_loaded_tl_end")).sources]
    ex4 = held.sources[kinds.index(4)]
    budget, other = held.power, counted.power
    assert other.input_power == pytest.approx(budget.input_power, rel=1e-9)
    assert other.network_loss is None
    assert budget.network_loss == pytest.approx(ex4.power, rel=1e-6)
    assert budget.radiated_power < 0
    assert budget.radiated_power == pytest.approx(
        budget.input_power - budget.wire_loss - budget.network_loss, rel=1e-9
    )
    assert other.radiated_power == pytest.approx(
        other.input_power - other.wire_loss, rel=1e-9
    )


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize(
    "name", ["tl_end_pair", "tl_end_three_cards", "nt_end_pair", "tl_end_pair_loaded"]
)
def test_a_repeat_at_a_network_end_holds_the_network_at_the_first_card(name, basis):
    """#2095's reading, inside one solve: every card at the site prints the
    one current; the connection row prints the FIRST card's volts; and the
    structure is driven by the sum - so the same site's structure current is
    what the SUMMED volts give with the network held at the first card's."""
    data = serve(parse_nec5(deck(name)), basis=basis)
    by_address: dict[tuple[int, int], list] = {}
    for row in data.sources:
        by_address.setdefault((row.tag, row.segment), []).append(row)
    ((key, rows),) = [(k, v) for k, v in by_address.items() if len(v) > 1]
    assert len({row.current for row in rows}) == 1
    (point,) = [p for p in data.network_excitation if (p.tag, p.segment) == key]
    assert point.voltage == rows[0].voltage


@pytest.mark.parametrize("basis", BASES)
def test_a_cut_pair_answers_as_one_card_carrying_the_sum(basis):
    """#2096: 1 V on one side of the cut and 0.4 + 0.25j V on the other drive
    the port exactly as one 1.4 + 0.25j V card does (round-off, not bytes:
    two V-set sites through `Y_eff·V` against one scaled probe)."""
    pair = serve(parse_nec5(deck("cut_pair")), basis=basis).sources
    (one,) = serve(parse_nec5(deck("cut_pair_one_card_sum")), basis=basis).sources
    assert [(r.tag, r.segment, r.end_index) for r in pair] == [(1, 9, 1), (2, 10, 2)]
    for row in pair:
        assert abs(row.current - one.current) <= 1e-12 * abs(one.current)
    # the oracle holds the same identity on its own print
    lic = _table(oracle("cut_pair"), INPUT)
    (lic_one,) = _table(oracle("cut_pair_one_card_sum"), INPUT)
    assert {row[36:60] for row in lic} == {lic_one[36:60]}


def test_the_probe_at_a_loaded_network_end_moves_the_drive_by_ohms():
    """#2097: the probe is not negligible at a connection point. The oracle's
    drive row moves by ohms against the same deck without the probe, and
    razor2p's moves with it."""
    text = deck("probe_loaded_tl_end")
    bare = text.replace("EX 0,1,7,0,1.E-10,0.\n", "")
    for basis in BASES:
        with_probe = serve(parse_nec5(text), basis=basis).sources[1]
        without = serve(parse_nec5(bare), basis=basis).sources[0]
        assert abs(with_probe.impedance - without.impedance) > 1.0
    (drive,) = [
        r
        for r in _table(oracle("probe_loaded_tl_end"), INPUT)
        if "1.0000E+00" in r[36:48]
    ]
    ours = serve(parse_nec5(text), basis=TWIN).sources[1]
    assert _rel(ours.impedance, _complex(drive, 2)) < TWIN_TOLERANCE


@pytest.mark.parametrize("basis", BASES)
def test_no_connection_table_when_every_point_carries_an_ex_0(basis):
    printout = render(deck("order_all_points_driven"), basis=basis)
    assert CONNECTION not in printout
    assert CONNECTION not in "\n".join(oracle("order_all_points_driven"))
    # the budget still charges the network: both points are in it
    assert "NEC ERROR" not in printout


CUT_HEAD = (
    "CM network sources: refused\nCE\n"
    "GW 1,9,0.,-4.6,9.,0.,0.,9.,.0015\nGW 2,9,0.,0.,9.,0.,4.6,9.,.0015\n"
    "GW 3,9,2.5,-4.6,9.,2.5,4.6,9.,.0015\nGE 0,-1\nFR 0,1,0,0,15.2\nGN -1\n"
)


@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize(
    ("cards", "words"),
    [
        (
            "EX 4,1,9,0,1.,0.\nEX 4,2,-1,0,.5,0.\n",
            "1,9 and 2,-1 are the two sides of ONE cut and an EX card drives "
            "each; the antenna presents a single port to both, and set "
            "voltages there are served as generators in series across it, as "
            "NEC-5 answers them - but an EX 4 among them makes the set "
            "currents one boundary condition written twice",
        ),
        (
            "EX 0,1,9,0,1.,0.\nEX 0,2,-1,0,.5,0.\nTL 2,-1,3,5,50.,3.,0.,0.,0.,0.\n",
            "1,9 and 2,-1 are the two sides of ONE cut and an EX card drives "
            "each; the antenna presents a single port to both, and set "
            "voltages there are served as generators in series across it, as "
            "NEC-5 answers them - but 2,-1 is also an end of the TL card "
            "between 2,-1 and 3,5, so it is a network CONNECTION POINT",
        ),
    ],
)
def test_the_cut_pairs_that_stay_refused_say_why(cards, words, basis):
    assert _refusal(CUT_HEAD + cards + "PQ 0\nXQ 0\nEN\n", basis).startswith(words)
