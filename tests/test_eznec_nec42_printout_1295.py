"""EZNEC's External NEC-4.2 slot, phase 2: the NEC-4.2 printout.

momwire#1295.  The oracle is the licensed NEC-4.2's own printout of each of
the seventeen captured decks and of nine probe decks written to show what
the captures do not (junctions, an FR sweep, RLC loads, NE, two runs, ...),
five more for the spherical ``NE 1`` grid (momwire#1352) and seventeen for
the range form of ``RP`` and for several ``RP``/``NE``/``NH`` cards in one
run (momwire#1463):
``tests/fixtures/eznec_nec42/printouts/``, README there for provenance,
used as black-box OUTPUT only.

Three kinds of gate, cheapest first:

* **round trip** (default lane, no solve): every licensed printout is read
  back into a :class:`~momwire.dropin.nec5._nec4_printout.Nec4Printout` by fixed
  columns and re-rendered; the result must be the licensed bytes, line 2 (the
  engine stamp) and the Sommerfeld-table cache lines aside.  A width, a blank
  run or a heading that is wrong anywhere is a failing test here.
* **served layout** (integration): each deck SOLVED and printed by this
  engine against the licensed printout — the same headings in the same order,
  the same number of lines, and line for line the same column structure
  (every literal character equal, every number in the same field and format).
* **one reader** (integration): a heading-keyed reader, written the way a
  consumer such as EZNEC must read a NEC printout, pulls the same set of
  fields out of both printouts.  The numbers themselves are REPORTED (``-s``
  prints the table), and held only to a loose sanity bar: momwire's bases are
  not NEC-4.2's, and the cross-engine gap is not a contract.
"""

from __future__ import annotations

import cmath
import math
import re
from pathlib import Path

import pytest

from momwire.deck._cards import parse_card
from momwire.dropin.nec5 import _nec4, _printout, _shell
from momwire.dropin.nec5._nec4_printout import (
    ArcRow,
    FarFieldGround,
    HelixRow,
    Nec4Printout,
    Nec4Report,
    MoveRow,
    Nec4Run,
    Preamble,
    ReflectRow,
    ScaleRow,
    SegmentRow,
    SegmentValueRow,
    WireRow,
    render_nec4_printout,
)
from momwire.dropin.nec5._printout import (
    GroundMedium,
    LineRow,
    LoadRow,
    NearFieldBlock,
    NearFieldRow,
    NetworkRow,
    PatternBlock,
    PatternRow,
    PortRow,
    PowerBudget,
)
from momwire.dropin.nec5._shell import render
from momwire.dropin.nec2c._portal import parse_deck

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "eznec_nec42"
PRINTOUTS = FIXTURES / "printouts"
PROBES_DIR = FIXTURES / "probes"
MULTI_DIR = FIXTURES / "multisource"
# The seventeen decks EZNEC wrote, and the probe decks written to show
# NEC-4.2's layout of what EZNEC's captures did not (README beside them).
CAPTURES = tuple(sorted(p.name[:4] for p in FIXTURES.glob("*.nec")))
PROBES = tuple(sorted(p.name.split("_")[0] for p in PROBES_DIR.glob("*.nec")))
# Two decks EZNEC's NEC-4.2 slot wrote with SEVERAL current sources, the
# phased drive (README there): the stock Cardioid and a 40 m four-square.
MULTI = tuple(sorted(p.name.split("_")[0] for p in MULTI_DIR.glob("*.nec")))
CASES = CAPTURES + PROBES + MULTI
BASIS = "bs2"


def deck_text(capture: str) -> str:
    (path,) = [
        *FIXTURES.glob(f"{capture}_*.nec"),
        *PROBES_DIR.glob(f"{capture}_*.nec"),
        *MULTI_DIR.glob(f"{capture}_*.nec"),
    ]
    return path.read_bytes().decode("latin-1")


def licensed(capture: str) -> str:
    (path,) = PRINTOUTS.glob(f"{capture}_*.out")
    return path.read_bytes().decode("latin-1").replace("\r\n", "\n")


# The Sommerfeld-table cache messages: the licensed engine reports that it
# found no table file and computed one.  This engine keeps no such file and
# prints no such lines (the NEC-5 seam's rule for its SOMMPD.NEX block), so
# each block leaves the reference together with the blank line it brings:
# the GN 2 block sits between the heading and the medium (0231), the GN 3
# block after the medium (0232, 0239), and a GN 3 run that found tables
# from the previous run says so above RUN TIME (0239).  The one exception is
# a GN 2 that NAMES its file, which no capture carries: the block's first line
# is kept for it (momwire#1317, gated below).
_CACHE_BLOCKS = (
    re.compile(
        r"\n\n GNDINO: [^\n]*\n WILL COMPUTE SOMMERFELD-GROUND TABLES\n"
        r"\n Time to generate Sommerfeld ground tables =[^\n]*\n"
    ),
    re.compile(r"\n\n GNDINO3: [^\n]*\n Will compute Sommerfeld-ground tables(?=\n)"),
    re.compile(r"\n GN3 tables written in previous run:[^\n]*\n(?=\n RUN TIME)"),
)


# The same blocks under a GN card that NAMES its table file (SimNEC's
# ``NOFILE``, p16-p31): the line saying the file was not read is the deck's
# own request and this engine prints it, in the licensed engine's place
# (momwire#1317 for GN 2, momwire#1463 for GN 3), so only the lines about the
# table it then computes leave the reference.
_NAMED_CACHE_BLOCKS = (
    (
        re.compile(
            r"(\n\n GNDINO: [^\n]*\n) WILL COMPUTE SOMMERFELD-GROUND TABLES\n"
            r"\n Time to generate Sommerfeld ground tables =[^\n]*\n"
        ),
        r"\1",
    ),
    (
        re.compile(
            r"(\n\n GNDINO3: [^\n]*)\n Will compute Sommerfeld-ground tables(?=\n)"
        ),
        r"\1",
    ),
)


def names_a_table_file(deck: str) -> bool:
    cards = (parse_card(line) for line in deck.splitlines())
    return any(
        c is not None and c.mnemonic == "GN" and c.trailer is not None for c in cards
    )


def reference(capture: str) -> str:
    text = licensed(capture)
    if names_a_table_file(deck_text(capture)):
        for block, kept in _NAMED_CACHE_BLOCKS:
            text = block.sub(kept, text)
        return text
    for block in _CACHE_BLOCKS:
        text = block.sub("", text)
    return text


def _unstamped(text: str) -> list[str]:
    """Lines, line 2 blanked: the licensed engine's is empty, ours carries
    this engine's stamp, and every byte gate masks it by position."""
    lines = text.split("\n")
    assert lines[0] == "1"
    lines[1] = ""
    return lines


def test_the_fixtures_pair_each_deck_with_its_printout():
    """One printout per deck, and each echoes its own deck's comment block —
    the stamp EZNEC checks a printout's age by."""
    assert len(CAPTURES) == 17 and len(PROBES) == 97 and MULTI == ("m1", "m2")
    assert sorted(p.name.split("_")[0] for p in PRINTOUTS.glob("*.out")) == sorted(
        CASES
    )
    for capture in CASES:
        box = _printout._comment_box(deck_text(capture))
        lines = licensed(capture).split("\n")
        start = lines.index(box[0])
        assert lines[start : start + len(box)] == box, capture
        assert "NUMERICAL ELECTROMAGNETICS CODE (NEC-4.2)" in lines[6], capture


def test_the_cache_blocks_leave_only_their_own_lines():
    for capture in ("0231", "0232", "0239", "p7", "p9", "p13", "p14", "p15"):
        raw, clean = licensed(capture), reference(capture)
        assert "GNDINO" in raw and "GNDINO" not in clean
        assert "ommerfeld-ground tables" not in clean
        assert (
            len(raw.split("\n")) - len(clean.split("\n"))
            == {
                "0231": 6,
                "0232": 3,
                "0239": 5,
                "p7": 6,
                "p9": 6,
                "p13": 5,
                "p14": 5,
                "p15": 6,
            }[capture]
        )


def test_a_named_table_file_keeps_its_line_in_the_reference():
    """p16 (GN 3) and p30 (GN 2) name SimNEC's ``NOFILE``: the reference
    keeps the one line saying so and loses the table lines after it."""
    for capture, line, dropped in (
        ("p16", " GNDINO3: Unable to open file " + "NOFILE".ljust(40), 1),
        ("p30", " GNDINO: UNABLE TO OPEN FILE " + "NOFILE".ljust(40), 3),
    ):
        raw, clean = licensed(capture).split("\n"), reference(capture).split("\n")
        assert raw.count(line) == 1 and clean.count(line) == 1, capture
        assert len(raw) - len(clean) == dropped, capture
        assert not any("ommerfeld-ground tables" in ln.lower() for ln in clean)
        assert not any("SOMMERFELD-GROUND TABLES" in ln for ln in clean)


# ==========================================================================
# reading a printout back, by fixed columns
# ==========================================================================


def _cells(line: str, edges: tuple[int, ...]) -> list[str]:
    starts = (0, *edges[:-1])
    return [line[a:b] for a, b in zip(starts, edges, strict=True)]


def _section(lines: list[str], heading: str) -> int:
    return next(i for i, ln in enumerate(lines) if ln.strip() == heading)


def _rows_after(lines: list[str], start: int) -> list[str]:
    """The non-blank lines from ``start`` to the next blank."""
    out = []
    for line in lines[start:]:
        if not line.strip():
            break
        out.append(line)
    return out


_WIRE_EDGES = (6, 17, 28, 39, 51, 62, 73, 84, 91, 100, 106, 114)
_SEGMENT_EDGES = (6, 16, 26, 36, 46, 57, 67, 77, 83, 88, 93, 100)
_PORT_EDGES = (6, 12, *range(24, 121, 12))
_VALUE_EDGES = (6, 7, 11, 20, 29, 38, 47, 60, 72, 84, 93)
_NETWORK_EDGES = (9, 15, 21, 27, *range(42, 113, 14))
_PATTERN_EDGES = (8, 17, 28, 36, 44, 55, 64, 66, 72, 87, 96, 111, 120)


def _port_rows(lines: list[str], heading: str) -> tuple[PortRow, ...]:
    start = _section(lines, heading)
    rows = []
    for line in _rows_after(lines, start + 4):
        tag, seg, *v = _cells(line, _PORT_EDGES)
        v = [float(x) for x in v]
        rows.append(
            PortRow(
                int(tag),
                int(seg),
                0,
                complex(v[0], v[1]),
                complex(v[2], v[3]),
                complex(v[4], v[5]),
                complex(v[6], v[7]),
                v[8],
            )
        )
    return tuple(rows)


def _value_rows(lines: list[str], start: int) -> tuple[SegmentValueRow, ...]:
    rows = []
    for line in _rows_after(lines, start):
        number, flag, tag, x, y, z, length, re_, im, mag, ph = _cells(
            line, _VALUE_EDGES
        )
        rows.append(
            SegmentValueRow(
                int(number),
                int(tag),
                (float(x), float(y), float(z)),
                float(length),
                float(re_),
                float(im),
                float(mag),
                float(ph),
                flag == "E",
            )
        )
    return tuple(rows)


def _load_rows(lines: list[str]) -> tuple[LoadRow, ...]:
    start = _section(lines, "- - - STRUCTURE IMPEDANCE LOADING - - -")
    rows = []
    for line in lines[start + 2 :]:
        if "MATRIX TIMING" in line:
            break
        if not line.strip() or "LOCATION" in line or "ITAG" in line:
            continue
        if "NOT LOADED" in line:
            break
        tag, first, last = (
            int(c) if c.strip() else 0 for c in _cells(line, (8, 13, 18))
        )
        kind = line[100:].strip()
        if kind in ("SERIES", "PARALLEL"):
            r, ind, c = (line[a:b].strip() for a, b in ((23, 34), (36, 47), (49, 60)))
            rows.append(
                LoadRow(
                    tag,
                    first,
                    last,
                    resistance=float(r) if r else None,
                    inductance=float(ind) if ind else None,
                    capacitance=float(c) if c else None,
                    kind=kind,
                )
            )
            continue
        if line.rstrip().endswith("WIRE"):
            rows.append(
                LoadRow(tag, first, last, conductivity=float(line[88:99]), kind="WIRE")
            )
            continue
        reactance = line[75:86].strip()
        rows.append(
            LoadRow(
                tag,
                first,
                last,
                resistance=float(line[62:73]),
                reactance=float(reactance) if reactance else None,
            )
        )
    return tuple(rows)


def _networks(lines: list[str]) -> tuple[NetworkRow | LineRow, ...]:
    try:
        start = _section(lines, "- - - NETWORK DATA - - -")
    except StopIteration:
        return ()
    end = _section(
        lines, "- - - STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS - - -"
    )
    rows: list[NetworkRow | LineRow] = []
    for line in lines[start + 1 : end]:
        if not line.strip() or not line.strip()[0].isdigit():
            continue
        cells = _cells(line.ljust(112), _NETWORK_EDGES)
        ends = [int(c) for c in cells[:4]]
        v = [float(c) for c in cells[4:]]
        tail = line[112:].strip()
        if tail:
            rows.append(
                LineRow(
                    *ends,
                    z0=v[0],
                    length_m=v[1],
                    shunt_a=complex(v[2], v[3]),
                    shunt_b=complex(v[4], v[5]),
                    crossed=tail == "CROSSED",
                )
            )
        else:
            rows.append(
                NetworkRow(
                    *ends, complex(v[0], v[1]), complex(v[2], v[3]), complex(v[4], v[5])
                )
            )
    return tuple(rows)


def _fortran_float(cell: str) -> float:
    """A ``1PE`` cell, with or without its ``E``: Fortran drops the letter
    for a three-digit exponent (``2.23389-107``)."""
    return float(re.sub(r"(?<=\d)([-+]\d{3})$", r"E\1", cell.strip()))


def _pattern(lines: list[str]) -> tuple[PatternBlock, ...]:
    try:
        start = _section(lines, "- - - RADIATION PATTERNS - - -")
    except StopIteration:
        return ()
    # The range form (momwire#1463): two heading lines more, a third over a
    # Sommerfeld ground, and the rows three or four lines further down.
    ranged = {}
    first = start + 5
    if "RANGE=" in lines[start + 1]:
        ranged = {
            "range_m": _number_after(lines[start + 1], "RANGE="),
            "range_phase_deg": _number_after(lines[start + 2], "AT PHASE"),
        }
        first = start + 8
        if "LOWER MEDIUM" in lines[start + 4]:
            cell = lines[start + 4].split("EXP(-JKR)/R=")[1]
            ranged["lower_range_mag"] = _fortran_float(cell[:12])
            ranged["lower_range_phase_deg"] = float(
                cell.split("AT PHASE")[1].split()[0]
            )
            first = start + 9
    # XNDA's D digit (1010, 1011; momwire#1592): the gains column heading
    # names DIRECTIVE gains.
    if any("- DIRECTIVE GAINS -" in ln for ln in lines[start:first]):
        ranged["directive"] = True
    rows = []
    for line in _rows_after(lines, first):
        c = _cells(line, _PATTERN_EDGES)
        rows.append(
            PatternRow(
                float(c[0]),
                float(c[1]),
                float(c[2]),
                float(c[3]),
                float(c[4]),
                float(c[5]),
                float(c[6]),
                c[8].strip(),
                float(c[9]),
                float(c[10]),
                float(c[11]),
                float(c[12]),
            )
        )
    trailer = {}
    after = first + len(rows)
    if "AVERAGE POWER GAIN" in lines[after + 2]:
        nums = re.findall(r"[-+]?\d+\.\d+(?:E[-+]\d+)?", lines[after + 2])
        trailer = {
            "average_power_gain": float(nums[0]),
            "solid_angle_pi": float(nums[1]),
            "power_radiated_4pi": float(
                re.findall(r"\d\.\d+E[-+]\d+", lines[after + 4])[0]
            ),
        }
    return (PatternBlock(rows=tuple(rows), **trailer, **ranged),)


def _number_after(line: str, label: str) -> float:
    return float(line.split(label, 1)[1].split()[0])


def _near_fields(lines: list[str]) -> tuple[NearFieldBlock, ...]:
    blocks = []
    for at, heading in enumerate(lines):
        if "- - - NEAR " not in heading:
            continue
        rows = []
        for line in _rows_after(lines, at + 5):
            c = _cells(line, (14, 26, 38, 53, 62, 76, 85, 99, 108))
            rows.append(
                NearFieldRow(
                    point=(float(c[0]), float(c[1]), float(c[2])),
                    magnitudes=(float(c[3]), float(c[5]), float(c[7])),
                    phases_deg=(float(c[4]), float(c[6]), float(c[8])),
                )
            )
        blocks.append(NearFieldBlock(tuple(rows), magnetic="MAGNETIC" in heading))
    return tuple(blocks)


_ECHO = " ***** INPUT LINE"


def _parse_run(lines: list[str], echo_through: int | None) -> Nec4Run:
    """One run's region of a printout: its sections found by heading."""
    preamble = None
    if any("- - - - - - FREQUENCY - - - - - -" in ln for ln in lines):
        frequency = next(ln for ln in lines if "FREQUENCY=" in ln)
        wavelength = next(ln for ln in lines if "WAVELENGTH=" in ln)
        env_at = _section(lines, "- - - ANTENNA ENVIRONMENT - - -")
        # A named table file's line (GN 2: above the medium; GN 3: below it)
        # is the only cache line a reference keeps.
        named = [ln for ln in lines if ln.startswith(" GNDINO")]
        ground_file = named[0][29:].strip() if named else None
        if named and named[0].startswith(" GNDINO:"):
            env_at += 3
        environment = lines[env_at + 2].strip()
        ground = None
        if environment.startswith("FINITE"):
            eps = _number_after(lines[env_at + 3], "CONST.=")
            sigma = _number_after(lines[env_at + 4], "CONDUCTIVITY=")
            cell = lines[env_at + 5].split("CONSTANT=")[1]
            ground = GroundMedium(
                eps, sigma, complex(float(cell[:12]), float(cell[12:24]))
            )
        fill = next(ln for ln in lines if "FILL=" in ln)
        preamble = Preamble(
            frequency_mhz=_number_after(frequency, "FREQUENCY="),
            wavelength_m=_number_after(wavelength, "WAVELENGTH="),
            environment=environment,
            ground=ground,
            loads=_load_rows(lines),
            fill_seconds=_number_after(fill, "FILL="),
            factor_seconds=_number_after(fill, "FACTOR="),
            ground_file=ground_file,
        )
    excitation_heading = (
        "- - - STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS - - -"
    )
    has_excitation = any(ln.strip() == excitation_heading for ln in lines)
    try:
        charges = _value_rows(
            lines, _section(lines, "- - - CHARGE DENSITIES - - -") + 7
        )
    except StopIteration:
        charges = None
    # PT -1 in force prints no CURRENTS AND LOCATION section (p86-p90,
    # momwire#1650).
    try:
        currents = _value_rows(
            lines, _section(lines, "- - - CURRENTS AND LOCATION - - -") + 6
        )
    except StopIteration:
        currents = None
    power_at = _section(lines, "- - - POWER BUDGET - - -")
    budget = {}
    for line in _rows_after(lines, power_at + 2):
        label, value = line.split("=")
        budget[label.strip()] = float(value.split()[0])
    return Nec4Run(
        echo_through=echo_through,
        preamble=preamble,
        networks=_networks(lines),
        network_excitation=(
            _port_rows(lines, excitation_heading) if has_excitation else ()
        ),
        sources=_port_rows(lines, "- - - ANTENNA INPUT PARAMETERS - - -"),
        currents=currents,
        charges=charges,
        power=PowerBudget(
            budget["INPUT POWER"],
            budget["RADIATED POWER"],
            budget["WIRE LOSS"],
            budget["EFFICIENCY"],
            budget.get("NETWORK LOSS"),
        ),
        near_fields=_near_fields(lines),
        far_field_ground=_far_ground(lines),
        patterns=_pattern(lines),
    )


def _far_ground(lines: list[str]) -> FarFieldGround | None:
    try:
        ff_at = _section(lines, "- - - FAR FIELD GROUND PARAMETERS - - -")
    except StopIteration:
        return None
    return FarFieldGround(
        lines[ff_at + 3].strip(),
        _number_after(lines[ff_at + 4], "DISTANCE="),
        _number_after(lines[ff_at + 5], "HEIGHT="),
        _number_after(lines[ff_at + 7], "CONST.="),
        _number_after(lines[ff_at + 8], "CONDUCTIVITY="),
    )


_FREQUENCY_HEADING = "- - - - - - FREQUENCY - - - - - -"
_INPUT_HEADING = "- - - ANTENNA INPUT PARAMETERS - - -"
# The headings that make a region of the printout an answer: a run's, or a
# further table's (momwire#1463).
_ANSWER_HEADINGS = (
    _FREQUENCY_HEADING,
    _INPUT_HEADING,
    "- - - NEAR ",
    "- - - FAR FIELD GROUND PARAMETERS - - -",
    "- - - RADIATION PATTERNS - - -",
)


def parse_printout(deck: str, text: str) -> Nec4Printout:
    """A licensed NEC-4.2 printout read back into the dataclass it would be
    rendered from: every number by its column, nothing recomputed.

    A region starts at the first card echo after a table, or at a FREQUENCY
    heading after an input-parameters table (a sweep's next frequency).  One
    holding an ANTENNA INPUT PARAMETERS table is a run; one holding only a
    near-field or pattern table is a further table of the run before it
    (momwire#1463); one holding neither is an idle ``XQ``'s echo, which the
    renderer places from the deck.
    """
    lines = text.split("\n")
    gm_cards = iter(
        c for c in parse_deck(deck, dialect="nec4").geometry if c.mnemonic == "GM"
    )
    wires_at = next(i for i, ln in enumerate(lines) if ln.startswith("  NO.        X1"))
    wires = []
    table = _rows_after(lines, wires_at + 1)
    for k, line in enumerate(table):
        # A GS or GM card's lines among the wire rows (p38-p43, momwire#1592).
        if line.startswith("      STRUCTURE SCALED BY FACTOR"):
            wires.append(ScaleRow(float(line.split()[-1])))
            continue
        # A GX card's line (p54-p85, momwire#1651): the three axis columns.
        if line.startswith("      STRUCTURE REFLECTED ALONG THE AXES "):
            axes = line[len("      STRUCTURE REFLECTED ALONG THE AXES ") :][:5]
            wires.append(
                ReflectRow(
                    (axes[0] == "X", axes[2] == "Y", axes[4] == "Z"),
                    int(line.split()[-1]),
                )
            )
            continue
        if line.startswith("      THE STRUCTURE HAS BEEN MOVED"):
            # By column: a value that fills its ten characters runs into its
            # neighbour, and one too wide prints as asterisks (p97, Dan
            # AC6LA's deck, momwire#1694); that one is the GM card's own.
            row, card = table[k + 1], next(gm_cards)
            cells = [row[4 + 5 * j : 9 + 5 * j] for j in range(2)]
            reals = [row[14 + 10 * j : 24 + 10 * j] for j in range(6)]
            tail = [row[74 + 5 * j : 79 + 5 * j] for j in range(4)]
            r = [
                card.f(2 + j) if set(x.strip()) == {"*"} else float(x)
                for j, x in enumerate(reals)
            ]
            wires.append(
                MoveRow(
                    int(cells[0]),
                    int(cells[1]),
                    (r[0], r[1], r[2]),
                    (r[3], r[4], r[5]),
                    int(tail[0]),
                    int(tail[3]),
                )
            )
            continue
        if k and table[k - 1].startswith("      THE STRUCTURE HAS BEEN MOVED"):
            continue
        # A GA card's row and a GH card's three lines (p46-p53).
        if line[6:20] == "  ARC RADIUS =":
            c = _cells(line, (6, 20, 29, 35, 43, 46, 54, 73, *_WIRE_EDGES[7:]))
            wires.append(
                ArcRow(
                    int(c[0]),
                    float(c[2]),
                    float(c[4]),
                    float(c[6]),
                    float(c[8]),
                    *(int(v) for v in c[9:]),
                )
            )
            continue
        if line[6:].startswith("      THIS WIRE IS A LOG-SPIRAL OR HELIX"):
            c = _cells(line, _WIRE_EDGES)
            v = [float(x) for x in re.findall(r"-?\d+\.\d+(?:E[-+]\d+)?", table[k + 1])]
            wires.append(
                HelixRow(
                    int(c[0]),
                    v[0],
                    v[1],
                    (v[2], v[3]),
                    (v[4], v[5]),
                    float(table[k + 2].split("=")[1]),
                    *(int(x) for x in c[8:]),
                )
            )
            continue
        if line.startswith(
            ("          SPIRAL DATA:", "          TOTAL LENGTH OF WIRE")
        ):
            continue
        c = _cells(line, _WIRE_EDGES)
        wires.append(
            WireRow(
                int(c[0]),
                (float(c[1]), float(c[2]), float(c[3])),
                (float(c[4]), float(c[5]), float(c[6])),
                float(c[7]),
                int(c[8]),
                int(c[9]),
                int(c[10]),
                int(c[11]),
            )
        )
    count_line = next(ln for ln in lines if "TOTAL SEGMENTS USED=" in ln)
    total, cell, flag = (int(part.split()[0]) for part in count_line.split("=")[1:])
    planes = next(
        (
            int(ln.split()[2])
            for ln in lines
            if ln.startswith(" STRUCTURE HAS ") and "PLANES OF SYMMETRY" in ln
        ),
        0,
    )
    junction_at = next(i for i, ln in enumerate(lines) if ln.startswith(" JUNCTION"))
    junctions = tuple(
        tuple(int(n) for n in line.split()[1:])
        for line in _rows_after(lines, junction_at + 1)
        if line != "  NONE"
    )
    seg_at = next(i for i, ln in enumerate(lines) if ln.startswith("  NO.       X"))
    segments = []
    for line in _rows_after(lines, seg_at + 1):
        c = _cells(line, _SEGMENT_EDGES)
        segments.append(
            SegmentRow(
                int(c[0]),
                (float(c[1]), float(c[2]), float(c[3])),
                float(c[4]),
                float(c[5]),
                float(c[6]),
                float(c[7]),
                int(c[8]),
                int(c[10]),
                int(c[11]),
            )
        )
    ge = next(ln for ln in deck.splitlines() if ln.startswith("GE"))

    def echo_number(line: str) -> int | None:
        if not line.startswith(_ECHO) or line[22:24] == "EN":
            return None
        return int(line[len(_ECHO) : len(_ECHO) + 3])

    starts = [seg_at]
    answered = has_input = False
    for i in range(seg_at, len(lines)):
        line = lines[i]
        if (echo_number(line) is not None and answered) or (
            _FREQUENCY_HEADING in line and has_input
        ):
            starts.append(i)
            answered = has_input = False
        answered = answered or any(h in line for h in _ANSWER_HEADINGS)
        has_input = has_input or line.strip() == _INPUT_HEADING
    starts.append(len(lines))
    runs: list[Nec4Run | Nec4Report] = []
    for k in range(len(starts) - 1):
        region = lines[starts[k] : starts[k + 1]]
        echoed = [n for ln in region if (n := echo_number(ln)) is not None]
        if any(ln.strip() == _INPUT_HEADING for ln in region):
            runs.append(_parse_run(region, echoed[-1] if echoed else None))
        elif any(h in ln for ln in region for h in _ANSWER_HEADINGS):
            runs.append(
                Nec4Report(
                    echo_through=echoed[-1],
                    near_fields=_near_fields(region),
                    far_field_ground=_far_ground(region),
                    patterns=_pattern(region),
                )
            )
    run_time = next(ln for ln in lines if "RUN TIME =" in ln)
    return Nec4Printout(
        wires=tuple(wires),
        ge_flag=int(ge[2:].split(",")[0]),
        total_segments=total,
        junctions=junctions,
        segments=tuple(segments),
        runs=tuple(runs),
        run_seconds=_number_after(run_time, "RUN TIME ="),
        cell_segments=cell,
        symmetry_flag=flag,
        symmetry_planes=planes,
    )


@pytest.mark.parametrize("capture", CASES)
def test_the_licensed_printout_round_trips_through_the_renderer(capture):
    """The formatter gate: NEC-4.2's own numbers, laid out by this module,
    are NEC-4.2's own bytes."""
    deck = deck_text(capture)
    want = reference(capture)
    got = render_nec4_printout(deck, parse_printout(deck, want), basis=BASIS)
    assert _unstamped(got) == _unstamped(want)


def test_the_nec5_header_is_untouched():
    """The banner became a function of the slot; NEC-5's bytes did not move."""
    deck = deck_text("0223")
    nec5 = render_header_lines(deck, "nec5")
    assert nec5[1].startswith(" momwire ")
    assert nec5[2:5] == ["", "", ""]
    assert nec5[7] == " " * 32 + "*  NUMERICAL ELECTROMAGNETICS CODE (NEC-5)    *"
    nec4 = render_header_lines(deck, "nec4")
    assert nec4[2:4] == ["", ""]
    assert nec4[6] == " " * 32 + "*  NUMERICAL ELECTROMAGNETICS CODE (NEC-4.2)  *"
    assert len(nec4) == len(nec5) - 1


def render_header_lines(deck: str, dialect: str) -> list[str]:
    return _printout.render_header(deck, basis=BASIS, dialect=dialect).split("\n")


# ==========================================================================
# the geometry, no solve: GA and GH (momwire#1592)
# ==========================================================================

# The probes whose geometry carries NEC-4.2's arc or helix (p46-p53, and
# momwire#1651's: an arc or helix beside a GX, the issue's arc, and seven
# more helices confirming the reading of GH).
ARC_HELIX = tuple(
    c for c in PROBES if re.search(r"^G[AH] ", deck_text(c), flags=re.MULTILINE)
)


def _wire_table(text: str) -> list[str]:
    lines = text.split("\n")
    at = next(i for i, ln in enumerate(lines) if ln.startswith("  NO.        X1"))
    return _rows_after(lines, at + 1)


def test_the_arc_and_helix_probes_are_the_ones_the_readme_lists():
    assert ARC_HELIX == (
        *("p46", "p47", "p48", "p49", "p50", "p51", "p52", "p53"),
        *("p72", "p74", "p78", "p79", "p80", "p81", "p82", "p83", "p84", "p85"),
    )


@pytest.mark.parametrize("capture", CASES)
def test_the_wire_table_is_the_licensed_bytes(capture):
    """Every entry of the STRUCTURE SPECIFICATION wire table, read off the
    deck alone (a GW row, a GA row, a GH card's three lines with its chords'
    total length, a GS or GM card's lines), is the licensed printout's."""
    from momwire.dropin.nec5._nec4_printout import _structure_rows
    from momwire.dropin.nec2c._portal import parse_deck

    deck = parse_deck(deck_text(capture), dialect="nec4")
    ours = [ln for row in _nec4._wire_rows(deck) for ln in _structure_rows(row)]
    assert ours == _wire_table(licensed(capture))


@pytest.mark.parametrize("capture", ARC_HELIX)
def test_the_arc_and_helix_segments_are_the_licensed_ones(capture):
    """The segments the reader builds for GA and GH: each segment's centre,
    length, both orientation angles and wire radius against the licensed
    SEGMENTATION DATA to its printed digits.  BETA is the azimuth of a
    segment's direction, so it is held modulo 360 and not at all on a
    vertical segment, where it has no value (NEC-4.2 prints 0 there)."""
    from momwire.dropin.nec2c._portal import parse_deck

    deck = deck_text(capture)
    want = parse_printout(deck, licensed(capture)).segments
    got = [
        (w, k)
        for w in parse_deck(deck, dialect="nec4").structure.wires
        for k in range(w.n_seg)
    ]
    assert len(got) == len(want)
    for (w, k), row in zip(got, want, strict=True):
        d = [(b - a) / w.n_seg for a, b in zip(w.p1, w.p2, strict=True)]
        centre = [a + (k + 0.5) * dc for a, dc in zip(w.p1, d, strict=True)]
        length = math.hypot(*d)
        alpha = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        assert centre == pytest.approx(row.centre, abs=6e-6), row.number
        assert length == pytest.approx(row.length, abs=6e-6), row.number
        assert alpha == pytest.approx(row.alpha_deg, abs=6e-6), row.number
        assert w.radius == pytest.approx(row.radius, abs=6e-6), row.number
        if abs(row.alpha_deg) < 89.9999:
            beta = math.degrees(math.atan2(d[1], d[0]))
            assert (beta - row.beta_deg + 180.0) % 360.0 - 180.0 == pytest.approx(
                0.0, abs=6e-6
            ), row.number


# ==========================================================================
# the served printout against the licensed one
# ==========================================================================

_HEADING = re.compile(r"^ +(- )+-? ?[A-Z][A-Z .()]*[A-Z]( -)+ *$")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:E[-+]\d+)?")
_PATTERN_ROW = re.compile(r"^ *-?\d+\.\d\d +-?\d+\.\d\d +-?\d+\.\d\d ")


def headings(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if _HEADING.match(ln)]


def _kind(token: str) -> str:
    mantissa, _, exponent = token.partition("E")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else -1
    return f"{'E' if exponent else 'F'}{decimals}"


def skeleton(line: str) -> tuple[str, tuple[tuple[int, str], ...]]:
    """A line's column structure: its literal text with every number blanked
    in place, and each number's END COLUMN and format (``F4``, ``E5``, ``F-1``
    for an integer).  Two lines with equal skeletons print the same fields,
    right-justified to the same columns, among the same literal characters;
    only the digits (and so a number's own width inside its field) may
    differ.  A pattern row's SENSE column is a value
    (``LINEAR``/``LEFT``/``RIGHT``/blank), so it is masked."""
    if _PATTERN_ROW.match(line) and len(line) >= 72:
        line = line[:66] + "~" * 6 + line[72:]
    fields = tuple((m.end(), _kind(m.group())) for m in _NUMBER.finditer(line))
    literal = _NUMBER.sub(lambda m: " " * len(m.group()), line)
    return literal.rstrip(), fields


# The slot's default basis and its point-matched twin, the launcher a
# NEC-4.2 user compares against first (``momwire-nec42-sinusoidal.exe``).
SERVED_BASES = ("bs2", "sinusoidal")


@pytest.fixture(scope="module", params=SERVED_BASES)
def served(request) -> dict[str, str]:
    basis = request.param
    texts = {c: render(deck_text(c), basis=basis, dialect="nec4") for c in CASES}
    texts["basis"] = basis
    return texts


@pytest.mark.integration
@pytest.mark.parametrize("capture", CASES)
def test_the_served_printout_has_the_licensed_sections_in_order(served, capture):
    ours = served[capture]
    assert "NEC ERROR" not in ours, ours[-400:]
    assert headings(ours) == headings(reference(capture))


@pytest.mark.integration
@pytest.mark.parametrize("capture", CASES)
def test_the_served_printout_has_the_licensed_columns_line_for_line(served, capture):
    ours, theirs = _unstamped(served[capture]), _unstamped(reference(capture))
    assert len(ours) == len(theirs)
    for number, (a, b) in enumerate(zip(ours, theirs, strict=True), start=1):
        assert skeleton(a) == skeleton(b), (number, a, b)


# The probes whose pattern is the range form (momwire#1463).
RANGE_CASES = tuple(c for c in CASES if "RANGE=" in reference(c))


@pytest.mark.integration
def test_the_range_heading_is_the_licensed_bytes(served):
    """The range form's heading lines carry no solved number: the range, the
    phase of exp(-jkR) at the printed wavelength, and over a Sommerfeld
    ground the lower medium's exp(-jkR)/R.  This engine prints each one as
    the licensed engine does, digit for digit, and a row below the horizon
    carries the same two phases (p31 over GN 3, p32 over GN 1)."""
    assert RANGE_CASES == (
        *("p16", "p18", "p21", "p24", "p26", "p27", "p28", "p29"),
        *("p30", "p31", "p32"),
    )

    def heading(text: str) -> list[str]:
        return [ln for ln in text.split("\n") if "RANGE=" in ln or "EXP(-JKR)/R=" in ln]

    def below(text: str) -> list[str]:
        rows = [ln for ln in text.split("\n") if _PATTERN_ROW.match(ln)]
        return [ln[72:] for ln in rows if float(ln[:8]) > 90.0]

    for capture in RANGE_CASES:
        ours, theirs = served[capture], reference(capture)
        assert heading(ours) == heading(theirs) != [], capture
    assert sum("LOWER MEDIUM" in ln for c in RANGE_CASES for ln in heading(served[c]))
    # Two rows below the horizon in each of the two patterns, the range-free
    # one first.
    for capture in ("p31", "p32"):
        assert len(below(reference(capture))) == 4, capture
        assert below(served[capture]) == below(reference(capture)), capture


# --------------------------------------------------------------------------
# one reader for both


def read_fields(text: str) -> dict:
    """What a heading-keyed consumer reads off a NEC printout.

    Sections are found by heading, never by position (TL/NT move the input
    parameters later in the file), and a row is the numbers on it in order,
    which reads a negative cell glued to its neighbour correctly.  Kept
    deliberately independent of the fixed-column reader above.
    """
    lines = text.split("\n")

    def table(heading: str, width: int) -> list[list[float]]:
        rows = []
        for at in (i for i, ln in enumerate(lines) if ln.strip() == heading):
            started = False
            for line in lines[at + 1 :]:
                numbers = [float(n) for n in _NUMBER.findall(line)]
                if len(numbers) == width:
                    rows.append(numbers)
                    started = True
                elif started and not line.strip():
                    break
        return rows

    return {
        "frequency": [
            float(_NUMBER.findall(ln)[0]) for ln in lines if "FREQUENCY=" in ln
        ],
        "input": table("- - - ANTENNA INPUT PARAMETERS - - -", 11),
        "currents": table("- - - CURRENTS AND LOCATION - - -", 10),
        "charges": table("- - - CHARGE DENSITIES - - -", 10),
        "pattern": table("- - - RADIATION PATTERNS - - -", 11),
        "near": table("- - - NEAR ELECTRIC FIELDS - - -", 9),
        "near_h": table("- - - NEAR MAGNETIC FIELDS - - -", 9),
        "budget": [
            ln.split("=")[0].strip()
            for ln in lines
            if ln.startswith(" " * 43) and "=" in ln
        ],
    }


@pytest.mark.integration
@pytest.mark.parametrize("capture", CASES)
def test_one_reader_finds_the_same_fields_in_both(served, capture):
    ours, theirs = read_fields(served[capture]), read_fields(reference(capture))
    assert ours.keys() == theirs.keys()
    for key in ours:
        if key == "budget":
            assert ours[key] == theirs[key]
            continue
        assert len(ours[key]) == len(theirs[key]), key
        # Addresses (tag, segment; theta, phi) are the same rows in both.
        if key == "input":
            assert [r[:2] for r in ours[key]] == [r[:2] for r in theirs[key]]
        if key in ("currents", "charges"):
            assert [r[:2] for r in ours[key]] == [r[:2] for r in theirs[key]]
        if key == "pattern":
            assert [r[:2] for r in ours[key]] == [r[:2] for r in theirs[key]]
        # The near-field points are the same points, to the printed digit:
        # five significant figures, and an axis zero that NEC-4.2 prints as
        # ~2.6e-14 of R where this engine places it exactly (momwire#1352).
        if key in ("near", "near_h"):
            for a, b in zip(ours[key], theirs[key], strict=True):
                scale = max(abs(x) for x in b[:3])
                for x, y in zip(a[:3], b[:3], strict=True):
                    assert abs(x - y) <= 1e-4 * scale, (key, a[:3], b[:3])


# --------------------------------------------------------------------------
# the numbers, reported

# The phase-1 bar and its two exemptions (test_eznec_nec42_1295.py): 0233 is
# all reactance, 0239 an unconverged buried mesh.
_SANITY_REL = 0.05
_SANITY_EXEMPT = {"0233", "0239"}


@pytest.mark.integration
def test_the_numbers_against_the_licensed_engine(served, capsys):
    report = []
    for capture in CASES:
        ours, theirs = read_fields(served[capture]), read_fields(reference(capture))
        for run, (a, b) in enumerate(zip(ours["input"], theirs["input"], strict=True)):
            label = capture if run == 0 else f"{capture}#{run + 1}"
            report.append((label, complex(*b[6:8]), complex(*a[6:8]), None, None))
        z_ours = complex(*ours["input"][0][6:8])
        z_theirs = complex(*theirs["input"][0][6:8])
        # A deck under PT -1 prints no currents (p86, p88, p90).
        assert len(ours["currents"]) == len(theirs["currents"]), capture
        i_rel = None
        if theirs["currents"]:
            peak = max(abs(complex(*r[6:8])) for r in theirs["currents"])
            i_rel = (
                max(
                    abs(complex(*a[6:8]) - complex(*b[6:8]))
                    for a, b in zip(ours["currents"], theirs["currents"], strict=True)
                )
                / peak
            )
        gain = [
            abs(a[4] - b[4])
            for a, b in zip(ours["pattern"], theirs["pattern"], strict=True)
            if b[4] > -100.0
        ]
        report[-len(ours["input"])] = (
            capture,
            z_theirs,
            z_ours,
            i_rel,
            max(gain, default=None),
        )
    with capsys.disabled():
        print(
            f"\n{served['basis']}: capture, NEC-4.2 Z, momwire Z, |dZ|/|Z|, "
            "max|dI|/peak, max|dG| dB"
        )
        for capture, zt, zo, i_rel, dg in report:
            rel = abs(zo - zt) / abs(zt)
            g = "-" if dg is None else f"{dg:.2f}"
            i = "-" if i_rel is None else f"{i_rel:.4f}"
            print(f"  {capture}  {zt:.4f}  {zo:.4f}  {rel:.4f}  {i}  {g}")
    # The bar holds the captures, the decks EZNEC writes; the probes are
    # layout probes and are reported only.
    for capture, zt, zo, _i_rel, _dg in report:
        assert math.isfinite(zo.real) and math.isfinite(zo.imag), capture
        if capture in CAPTURES and capture not in _SANITY_EXEMPT:
            assert abs(zo - zt) / abs(zt) < _SANITY_REL, (capture, zo, zt)


def _phasors(row: list[float]) -> list[complex]:
    """A near-field row's three components as phasors (magnitude, degrees)."""
    return [
        row[3 + 2 * k]
        * complex(
            math.cos(math.radians(row[4 + 2 * k])),
            math.sin(math.radians(row[4 + 2 * k])),
        )
        for k in range(3)
    ]


def _norm(vector: list[complex]) -> float:
    return math.sqrt(sum(abs(v) ** 2 for v in vector))


# The near-field probes, p4 and momwire#1352's five: the free-space,
# GN 2 and GN 3 tables, rectangular and spherical.
NEAR_CASES = tuple(
    c
    for c in CASES
    if read_fields(reference(c))["near"] or read_fields(reference(c))["near_h"]
)


@pytest.mark.integration
def test_the_near_fields_against_the_licensed_engine(served, capsys):
    """Every near-field table, point by point: the field's magnitude |E|
    (or |H|) against NEC-4.2's, and the vector difference over the table's
    peak.  Held to the slot's sanity bar (`_SANITY_REL`) on the magnitude at
    every point carrying more than a thousandth of the peak; a point on the
    wire's own axis, where the field is exactly zero in both, carries none.
    """
    assert NEAR_CASES == (
        *("p11", "p12", "p13", "p14", "p15"),
        *("p20", "p21", "p22", "p23", "p24", "p25", "p26", "p27", "p28"),
        "p4",
        "p90",
    )
    lines = []
    for case in NEAR_CASES:
        ours, theirs = read_fields(served[case]), read_fields(reference(case))
        key = "near_h" if theirs["near_h"] else "near"
        rows = list(zip(ours[key], theirs[key], strict=True))
        assert rows, case
        peak = max(_norm(_phasors(b)) for _a, b in rows)
        worst_mag = 0.0
        worst_vec = 0.0
        for a, b in rows:
            fa, fb = _phasors(a), _phasors(b)
            vec = _norm([x - y for x, y in zip(fa, fb, strict=True)]) / peak
            worst_vec = max(worst_vec, vec)
            if _norm(fb) > 1e-3 * peak:
                worst_mag = max(worst_mag, abs(_norm(fa) - _norm(fb)) / _norm(fb))
        lines.append(f"  {case:>4} {key:6}  {worst_mag:.4f}  {worst_vec:.4f}")
        assert worst_mag < _SANITY_REL, (case, worst_mag)
    with capsys.disabled():
        print(
            f"\n{served['basis']}: near field, case, table, max rel d|F|, max |dF|/peak"
        )
        print("\n".join(lines))


# The licensed NEC-4.2's own ANTENNA INPUT PARAMETERS rows for the two
# phased decks, (tag, segment, Z) per source: the targets the README quotes.
MULTI_Z = {
    "m1": ((1, 1, 21.0326 - 18.7112j), (2, 7, 51.6136 + 20.8613j)),
    "m2": (
        (1, 1, -1.38797 - 20.3048j),
        (2, 7, 40.9235 - 21.9351j),
        (3, 13, 40.9235 - 21.9351j),
        (4, 19, 58.7204 + 53.3152j),
    ),
}


def test_the_phased_targets_are_the_licensed_printouts_own_rows():
    for case, rows in MULTI_Z.items():
        theirs = read_fields(reference(case))["input"]
        assert [(int(r[0]), int(r[1])) for r in theirs] == [r[:2] for r in rows]
        for row, (_t, _s, z) in zip(theirs, rows, strict=True):
            assert complex(*row[6:8]) == z, case


@pytest.mark.integration
def test_a_phased_drive_against_the_licensed_engine(served, capsys):
    """Every source of both phased decks: the card's current printed as set,
    and the impedance within the slot's sanity bar of NEC-4.2's.  The
    four-square's source 1 has a NEGATIVE resistance in NEC-4.2's answer (a
    driven element absorbing power from its neighbours) and must keep its
    sign here: nothing clamps it.  Its sources 2 and 3 are mirror images of
    each other and must print identically."""
    lines = []
    for case, rows in MULTI_Z.items():
        ours = read_fields(served[case])["input"]
        assert [(int(r[0]), int(r[1])) for r in ours] == [r[:2] for r in rows]
        theirs = read_fields(reference(case))["input"]
        for a, b, (_t, seg, z) in zip(ours, theirs, rows, strict=True):
            # The current columns are the card's set current, as printed.
            assert a[4:6] == b[4:6], (case, seg)
            got = complex(*a[6:8])
            rel = abs(got - z) / abs(z)
            lines.append(f"  {case} seg {seg:>2}  {z:.4f}  {got:.4f}  {rel:.4f}")
            assert rel < _SANITY_REL, (case, seg, got, z)
    with capsys.disabled():
        print(f"\n{served['basis']}: phased, NEC-4.2 Z, momwire Z, |dZ|/|Z|")
        print("\n".join(lines))
    square = read_fields(served["m2"])["input"]
    assert square[0][6] < 0.0
    assert square[1][2:] == square[2][2:]


# ==========================================================================
# a GN naming a Sommerfeld-table file (momwire#1317, momwire#1443)
# ==========================================================================


def _timeless(text: str) -> list[str]:
    """Lines with the stamp and the two clock readings blanked."""
    lines = _unstamped(text)
    return [
        "" if ("FILL=" in ln or ln.startswith(_printout._RUN_TIME_LABEL)) else ln
        for ln in lines
    ]


@pytest.mark.parametrize("ground_type", [2, 3])
def test_a_sommerfeld_gn_file_name_prints_that_the_file_was_not_read(ground_type):
    """The licensed engine's line, in its captured place (the cache block of
    p7, this deck's own printout, first line only), and the name echoed on
    the card's continuation line; every other line is the bare card's
    printout.  GN 3 (momwire#1443) is the same half-space under its own
    environment word, and its line is its own too, after the medium, as the
    licensed engine prints it (momwire#1463)."""
    bare_card = f"GN {ground_type} 0 0 0 13. .005 0 0 0 0"
    bare = render(
        _edited("p7", "GN 2,0,0,0,13.,.005", bare_card), basis=BASIS, dialect="nec4"
    )
    assert "GNDINO" not in bare
    for name in ("NOFILE", "SOMEX10.NEC"):
        named = render(
            _edited("p7", "GN 2,0,0,0,13.,.005", f"{bare_card} {name}"),
            basis=BASIS,
            dialect="nec4",
        )
        assert "NEC ERROR" not in named, name
        echo = " " * 43 + "  0.00000E+00  " + name.ljust(40)
        lines = _timeless(named)
        env_at = _section(lines, "- - - ANTENNA ENVIRONMENT - - -")
        medium = " " * 40 + f"FINITE GROUND.  SOMMERFELD SOLUTION GN{ground_type}"
        if ground_type == 2:
            gndino = " GNDINO: UNABLE TO OPEN FILE " + name.ljust(40)
            assert lines[env_at + 1 : env_at + 6] == ["", "", gndino, "", medium], name
            kept = [*lines[: env_at + 2], *lines[env_at + 5 :]]
        else:
            # GN 3's own line, after the medium (0232, p16; momwire#1463).
            gndino = " GNDINO3: Unable to open file " + name.ljust(40)
            assert lines[env_at + 1 : env_at + 3] == ["", medium], name
            assert lines[env_at + 6 : env_at + 8] == ["", gndino], name
            assert "COMPLEX DIELECTRIC CONSTANT=" in lines[env_at + 5], name
            kept = [*lines[: env_at + 6], *lines[env_at + 8 :]]
        assert lines.count(gndino) == 1 and lines.count(echo) == 1, name
        kept.remove(echo)
        assert kept == _timeless(bare), name


@pytest.mark.parametrize("ground_type", [-1, 1])
def test_a_file_name_on_a_table_free_gn_is_only_echoed(ground_type):
    """Free space and perfect ground keep no Sommerfeld table, so a trailer
    there (SimNEC appends NOFILE to every GN card, momwire#1443) is the card's
    echo and nothing more: no "unable to open" line for a file no solve
    would read, and every other line the bare card's printout."""
    bare_card = f"GN {ground_type} 0 0 0 13. .005 0 0 0 0"
    bare = render(
        _edited("p7", "GN 2,0,0,0,13.,.005", bare_card), basis=BASIS, dialect="nec4"
    )
    assert "NEC ERROR" not in bare
    for name in ("NOFILE", "SOMEX10.NEC"):
        named = render(
            _edited("p7", "GN 2,0,0,0,13.,.005", f"{bare_card} {name}"),
            basis=BASIS,
            dialect="nec4",
        )
        assert "NEC ERROR" not in named and "GNDINO" not in named, name
        echo = " " * 43 + "  0.00000E+00  " + name.ljust(40)
        lines = _timeless(named)
        assert lines.count(echo) == 1, name
        lines.remove(echo)
        assert lines == _timeless(bare), name


# ==========================================================================
# refusals
# ==========================================================================


def _edited(capture: str, old: str, new: str) -> str:
    text = deck_text(capture)
    assert old in text
    return text.replace(old, new)


@pytest.mark.parametrize(
    "text, match",
    [
        pytest.param(
            _edited(
                "0233",
                "FR 0,1,0,0,13.9\r\nGN -1\r\nEX 0,1,6,0,1.414214,0.\r\nPQ 0\r\nXQ 0",
                "FR 0,2,0,0,13.9,1.\r\nGN -1\r\nEX 0,1,6,0,1.414214,0.\r\nPQ 0"
                "\r\nXQ 0\r\nEX 0,1,5,0,1.414214,0.\r\nXQ 0",
            ),
            "several execute cards over a frequency sweep",
            id="sweep-and-two-runs",
        ),
        pytest.param(
            _edited("0233", "XQ 0", "XQ 0\r\nLD 4,1,3,0,10.,0.\r\nXQ 0"),
            "a later execute card after a card that refills the matrix",
            id="refill-between-runs",
        ),
        pytest.param(
            # A new FR is served (p37); a load beside it is not.
            _edited(
                "0233", "XQ 0", "XQ 0\r\nFR 0,1,0,0,14.,0.\r\nLD 4,1,3,0,10.,0.\r\nXQ 0"
            ),
            "a later execute card after a card that refills the matrix",
            id="new-fr-and-a-load-between-runs",
        ),
        pytest.param(
            # Measured: a sweep in the LAST run (p37); a sweep with a run
            # after it is not.
            _edited("p37", "RP 0 1 73 1000 0 0 0 5", "XQ\nFR 0 1 0 0 3.6 0\nXQ"),
            "several execute cards over a frequency sweep",
            id="a-run-after-a-sweep",
        ),
        pytest.param(
            _edited("0223", "RP 0,1,361,1000", "RP 0,1,361,0"),
            "RP with XNDA 0",
            id="xnda",
        ),
        # momwire#1694: a wire card after a GM, and a second GM, are served
        # (p92-p96); after the GS they are not
        pytest.param(
            _edited("p38", "GE 0", "GW 9 3 1 0 0 1 1 0 0.001\nGE 0"),
            "a GW card after a GS card",
            id="gw-after-gs",
        ),
        pytest.param(
            _edited("p38", "GE 0", "GA 9 3 1 0 90 0.001\nGE 0"),
            "a GA card after a GS card",
            id="ga-after-gs",
        ),
        pytest.param(
            _edited("p53", "GE 0", "GH 5 8 1 100 10 10 1 1\nGE 0"),
            "a GH card after a GS card",
            id="gh-after-gs",
        ),
        pytest.param(
            _edited("p44", "RP 0 3 4 1012", "RP 0 3 4 1014"),
            "RP with XNDA 1014",
            id="xnda-1014",
        ),
        pytest.param(
            _edited("p38", "GS 0 0 0.001", "GS 1 1 0.001"),
            "GS scaling a range of tags",
            id="gs-tag-range",
        ),
        pytest.param(
            _edited("p43", "GS 0 0 2", "GS 0 0 2\nGM 1 1 0 0 0 0 0 5 0"),
            "a GM card after a GS card",
            id="gm-after-gs",
        ),
        pytest.param(
            _edited("p38", "GS 0 0 0.001", "GS 0 0 0.001\nGS 0 0 2"),
            "a second GS card",
            id="second-gs",
        ),
        pytest.param(
            _edited("0230", "GD 2,", "GD 1,"),
            "GD 1",
            id="gd-kind",
        ),
        # momwire#1651: GX is served where p54-p85 measured it, not after a
        # GS; GR has no NEC-4.2 printout at all; and a wire lying in a plane
        # of symmetry stops the licensed engine (refused/r3) and refuses in
        # the reader, as a 360-degree arc does (refused/r4).
        pytest.param(
            _edited("p62", "GX 10 100\nGS 0 0 0.001", "GS 0 0 0.001\nGX 10 100"),
            "a GX card after a GS card",
            id="gx-after-gs",
        ),
        pytest.param(
            _edited("p54", "GX 10 100", "GR 10 4"),
            "the GR geometry card",
            id="gr",
        ),
        pytest.param(
            (FIXTURES / "refused" / "r3_gx_wire_in_plane.nec").read_text(),
            "lies in or crosses the X=0 symmetry plane",
            id="gx-wire-in-plane",
        ),
        pytest.param(
            (FIXTURES / "refused" / "r4_ga_full_circle.nec").read_text(),
            "sweeps 360 degrees, which NEC-4.2 stops on",
            id="ga-full-circle",
        ),
        # momwire#1650: PT -1 is served (p86-p90); no other form is measured.
        pytest.param(
            _edited("p88", "PT -1", "PT 0 1 3 5"),
            "PT 0 is not served by this engine's NEC-4.2 printout",
            id="pt-range",
        ),
        pytest.param(
            _edited("p89", "PT -1", "PT -2"),
            "PT -2 is not served",
            id="pt-restore",
        ),
        pytest.param(
            _edited("p88", "PT -1", "PT 1"),
            "PT 1 is not served",
            id="pt-one",
        ),
    ],
)
def test_a_shape_no_capture_prints_refuses_by_name(text, match):
    """Through the deck reader and the shape check, no solve: each of these
    is refused before a matrix is filled."""
    with pytest.raises(_nec4.Nec4Refusal, match=match):
        _nec4.solve(text, basis=BASIS)


def test_a_refusal_is_a_nec_error_under_the_nec42_banner():
    deck = _edited("0223", "EX 6,1,6,0,1.414214,0.", "EX 1,1,6,0,1.414214,0.")
    text = render(deck, basis=BASIS, dialect="nec4")
    lines = text.split("\n")
    assert "NUMERICAL ELECTROMAGNETICS CODE (NEC-4.2)" in lines[6]
    assert " ***** NEC ERROR - EX type 1 is not served" in text
    assert "ANTENNA INPUT PARAMETERS" not in text
    # The comment box still echoes, so EZNEC shows the refusal rather than
    # discarding the file as stale.
    assert "Written by EZNEC/Pro+ v. 7.0 in NEC-4.2 format." in text


def test_ex4_refuses_and_names_ex6():
    """``EX 4`` on this slot (momwire#1592, refused/r2): NEC-4.2 reads it as
    a current element at the point its first three reals give, so the
    licensed printout of ``EX 4 1 11 0 1.0 0`` places a CURRENT SOURCE at
    (1, 0, 0) and no current flows.  This engine refuses it and says what a
    NEC-5 user writing EX 4 wants instead: EX 6 on the segment."""
    refused = FIXTURES / "refused"
    deck = (refused / "r2_ex4_current_element.nec").read_bytes().decode("latin-1")
    theirs = (refused / "r2_ex4_current_element.out").read_text(encoding="latin-1")
    assert re.search(r"CURRENT SOURCE +1\.00000 +0\.00000 +0\.00000", theirs)
    assert "ANTENNA INPUT PARAMETERS" not in theirs
    text = render(deck, basis=BASIS, dialect="nec4")
    assert " ***** NEC ERROR - EX 4 is not served by this engine's nec4 dialect" in text
    assert "current element at the point its first three real fields give" in text
    assert "write EX 6 with that tag and segment" in text
    assert "ANTENNA INPUT PARAMETERS" not in text


# ==========================================================================
# the spherical near field over GN 3 (momwire#1352)
# ==========================================================================

# Dan's shape (AC6LA, QRZ 1003328, 2026-10-05): EZNEC's "NE1 Dipole" written
# for the NEC-4.2 slot with GN 3 forced.  His deck is his, so the shape is
# rebuilt here from 0232, the slot's own GN 3 capture, CRLF and all: the
# pattern card swapped for a spherical grid that walks from the zenith to
# the horizon on two azimuths.
DAN_NE1_GN3 = _edited(
    "0232", "RP 0,1,361,1000,75.,0.,0.,1.,0.", "NE 1,1,5,2,12.,0.,0.,0.,22.5,90."
)
_DAN_REFUSAL = (
    " ***** NEC ERROR - NE coordinate system 1 (spherical) is not supported by "
    "this engine; rectangular (0) only"
)


@pytest.mark.integration
@pytest.mark.parametrize("basis", SERVED_BASES)
def test_dans_ne1_dipole_over_gn3_serves_through_the_slot(basis, tmp_path):
    """Through the slot's process entry, the way EZNEC launches
    ``momwire-nec42.exe``: two paths, a printout written.  Before momwire#1352
    this printout was the one line Dan reported."""
    deck, out = tmp_path / "EZ.NEC", tmp_path / "NEC.OUT"
    deck.write_bytes(DAN_NE1_GN3.encode("latin-1"))
    assert _shell.main([str(deck), str(out)], basis=basis, dialect="nec4") == 0
    text = out.read_bytes().decode("latin-1").replace("\r\n", "\n")
    assert _DAN_REFUSAL not in text
    assert "NEC ERROR" not in text, text[-600:]
    assert "FINITE GROUND.  SOMMERFELD SOLUTION GN3" in text
    near = read_fields(text)["near"]
    assert len(near) == 10
    # R = 12 m, theta 0 .. 90 by 22.5 degrees, phi 0 then 90: the zenith
    # point first, the horizon point ON the ground plane (an exact zero).
    assert near[0][:3] == [0.0, 0.0, 12.0]
    assert near[4][:3] == [12.0, 0.0, 0.0]
    assert near[9][:3] == [0.0, 12.0, 0.0]
    assert all(math.isfinite(v) for row in near for v in row)


def _near_cells(text: str) -> list[tuple[list[float], list[complex]]]:
    """``(point, [Ex, Ey, Ez])`` per row of every NEAR ELECTRIC FIELDS table."""
    return [
        (
            row[:3],
            [
                row[3 + 2 * c] * cmath.exp(1j * math.radians(row[4 + 2 * c]))
                for c in range(3)
            ],
        )
        for row in read_fields(text)["near"]
    ]


@pytest.mark.integration
def test_a_spherical_grid_into_the_soil_is_served():
    """Past theta = 90 a spherical grid is in the soil, where the field is the
    transmitted one; since momwire#1659 the slot reads it through the NEC-5
    seam's buried composition (momwire#1653). The soil row is the one a
    rectangular grid prints at the same point, and the field is continuous
    across z = 0: 10 um either side, tangential E and the normal D = eps*E_z
    agree (measured worst 3.4e-4 and 6.1e-5 of |E|: the printout's 0.01
    degree phase is 1.7e-4 per component; the soil's eps is the GN card's at
    the deck's frequency)."""
    sphere = render(
        _edited(
            "p13", "NE 1,2,4,3,2.,0.,0.,1.,30.,45.", "NE 1,1,5,1,2.,0.,0.,0.,30.,0."
        ),
        basis=BASIS,
        dialect="nec4",
    )
    assert "NEC ERROR" not in sphere, sphere[-600:]
    cells = _near_cells(sphere)
    assert len(cells) == 5 and cells[4][0] == pytest.approx([1.7321, 0.0, -1.0])
    assert all(math.isfinite(abs(f)) for _p, row in cells for f in row)
    assert abs(cells[4][1][1]) > 0.0

    # the same soil point, and points 10 um either side of the plane
    grid = render(
        _edited(
            "p13",
            "NE 1,2,4,3,2.,0.,0.,1.,30.,45.",
            "NE 0,1,1,1,1.7320508,0.,-1.,0.,0.,0.\nNE 0,3,1,2,.3,.1,1.E-5,.4,0.,-2.E-5",
        ),
        basis=BASIS,
        dialect="nec4",
    )
    assert "NEC ERROR" not in grid, grid[-600:]
    point, *plane = _near_cells(grid)
    assert point[1] == pytest.approx(cells[4][1], rel=2e-4, abs=1e-9)
    omega = 2.0 * math.pi * 299.7925e6
    eps = 13.0 - 1j * 0.005 / (omega * 8.854187817e-12)
    for (_pa, above), (_pb, below) in zip(plane[:3], plane[3:], strict=True):
        scale = math.sqrt(sum(abs(f) ** 2 for f in above))
        tangential = math.hypot(abs(above[0] - below[0]), abs(above[1] - below[1]))
        assert tangential / scale < 1e-3, (above, below)
        assert abs(above[2] - eps * below[2]) / scale < 1e-3, (above, below)


@pytest.mark.integration
def test_a_spherical_grid_on_a_ground_contact_refuses_by_name():
    """The one cell still refused over a finite ground: a point ON a wire end
    standing on it, where the image cancels the contact charge only by
    2/(1+eps) and no sampling converges. A spherical grid of radius 0 is that
    point for a monopole standing at the origin."""
    deck = _edited(
        "p13", "NE 1,2,4,3,2.,0.,0.,1.,30.,45.", "NE 1,1,1,1,0.,0.,0.,0.,0.,0."
    ).replace("GW 1,11,0.,-.25,1.,0.,.25,1.,.0005", "GW 1,11,0.,0.,0.,0.,0.,.25,.0005")
    deck = deck.replace("EX 6,1,6,0,", "EX 6,1,1,0,")
    text = render(deck, basis=BASIS, dialect="nec4")
    assert " ***** NEC ERROR - NE asks for the field at (0, 0, 0)" in text
    assert "where wire 1 stands on the finite ground" in text


@pytest.mark.integration
def test_dans_fr_xq_fr_rp_serves_through_the_slot(tmp_path):
    """Dan AC6LA's program (momwire#1592, probe p37): one run at the first
    ``FR``, then a whole block per frequency of the second, each with its
    pattern, through the slot's process entry as EZNEC and SimNEC launch it.
    The layout is gated against the licensed printout above; this pins the
    run order and the frequencies."""
    source, out = tmp_path / "EZ.NEC", tmp_path / "NEC.OUT"
    source.write_bytes(deck_text("p37").encode("latin-1"))
    assert _shell.main([str(source), str(out)], basis=BASIS, dialect="nec4") == 0
    text = out.read_bytes().decode("latin-1")
    assert "NEC ERROR" not in text
    freqs = [
        float(ln.split("=")[1].split()[0])
        for ln in text.splitlines()
        if ln.strip().startswith("FREQUENCY=")
    ]
    assert freqs == pytest.approx([3.68, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0])
    assert text.count("- - - ANTENNA INPUT PARAMETERS - - -") == 7
    assert text.count("- - - RADIATION PATTERNS - - -") == 6
