"""The ``nec5`` dialect front-end — the deck language EZNEC Pro+ v7 emits.

Sibling of :mod:`momwire.deck._nec2`, and deliberately not a variant of it:
NEC-5's connection cards address **nodes** (segment boundaries) through a
**favored wire**, which is a different animal from NEC-2's segment
addressing, so this dialect parses into its own model types
(:class:`Nec5Deck` and friends) rather than into :class:`DeckModel`.

Normative sources, both in the antennaknobs repo, both black-box:

``docs/status/2026-08-16-eznec-nec5-dialect-capture.md``
    the interface study (momwire#390/#414) — invocation, the card
    vocabulary, the signed-node encoding, the W7EL oracle triple.  Sections
    cited by name in the comments below: "Signed segment addressing",
    "The oracle triple", "Card vocabulary", "Dialect notes".
``docs/status/2026-08-20-eznec-nec5-scored-matrix.md``
    the scored matrix (momwire#456 ws3) — "Probe family 1" is where every
    ground semantic in this module was *measured*, against the licensed
    oracle, on 2026-08-20.

Courtesy stance, the same one the SimNEC and NEC-5 studies keep: every
dialect fact here comes from captured console I/O, captured printouts and
the published Users Manual.  Nothing in this module was learned from, or
describes, the engine's internals.

Scope is exactly the **fifteen observed mnemonics** — ``GW``, ``GE``,
``GN``, ``GD``, ``EX``, ``LD``, ``TL``, ``NT``, ``FR``, ``PQ``, ``RP``,
``XQ``, ``NE``, ``NH``, ``EN`` — plus the ``CM``/``CE`` comment framing.
(``NH`` is the fifteenth: capture sitting 4 falsified the study-era premise
that EZNEC never emits it — momwire#513, capture 0111.)  Since momwire#1669
it also reads the six cards 4nec2's NEC-5 package writes and EZNEC does not
— ``GA``, ``GH``, ``GM``, ``GX``, ``GS`` and ``PT`` — each as the licensed
engine reads it, measured as a black box (nec5cl-simd-d0c1383, 2026-10-24;
the probes are under ``tests/fixtures/nec5_4nec2_cards_1669``).  Everything
else refuses BY NAME.  This module reads a deck and records what it said; it
solves nothing and renders nothing (those are the seam's other units).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ._cards import (
    _FUSED_FIELD_START,
    Card,
    DeckError,
    _to_float,
    gw_field_refusal,
    ld_rlc_refusal,
    parse_card,
    wire_geometry_refusal,
)
from ._nec2_geometry import _appends_only, arc_vertices, gm_transform
from ._nec4 import catenary_vertices, helix_vertices
from .model import DistributedRLC, LoadSpec

__all__ = [
    "parse_nec5",
    "split_structures",
    "ends_on_nx",
    "next_structure",
    "Nec5Structure",
    "Nec5Deck",
    "Nec5Node",
    "Nec5Wire",
    "Nec5Symmetry",
    "Nec5FreeSpace",
    "Nec5PerfectGround",
    "Nec5SommerfeldGround",
    "Nec5MininecGround",
    "Nec5Ground",
    "Nec5Source",
    "Nec5Load",
    "Nec5Conductivity",
    "Nec5TransmissionLine",
    "Nec5Network",
    "Nec5FarFieldRequest",
    "Nec5NearFieldRequest",
    "Nec5ExecuteRequest",
    "Nec5Request",
]


Point = tuple[float, float, float]


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Nec5Node:
    """One connection endpoint: a **favored wire** and a **node index**.

    The dialect writes an endpoint as a field pair ``(tag, n)`` where ``n``
    is a node, not a segment: ``n = -1`` is node 0 of the wire (its end-1
    boundary) and ``n = +k`` is the far boundary of segment ``k`` (capture
    study, "Signed segment addressing is not limited to ``TL``" and
    "Dialect notes").  :attr:`node` holds the decoded index; :attr:`written`
    gives back the spelling the deck used, which the printout echoes.

    **There is no canonicalization here and there must never be one.**  The
    tag is the favored wire and it carries physics: NEC-5 attaches an
    inserted source or load not *at* a junction but on the wire next to it,
    named by the tag.  W7EL's ``Network Connection Test`` is the committed
    gate (capture study, "The oracle triple"): configs A (``NT 3,-1``) and B
    (``NT 2,3``) name the *same geometric point* through different tags and
    answer 114.47 + j21.096 alike, while config C — one address of each —
    answers 195.34 - j57.458.  A front-end that folds ``2,3`` and ``3,-1``
    into one node returns A's answer for C and is off by 70 %.

    So :class:`Nec5Node` compares by ``(tag, node)`` and by nothing else.
    Two addresses that describe one point through different tags are
    unequal, which is the whole point.
    """

    tag: int
    node: int

    @property
    def written(self) -> int:
        """The field as the deck spells it: ``-1`` for node 0, else ``+k``."""
        return -1 if self.node == 0 else self.node


@dataclass(frozen=True)
class Nec5Wire:
    """One wire: a tag, a segment count, two endpoints and a radius.

    A ``GW`` (and every ``GM`` / ``GX`` copy of one) is straight, and its
    nodes are the ``segment_count + 1`` equal steps from ``end1`` to
    ``end2``.  A ``GA`` arc or a ``GH`` helix is ONE wire too — the licensed
    engine reads either as one tag of ``segment_count`` elements and
    ``segment_count + 1`` nodes, addressed by node like a ``GW``
    (momwire#1669, black box) — but a bent one, so :attr:`path` carries its
    nodes, ``end1`` first and ``end2`` last.  Empty for a straight wire.
    """

    tag: int
    segment_count: int
    end1: Point
    end2: Point
    radius: float
    path: tuple[Point, ...] = ()


@dataclass(frozen=True)
class Nec5FreeSpace:
    """``GN -1`` — no ground at all.  Also what ``GD -1`` leaves behind."""


@dataclass(frozen=True)
class Nec5PerfectGround:
    """``GN 1`` — perfect ground, written bare (one field) by EZNEC."""


@dataclass(frozen=True)
class Nec5SommerfeldGround:
    """``GN 0`` / ``GN 2`` — finite ground, Sommerfeld solution.

    :attr:`spelling` records WHICH mnemonic spelling the deck used.  Probe
    family 1 measured ``GN 2`` ≡ ``GN 0`` to every printed digit (it is the
    NEC-4-compatible spelling and EZNEC never emits it), so the two are one
    ground — but a byte-gated printout echoes the deck's own card, so the
    spelling is recorded rather than normalized away.
    """

    eps_r: float
    sigma: float
    mu_r: complex = 1 + 0j
    spelling: int = 0


@dataclass(frozen=True)
class Nec5MininecGround:
    """A bare ``GD`` — EZNEC's "Real / MININEC type" ground.

    NOT NEC-2's ``GD``.  NEC-2's is a second radial-wire/cliff medium whose
    fields are distances and heights; this dialect's ``GD`` carries the same
    media payload as ``GN 0`` on a different mnemonic and asks for a
    different treatment.  No code is shared with the nec2 dialect's ``GD``
    handling, on purpose.

    Measured semantics (scored matrix, "Probe family 1", 2026-08-20): the
    mode is PEC currents plus a second-medium far field under an ordinary
    ``RP 0`` — on contacting and elevated geometry alike; ``Vert1`` answers
    35.571 - j1.4223 under bare ``GD``, identical to ``GN 1`` to every
    digit, while ``GN 0`` on the same geometry answers 47.789 - j0.78525.
    The two print the SAME ``FINITE GROUND.  SOMMERFELD SOLUTION`` banner,
    so the banner must never be read as a mode signal.

    :attr:`ix` is the first integer field.  ``-1`` cancels the ground (the
    parser yields :class:`Nec5FreeSpace` and this record is never built);
    ``0`` is normal, and other values were measured to behave as ``0``
    (``GD 0,7,8,9,…`` ≡ ``GD 0,0,0,0,…``), so the raw value is recorded
    rather than normalized.  :attr:`sigma_sets_im_epsc` flags the measured
    convention that a NEGATIVE ``sigma`` sets Im(εc) directly instead of
    being a conductivity.
    """

    ix: int
    eps_r: float
    sigma: float
    mu_r: complex = 1 + 0j
    sigma_sets_im_epsc: bool = False


Nec5Ground = (
    Nec5FreeSpace | Nec5PerfectGround | Nec5SommerfeldGround | Nec5MininecGround
)


@dataclass(frozen=True)
class Nec5Source:
    """One ``EX``: kind 0 (voltage) or 4 (current), at a node, complex drive.

    Corpus: ``EX 4`` in 47 of 49 captures and ``EX 0`` in 2 — the model's
    source-type setting picks one.  Magnitude is always √2 (a 1 W
    normalization, |I|²/2 = 1) and the phase rides in the complex pair, so a
    phased array is several ``EX`` cards and no network at all.  Multiple
    cards parse here; what a solver does with them is a later unit's
    business.

    :attr:`end_code` is the fourth field: 0 in all 49 captures (EZNEC's own
    sign-of-the-node-field spelling, unread beyond that), or 1 / 2 —
    antennaknobs' own explicit end code (momwire#1092), the same
    (segment, end) pair its ``LD`` cards use (:class:`Nec5Load`).
    :attr:`printed_location` mirrors :class:`Nec5Load`'s field of the same
    name: ``abs`` of the written middle field, which is what the excitation
    table's ``SEG.`` column prints for an explicit-end card — the raw
    field, not the decoded node.
    """

    kind: int
    at: Nec5Node
    drive: complex
    end_code: int = 0
    printed_location: int = 0


@dataclass(frozen=True)
class Nec5Load:
    """One ``LD 0``, ``LD 1`` or ``LD 4``: a load at a node address.

    ``LD 4`` (fixed impedance) is 75 of 75 LUMPED loads in the 80-capture
    corpus — EZNEC reduces whatever the user entered to an impedance at the
    frequency before writing the deck, so no capture has ever carried
    ``LD 0`` or ``LD 1`` (series / parallel RLC).  antennaknobs' own NEC-5
    writer does (momwire#1085): its lumped-load repertoire is R+jX (LD 4)
    *and* an unevaluated series/parallel RLC (LD 0/1), the SAME two shapes
    the nec2 dialect's own ``_load_spec`` reads.  :attr:`spec` is that
    reused :class:`~momwire.deck.model.LoadSpec` — ``"fixed"`` for LD 4,
    ``"series"``/``"parallel"`` for LD 0/1 — kept SYMBOLIC here because a
    deck may write ``LD`` before ``FR`` (card order is not evaluation
    order); a solve stamps :meth:`~momwire.deck.model.LoadSpec.impedance`
    at the deck's own frequency, in :func:`~momwire.dropin.nec5._serve.serve`,
    the same seam the nec2 dialect's ``_lumped_loads`` does it in.

    :attr:`end_code` is the card's LDTAGT field (the manual's name, LD
    section): ``0`` is EZNEC's own spelling, where the node rides entirely
    in the SIGNED ``LDTAGF`` field (:meth:`_Nec5Parser._address`); ``1`` or
    ``2`` is antennaknobs' own spelling — an EXPLICIT end code, the same
    (segment, end) pair its ``_source_address`` uses to place an ``EX``
    card (momwire#1085 probe, verified against our licensed materials:
    ``LD 4,tag,5,1,R,X`` on a 9-segment wire solves bit-identical to
    ``LD 4,tag,4,0,R,X``, and ``LD 4,tag,1,1,R,X`` to EZNEC's own
    ``LD 4,tag,-1,0,R,X`` — end 1 of segment *s* is node *s-1*, end 2 is
    node *s*, both routed through :meth:`_Nec5Parser._load_address`).  This
    is NOT a range: the manual's LD section defines a discrete load as a
    single point (a range takes one LD card per element), and the same
    probe confirms it — an out-of-{0,1,2} LDTAGT still prints and solves
    as ONE load, not several.

    :attr:`printed_location` is what the ``STRUCTURE IMPEDANCE LOADING``
    table's FROM/THRU columns print — ``abs(LDTAGF)``, the RAW field, not
    the decoded node (0025 settles the ``LDTAGT == 0`` case: ``LD 4,1,-1``
    prints ``1  1``, matching ``abs(-1)``; the momwire#1085 probe settles
    the explicit-end case as the SAME rule, not the decoded node — segment
    5 end 1 decodes to node 4 but still prints ``5  5``).  The ``1.E+10``
    idiom — pinning a virtual wire's node open — is an ordinary load
    mechanically.
    """

    at: Nec5Node
    spec: LoadSpec
    end_code: int = 0
    printed_location: int = 0


@dataclass(frozen=True)
class Nec5Conductivity:
    """One ``LD 5``: wire conductivity — a MATERIAL property, not a lumped
    element (momwire's nec2 dialect states this in its own ``_ld5``
    docstring: spec, "a material property").

    Addressed by a SEGMENT RANGE ``(tag, from, thru)``, never through
    :meth:`_Nec5Parser._address`'s signed node addressing: an address names
    one endpoint of a connection, and a material spans a run of the
    structure.  :attr:`tag` ``== 0`` is EZNEC's whole-structure spelling —
    verified against our licensed materials on a field report's deck,
    ``LD 5,0,1,402,5.7471E+7,1.`` on a 402-segment single-wire model, read as
    the entire structure.  A nonzero tag names that wire alone.

    This dialect serves the whole structure (``tag`` 0, the range 1 to the
    deck's total segment count) and a whole wire (a nonzero ``tag``, the
    range 1 to that wire's own segment count) and no other range — see
    :meth:`_Nec5Parser._ld5`.  Each may be spelled EXPLICITLY (the field
    report's own ``1,402``) or as NEC's ``0,0`` "all segments" wildcard
    (measured against antennaknobs' own NEC-5 writer, which emits the
    wildcard rather than the explicit form); :attr:`segment_from` /
    :attr:`segment_thru` always hold the RESOLVED explicit range, because
    only that spelling has a licensed printout to say what the loading
    table prints for it, and the two spellings name the same range.
    """

    tag: int
    segment_from: int
    segment_thru: int
    sigma: float


@dataclass(frozen=True)
class Nec5TransmissionLine:
    """One ``TL``: two node endpoints, a line, and four shunt fields.

    :attr:`z0` keeps its SIGN: a negative characteristic impedance is NEC's
    crossed-line convention (the log-periodic's phase-reversal feeder emits
    ``TL 1,9,2,9,-490.0875,…``).  :attr:`length_m` is metres — EZNEC
    specifies line lengths in degrees in its own UI and resolves them to a
    physical length at each frequency before writing the deck.
    :attr:`shunt` is fields 3-6 as written: a shunt admittance per end, and
    the ``1.E+10`` spelling of a shorted stub.
    """

    end_a: Nec5Node
    end_b: Nec5Node
    z0: float
    length_m: float
    shunt: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @property
    def crossed(self) -> bool:
        """NEC's phase-reversal flag: the SIGN of ``Z0``, not its magnitude."""
        return self.z0 < 0.0


@dataclass(frozen=True)
class Nec5Network:
    """One ``NT``: two node endpoints and a reciprocal admittance matrix.

    The six reals are three complex Y entries, in card order Y11, Y12, Y22.
    Both ends frequently land on the virtual wire, making the card a pure
    circuit element; junction loads arrive this way too (W7EL's two parallel
    loads at a junction are ``NT 3,-1,4,1,.01,…`` and ``NT 3,-1,4,2,.005,…``,
    not ``LD`` cards at all), so an ordinary loaded model can still carry an
    ``NT``.
    """

    end_a: Nec5Node
    end_b: Nec5Node
    y11: complex
    y12: complex
    y22: complex


@dataclass(frozen=True)
class Nec5FarFieldRequest:
    """``RP 0`` — the pattern request, in the ``XNDA`` forms served.

    ``XNDA`` 1000 is the 2-D slice EZNEC's FF Plot asks for and 1001 the
    3-D form; 1003 is 4nec2's default (momwire#1503), printed as 1001 is,
    and 1002 prints the average-gain trailer with no rows.  The printout
    formats are the renderer's business, not this module's.

    The N digit (1 to 5) asks for a NORMALIZED GAIN table after the rows,
    and :attr:`gnor_db` is the card's tenth field, the normalization factor
    in dB that the table subtracts (0 normalises to the table's maximum).
    """

    n_theta: int
    n_phi: int
    xnda: int
    theta0_deg: float
    phi0_deg: float
    d_theta_deg: float
    d_phi_deg: float
    range_m: float = 0.0
    mode: int = 0
    gnor_db: float = 0.0


@dataclass(frozen=True)
class Nec5NearFieldRequest:
    """``NE`` / ``NH`` — near electric or magnetic field, on a rectangular
    or a spherical grid.

    Both cards are EZNEC's (momwire#513): ``NE`` arrived first (one capture
    at the defaults, ``NE 0,1,1,1,0.,0.,0.,0.,0.,0.``), and capture sitting 4
    falsified the premise that ``NH`` is never emitted — it costs one radio
    button in the Near Field Analysis dialog (capture 0111, antennaknobs
    PR #970), and its field layout is ``NE``'s.  All ten fields are
    recorded; :attr:`magnetic` is which card wrote them.

    :attr:`coordinates` picks how the three counts, starts and steps read
    (momwire#1257):

    ``0`` rectangular
        ``(X, Y, Z)`` in metres.
    ``1`` spherical
        ``(R, θ, φ)``: the range in metres, then the angle from the ZENITH
        (+z) in degrees, then the azimuth from +x toward +y in degrees, so
        the point is ``R·(sinθ cosφ, sinθ sinφ, cosθ)``.  NOT NEC-2's order,
        which puts φ second and θ third: this one was read off licensed
        NEC-5 printouts of decks we wrote, whose tables print the Cartesian
        point each ``(R, θ, φ)`` landed on — ``NE 1,1,1,1,10.,30.,60.,…``
        prints ``(2.5, 4.3301, 8.6603)``.  An elevation angle is ``90 − θ``.

    Either way the walk is the first coordinate fastest, then the second,
    then the third, and the printed table stays Cartesian.
    """

    coordinates: int
    counts: tuple[int, int, int]
    origin: Point
    step: Point
    magnetic: bool = False


@dataclass(frozen=True)
class Nec5ExecuteRequest:
    """``XQ`` — execute, no pattern requested.  ``XQ 0`` in every capture."""

    flag: int = 0


@dataclass(frozen=True)
class Nec5DistributedRLC:
    """One ``LD 2`` / ``LD 3``: a per-unit-length series or parallel RLC —
    a MATERIAL property like :class:`Nec5Conductivity`, not a lumped element
    (momwire#1088).

    Addressed by the SEGMENT RANGE ``(tag, from, thru)`` that ``LD 5`` uses,
    for the same reason and with the same two forms and two spellings each:
    ``tag`` 0 is the whole structure, a nonzero tag is that whole wire, and
    either may be written as the explicit full range or as NEC's ``0,0``
    wildcard.  :attr:`segment_from` / :attr:`segment_thru` always hold the
    RESOLVED explicit range.

    :attr:`spec` is the per-metre impedance itself.  Its CAPACITANCE is
    always 0: the card's own capacitance field is refused
    (:meth:`_Nec5Parser._ld23`) because NEC scales that one by the segment
    length rather than per unit length, so it is not a wire property.

    This is the shape antennaknobs writes.  Its NEC-5 exporter spells a
    jacketed wire's equivalent-radius pair (its issue #1523) as an
    ``LD 2,tag,0,0,0.,L',0.`` beside an ``LD 5`` for the conductivity —
    R and C zero, one per-metre inductance — which is why this card and
    that one have to compose rather than exclude each other.
    """

    tag: int
    segment_from: int
    segment_thru: int
    spec: DistributedRLC


Nec5Request = Nec5FarFieldRequest | Nec5NearFieldRequest | Nec5ExecuteRequest


@dataclass(frozen=True)
class Nec5Symmetry:
    """The reflection symmetry the deck's last ``GX`` declares (momwire#1669).

    The licensed engine prints a ``Reflection symmetry`` block under the
    structure counts when a deck carries a ``GX``, and every number in it is
    read off this (black box, nec5cl-simd-d0c1383, 2026-10-24):

    * :attr:`sections` is ``2 ** planes`` for the planes the LAST ``GX``
      fires — a second ``GX`` replaces the first's count rather than adding to
      it — except that the Z = 0 plane does not count over a ground (``GE``
      nonzero): ``GX 1 001`` there prints no block, ``GX 1 011`` two sections;
    * the basis functions in a section are the unknowns of the
      :attr:`block_wires` wires that ``GX`` copied, counted on their own (a
      node on the plane, which only a copy meets, is not theirs);
    * and the non-symmetric ones are whatever the whole structure has beyond
      ``sections`` times that: the plane nodes, and every wire a later card
      adds — ``GW``, ``GA``, a ``GM`` copy.  ``GS``, a ``GM`` move and the
      loads leave the block as it was.

    ``None`` on the deck when there is no ``GX`` or it leaves one section.
    """

    sections: int
    block_wires: int


@dataclass(frozen=True)
class Nec5Deck:
    """One EZNEC-emitted NEC-5 deck, in the dialect's own terms.

    Nothing here is converted into solver objects: a wire is still a tag and
    a segment count, a connection is still a favored wire and a node.  The
    units downstream of this one do the translation, and they need the deck
    as written to do it — the printout renderer echoes :attr:`comments` and
    the deck's cards verbatim, and the physics units need the favored wire
    intact.
    """

    comments: tuple[str, ...] = ()
    ce_text: str = ""
    # The deck exactly as it arrived.  The printout renderer echoes card
    # IMAGES — the fields as written, not as parsed — so it needs the text
    # this model was read from; keeping it here is what lets a served run be
    # `(deck, data)` rather than `(deck, text, data)`.
    source_text: str = ""
    wires: tuple[Nec5Wire, ...] = ()
    # Every geometry card before GE in deck order -- GW, GA, GH, GM, GX, GS --
    # as written: the printout's "Model definition commands" echo walks them
    # (momwire#1669; until then GW was the only one and was echoed off
    # `wires`, which a GM or GX copy now adds to without a card of its own).
    geometry_cards: tuple[Card, ...] = ()
    symmetry: Nec5Symmetry | None = None
    ge_flag: int = 0
    ge_second: int = -1
    # GE's third field (momwire#1488): nonzero asks for a ``.GMO`` geometry
    # file beside the printout, the file 4nec2's NEC-5 package reads its
    # SEGMENTATION DATA from; 0 (or absent) asks for none.
    geometry_file: bool = False
    ground: Nec5Ground = Nec5FreeSpace()
    sources: tuple[Nec5Source, ...] = ()
    loads: tuple[Nec5Load, ...] = ()
    # `LD 5` cards, in deck order, exactly as written — see
    # :class:`Nec5Conductivity`.  Kept separate from `loads` because a
    # conductivity is not a lumped element and the loading table prints it
    # with a different row shape (no node, a segment range instead).
    conductivities: tuple[Nec5Conductivity, ...] = ()
    # `LD 0/1/4` and `LD 5` cards, interleaved in DECK order — what the
    # loading table's row order actually follows (momwire#1085 probe,
    # verified against our licensed materials): a deck's rows print in the
    # order its LD cards were written, not grouped by type.  `loads` and
    # `conductivities` above are read for the SOLVE (a by-address lookup,
    # the resolved per-wire conductivity map); this tuple is read for the
    # PRINTOUT alone.
    load_cards: tuple[Nec5Load | Nec5Conductivity | Nec5DistributedRLC, ...] = ()
    # The RESOLVED per-wire conductivity a solver takes: `conductivities`
    # expanded to `{tag: sigma}` (the whole-structure form fanned out to
    # every wire declared by the time the `LD 5` card was read).  Derived
    # rather than parsed, so there is exactly one place — `_ld5` — that
    # decides what a card's range means.
    wire_conductivity: Mapping[int, float] = MappingProxyType({})
    # `LD 2` / `LD 3` cards in deck order, and their per-wire resolution —
    # `conductivities` / `wire_conductivity`'s twin, for the same reasons
    # (momwire#1088).
    distributed_rlc: tuple[Nec5DistributedRLC, ...] = ()
    wire_distributed_rlc: Mapping[int, DistributedRLC] = MappingProxyType({})
    transmission_lines: tuple[Nec5TransmissionLine, ...] = ()
    networks: tuple[Nec5Network, ...] = ()
    frequency_mhz: float | None = None
    # A stepping `FR` (momwire#1508): every frequency it asks for, in order,
    # the first being `frequency_mhz`. Empty for a one-frequency deck, which
    # is every deck EZNEC or SimNEC writes.
    frequencies_mhz: tuple[float, ...] = ()
    requests: tuple[Nec5Request, ...] = ()
    pq: int | None = None
    # PT's first field, last card winning (momwire#1669): -1 drops the
    # printout's Wire Currents table and nothing else, 0 prints it.  None
    # when the deck has no PT.
    pt: int | None = None

    def wire(self, tag: int) -> Nec5Wire | None:
        """The wire a tag names, or ``None``."""
        for w in self.wires:
            if w.tag == tag:
                return w
        return None


# --------------------------------------------------------------------------
# The vocabulary
# --------------------------------------------------------------------------

# The fifteen mnemonics observed across the capture corpus — fourteen from
# the original 49-capture study plus NH, which capture sitting 4 measured off
# one radio button (momwire#513, capture 0111) — plus the CM/CE comment
# framing, plus the six cards 4nec2's NEC-5 package writes and EZNEC does not:
# GA, GH, GM, GX and GS (geometry) and PT (momwire#1669, each measured on the
# licensed engine as a black box), plus CW, NEC-5's catenary (momwire#1697).  Anything outside this set refuses; the
# table below gives the ones a reader might plausibly send a reason of their
# own, and everything else falls through to the generic by-name refusal in
# `_Nec5Parser.card`.
_VOCABULARY = frozenset(
    {
        "CM",
        "CE",
        "GW",
        "GA",
        "GH",
        "CW",
        "GM",
        "GX",
        "GS",
        "GE",
        "GN",
        "GD",
        "EX",
        "LD",
        "TL",
        "NT",
        "FR",
        "PQ",
        "PT",
        "RP",
        "XQ",
        "NE",
        "NH",
        "EN",
    }
)

_REFUSED_BY_NAME = MappingProxyType(
    {
        # NEC geometry neither EZNEC nor 4nec2's NEC-5 package writes (GA, GH,
        # GM, GX and GS are served since momwire#1669).  Ignoring one would
        # mangle the geometry silently, which is the one outcome worse than a
        # refusal.
        "GR": "GR (cylindrical symmetry) is not part of this engine's nec5 dialect",
        "GC": "GC (tapered wire continuation) is not part of this engine's nec5 "
        "dialect",
        "GF": "GF (numerical Green's function) is not part of this engine's nec5 "
        "dialect",
        # SP is refused by SHAPE, not by name -- see `_classify_sp` and the
        # dispatch below. It is absent from this table deliberately.
        "SM": "SM (multiple-patch surface) is not part of this engine's nec5 dialect, "
        "which models wires only",
        "SC": "SC is not a NEC-5 command (it is the NEC-2/NEC-4 patch continuation); "
        "this deck is NEC-2 dialect",
        "CP": "CP (coupling request) is not part of this engine's nec5 dialect",
        "PL": "PL (plot request) is not part of this engine's nec5 dialect",
        "WG": "WG (NGF write request) is not part of this engine's nec5 dialect",
        "ZO": "ZO (impedance normalisation) is not part of this engine's nec5 dialect",
        "KH": "KH (interaction approximation limit) is not part of this engine's nec5 "
        "dialect",
        # Cards the nec2 dialect serves and this one does not.
        "EK": "EK (extended thin-wire kernel) is not part of this engine's nec5 "
        "dialect - EZNEC emits no kernel card",
        "IS": "IS (insulated sheath) is not part of this engine's nec5 dialect",
        "MP": "MP (multiprocessing hint) is not part of this engine's nec5 dialect",
        "SY": "SY (4nec2 symbolic variables) is not part of this engine's nec5 dialect",
        # NX is served, structure by structure, by `split_structures` (the
        # engine shell splits a stream before parsing). Reaching this table
        # means a caller handed a whole chained stream to `parse_nec5`, which
        # reads ONE structure.
        "NX": "NX (next structure) ends one structure and starts the next; "
        "parse_nec5 reads one structure, so split a chained stream with "
        "split_structures first",
    }
)

# A short card reads its missing trailing fields as 0, as the NEC-5 engine
# does (momwire 0.79.2: measured black-box on x13 against the same card with
# the fields written as zeros, for GW, GD, EX, TL, NT, FR, PQ, RP, NE, NH, LD
# 0/1/4/5 and GN 2 -- identical printouts every time; `Card.f` / `Card.i`
# already read an absent field as 0).  EZNEC's own writer omits fields too
# (its `RP 0 181 1 1000 90. 0. -1. 0. 0.`), so a short card is not a sign of
# a foreign deck.  One floor stays, GW's: a wire missing its radius reads it
# as 0, and the engine stops on it with an input data error.  GE's floor went
# with momwire#1698's batch (Dan AC6LA's 4nec2 decks carry a bare GE): the
# licensed NEC-5 reads a GE with no field as GE 0, echoes it as "GE 0 0" and
# prints the same results over a GN 2 ground as GE 0, 1 and -1 (probed
# black-box, nec5cl-simd-d0c1383).  A finite GN missing its permittivity is
# refused in `_gn`: the engine reads it as 0 and answers NaN.
_MIN_FIELDS = MappingProxyType({"GW": 9})
# A geometry card's fields its echo prints as integers (`_printout.
# _geometry_echo`): the tag and segment count, CW's ICAT and GM's ITS. Every
# card after GE echoes its first four (`_printout._card_echo`). The keys are
# the geometry cards, after each of which every wire is held to
# `wire_geometry_refusal`.
_ECHOED_INTEGERS = MappingProxyType(
    {
        "GW": (0, 1),
        "GA": (0, 1),
        "GH": (0, 1),
        "CW": (0, 1, 9),
        "GM": (0, 1, 8),
        "GX": (0, 1),
        "GS": (0, 1),
    }
)

# EX kinds the dialect emits: 4 (elementary current source) 47/49 captures,
# 0 (voltage source) 2/49.  Every other NEC excitation — incident plane
# waves, EX 5's current-slope discontinuity — is off-vocabulary here.
_EX_KINDS = frozenset({0, 4})

# The XNDA forms served: X = 1 (vertical / horizontal gains), N = 0 to 5
# (no normalized-gain table, or one of the five), D = 0 or 1 (power or
# directive gain), and averaging A = 0 to 3.
# EZNEC writes 1000 (2-D slice) and 1001 (3-D); 4nec2's Generate > Far Field
# writes 1003 by default (momwire#1503).  Measured black-box on the NEC-5
# engine (momwire#1503's captures): A = 3 prints exactly what A = 1 prints
# (the rows and the average-gain trailer), and A = 2 prints the heading and
# the trailer with no rows; D = 1 heads the rows DIRECTIVE GAINS and
# normalises them to the radiated power (the trailer unmoved).  X = 0 is
# refused: the clean-room NEC-5 build heads its gains MAJOR / MINOR while
# the licensed x13 prints X = 0 as X = 1, so the two black boxes disagree.
# N = 1 to 5 adds a NORMALIZED GAIN table after the pattern (major axis,
# minor axis, vertical, horizontal or total gain), read off licensed x13
# printouts of synthetic decks (tests/fixtures/rp_normalized_gain/); the
# public NEC-2 user's manual names the five.  N = 6 to 9 is no table NEC
# defines.
_RP_XNDA = frozenset(
    1000 + 100 * n + 10 * d + a for n in range(6) for d in (0, 1) for a in range(4)
)


def _stepped_frequencies(
    first: float, step: float, count: int, *, multiplicative: bool
) -> tuple[float, ...]:
    """A stepping ``FR``'s frequencies: ``count`` of them from ``first``, each
    the previous one plus ``step`` or times ``step``.  Accumulated one step at
    a time, as NEC-2 steps its frequency loop, rather than ``first + n*step``:
    the two differ in the last bit, and the loop's value is the one NEC
    solves at."""
    out = [float(first)]
    for _ in range(count - 1):
        out.append(out[-1] * step if multiplicative else out[-1] + step)
    return tuple(out)


def _rp_xnda_refusal(xnda: int) -> str:
    """The sentence for an ``RP 0`` whose XNDA this engine does not print:
    which digit asks for what, and what to set instead (4nec2 writes these
    from its Generate > Far Field window's Expert settings)."""
    served = (
        "this engine prints XNDA 1NDA: vertical and horizontal gains (X = 1), "
        "no normalized-gain table or NEC's major axis, minor axis, vertical, "
        "horizontal or total one (N = 0 to 5), power or directive gain "
        "(D = 0 or 1), and averaging A = 0 to 3"
    )
    if not 0 <= xnda <= 9999:
        return f"RP 0 with XNDA {xnda} is not an XNDA this engine reads; {served}"
    x, n, d = xnda // 1000, xnda // 100 % 10, xnda // 10 % 10
    asks = []
    if x == 0:
        asks.append("major / minor axis gains (X = 0)")
    elif x != 1:
        asks.append(f"output format X = {x}")
    if n > 5:
        asks.append(f"normalization N = {n}, which NEC does not define")
    if d not in (0, 1):
        asks.append(f"gain type D = {d}")
    if not asks:
        asks.append(f"averaging A = {xnda % 10}")
    return (
        f"RP 0 with XNDA {xnda} asks for {' and '.join(asks)}, which this engine "
        f"does not print; {served}.  In 4nec2, set Generate > Far Field's Expert "
        f"settings to X = 1 (vertical / horizontal)"
    )


_SP_SPHERE = (
    "SP (sphere) is not part of this engine's nec5 dialect, which models wires only"
)
_SP_PATCH = (
    "SP in its NEC-2/NEC-4 surface-patch form is not legal NEC-5 syntax "
    "(NEC-5's SP is a sphere); this deck is NEC-2 dialect"
)


def _sp_field_tokens(card: Card) -> list[str]:
    """The card's fields as WRITTEN, not as parsed.

    `Card` keeps only floats, and the classifier below needs to know whether a
    field was spelled `2` or `2.0` -- integral values are not integer literals.
    Tokenised exactly as `parse_card` does, fused first field included, so a
    deck this reader accepts cannot tokenise differently here.
    """
    tokens = card.raw.strip().replace(",", " ").split()
    if not tokens:
        return []
    head = tokens[0]
    if len(head) > 2 and head[:2].isalpha() and head[2] in _FUSED_FIELD_START:
        tokens = [head[:2], head[2:], *tokens[1:]]
    return tokens[1:]


def _is_int_literal(token: str) -> bool:
    return token.lstrip("+-").isdigit()


def _classify_sp(card: Card) -> str:
    """`"sphere"` for NEC-5's SP, `"patch"` for the NEC-2/NEC-4 one.

    The two cards share a mnemonic and nothing else, which is why refusing
    either by the other's name misleads (momwire#1022).

      NEC-2/NEC-4:  ``SP I1 I2 F1 .. F6``  -- two integers (I2 = patch shape
                    0..3) then real coordinates, at most 8 fields.
      NEC-5:        ``SP ITAG NTH NPH IALT X0 Y0 Z0 RAD TH1 TH2 PH1 PH2``
                    -- FOUR integers, two of them patch-edge counts (>= 1),
                    then eight reals with radius > 0.

    So fields 3 and 4 are integer counts in NEC-5 and real coordinates in
    NEC-2: a decimal point or exponent in either settles it on sight, and when
    both are integer literals the field count and a positive radius do. The
    manual's Example 4 card, ``SP 0 0 .1 .05 .05 0. 0.``, is a patch on sight.

    Reused from antennaknobs' corpus translator (`_classify_sp` in
    `scripts/nec5_corpus/nec5_corpus.py`), where it was derived from the NEC-5
    Users Manual's SP layout and measured against the manual's own examples.
    Adapted only to this `Card` API, which parses fields to float eagerly.
    """
    tokens = _sp_field_tokens(card)
    if len(tokens) < 8 or not all(_is_int_literal(t) for t in tokens[:4]):
        return "patch"
    if card.i(1) < 1 or card.i(2) < 1 or card.f(7) <= 0:
        return "patch"
    return "sphere"


def _complex(card: Card, k: int) -> complex:
    return complex(card.f(k), card.f(k + 1))


# --------------------------------------------------------------------------
# The parser
# --------------------------------------------------------------------------


# What a parser attribute may hold besides lists and dicts of cards
# (`_Nec5Parser.clone`): values no card handler can change in place.
_IMMUTABLE_STATE = (str, int, float, bool, type(None))


def _frozen(value) -> bool:
    """A frozen dataclass instance (a ground card's value)."""
    params = getattr(type(value), "__dataclass_params__", None)
    return params is not None and params.frozen


class _Nec5Parser:
    """A straight-line reader: cards accumulate, the deck comes out at the end.

    No execute-card state machine, unlike :class:`~momwire.deck._nec2.
    _Nec2Parser`.  EZNEC writes one request card per deck and launches the
    engine once per frequency point (capture study, "Sweep protocol"), so
    there is one operating point in an EZNEC deck and nothing for a group
    to separate.  A stepping ``FR`` (momwire#1508) is a list of frequencies
    for that one run, not a group, so it needs no state machine either.
    Requests are collected in a tuple anyway, because the
    grammar allows more than one and silently dropping the second would be
    the wrong kind of quiet.
    """

    def __init__(self) -> None:
        self.comments: list[str] = []
        self.ce_text: str | None = None
        self.wires: list[Nec5Wire] = []
        self._by_tag: dict[int, Nec5Wire] = {}
        # tags more than one GW carries, in the order they repeat (momwire#1695)
        self._repeated_tags: dict[int, None] = {}
        self.geometry_cards: list[Card] = []
        # The last GX's plane code (its I2) and how many wires it copied
        # (momwire#1669); `deck` turns them into a `Nec5Symmetry`.
        self._gx_code: int | None = None
        self._gx_block: int = 0
        self.ge_flag: int | None = None
        self.ge_second: int = -1
        # The connection tolerance, relative to the element length at a node:
        # NEC-5's default until a geometry-section `TL` card (momwire#2426)
        # names another.
        self.join_fraction: float = _JOIN_FRACTION
        self.geometry_file: bool = False
        # Free space until a ground card says otherwise.  Every one of the 49
        # captures carries exactly one GN or GD, so this default is armor
        # rather than a hot path.
        self.ground: Nec5Ground = Nec5FreeSpace()
        self.sources: list[Nec5Source] = []
        self.loads: list[Nec5Load] = []
        self.conductivities: list[Nec5Conductivity] = []
        # LD 0/1/4, LD 5 and LD 2/3 cards, interleaved in DECK order regardless of
        # type -- what the printout's loading table walks (momwire#1085
        # probe, verified against our licensed materials: a deck mixing
        # `LD 4`, `LD 0`, `LD 5`, `LD 1` in that order prints its four rows
        # in that same order, not grouped by type).  `loads` and
        # `conductivities` above stay separate too -- `wire_conductivity`'s
        # resolution and the by-address load lookup each want one type
        # only -- so this is a THIRD list, not a replacement.
        self._load_cards: list[Nec5Load | Nec5Conductivity | Nec5DistributedRLC] = []
        self.distributed_rlc: list[Nec5DistributedRLC] = []
        self.lines: list[Nec5TransmissionLine] = []
        self.networks: list[Nec5Network] = []
        self.frequency_mhz: float | None = None
        self.frequencies_mhz: tuple[float, ...] = ()
        self.requests: list[Nec5Request] = []
        self.pq: int | None = None
        self.pt: int | None = None
        self._saw_en = False

    # -- addressing --------------------------------------------------------

    def _address(self, card: Card, k: int) -> Nec5Node:
        """Fields ``k``/``k+1`` of ``card`` as a :class:`Nec5Node`, EZNEC's
        own sign-of-the-node-field spelling.

        Every connection card is built on this address (capture study,
        "Signed node addressing spans four cards"): ``TL`` and ``NT`` read
        it directly, twice each, because their field layout has no room
        left for anything else — the field right after one address's node
        is the NEXT address's tag (``TL``'s and ``NT``'s own field counts
        match NEC-2's card exactly: two two-field addresses back to back,
        then the card's own data), so momwire#1092 could not give either
        card antennaknobs' explicit-end spelling.  ``EX`` and ``LD`` instead
        go through :meth:`_end_coded_address`, which reads a third field
        no ``TL``/``NT`` field position offers and falls back to this
        method when that field is 0.
        """
        tag = card.i(k)
        written = card.i(k + 1)
        if written == -1:
            node = 0
        elif written == 0:
            # Node 0 needs the -1 spelling precisely because 0 is not
            # available: a zero segment field means "all" elsewhere in NEC.
            raise DeckError(
                f"{card.mnemonic} addresses node 0 of tag {tag} as a literal 0; "
                f"this dialect spells node 0 (the wire's end-1 boundary) as -1, "
                f"and a zero connection field is not a node"
            )
        elif written < 0:
            # Every negative value in all 49 captures is exactly -1, as the
            # node-0 encoding predicts.  No other negative has ever been
            # observed, so its meaning is unknown and this engine will not
            # guess at one.
            raise DeckError(
                f"{card.mnemonic} addresses node {written} of tag {tag}: -1 is the "
                f"only negative node spelling in this dialect (it means node 0, the "
                f"wire's end-1 boundary) and no other negative value appears in any "
                f"captured deck"
            )
        else:
            node = written
        wire = self._by_tag.get(tag)
        if wire is None:
            raise DeckError(
                f"{card.mnemonic} names tag {tag}, which no GW card in this deck "
                f"declares"
            )
        if node > wire.segment_count:
            raise DeckError(
                f"{card.mnemonic} addresses node {node} of tag {tag}, whose "
                f"{wire.segment_count} segments give it nodes 0 to "
                f"{wire.segment_count}; there is no node past the end of a wire"
            )
        return Nec5Node(tag=tag, node=node)

    def _end_coded_address(
        self,
        card: Card,
        k: int,
        *,
        field_name: str,
        range_note: str = "",
        any_end_code: bool = False,
    ) -> tuple[Nec5Node, int]:
        """Fields ``k``/``k+1``/``k+2`` of a connection card as a
        :class:`Nec5Node` plus the value a printout echoes for it.

        Shared by ``LD`` (momwire#1085) and ``EX`` (momwire#1092) — the two
        connection cards whose field layout has a THIRD field free after the
        address, because each carries exactly one address.  ``TL`` and
        ``NT`` carry two addresses each and have no such field (see
        :meth:`_address`'s docstring), so they never call this.

        Two spellings of the same three fields, distinguished by the field
        at ``k+2`` (the manual's name for ``LD``'s copy of it is LDTAGT):

        ``k+2 == 0`` — EZNEC's own spelling.  The node rides entirely in the
        SIGNED field at ``k+1``, so this is exactly :meth:`_address` on the
        same two fields, unchanged: every captured ``LD 4`` and every
        captured ``EX`` (all 49 write 0 there) keeps its decoded node and
        its refusal wording byte for byte.

        ``k+2 in (1, 2)`` — antennaknobs' own spelling.  The field selects
        the END of the segment the field at ``k+1`` names — the SAME
        (segment, end) pair antennaknobs' ``_source_address`` writes for
        every discrete load AND every excitation.  Verified against our
        licensed materials (momwire#1085 probe, on ``LD``): on a 9-segment
        wire, ``…,5,1,…`` (segment 5, end 1) solves bit-identical to
        ``…,4,0,…`` (node 4), and ``…,1,1,…`` (segment 1, end 1) to EZNEC's
        own ``…,-1,0,…`` (node 0) — so end 1 of segment *s* is node *s-1*
        and end 2 is node *s*.  ``range_note`` lets a caller add its own
        card-specific reason this is a single point, never a range.

        The second return value is what a printout's address column prints:
        ``abs(card.i(k + 1))``, the field as written, not the decoded node
        — the momwire#1085 probe's loading-table rows print ``5  5`` for
        segment 5 end 1 (node 4), and the momwire#1092 probe's excitation
        rows the same way (this module's ``_ex``).

        ``any_end_code`` is ``LD``'s wider reading (momwire#1891), measured
        black box on licensed NEC-5 (``tests/fixtures/ld_end_code_1891/``):
        a nonzero field other than 1 reads as end 2, and the middle field's
        SIGN is ignored once the field is nonzero (``…,-3,2,…`` is node 3,
        ``…,-3,1,…`` node 2).  ``EX`` keeps the strict reading: licensed
        NEC-5 rejects an ``EX`` whose field is 3.
        """
        end_code = card.i(k + 2)
        if end_code == 0:
            return self._address(card, k), abs(card.i(k + 1))
        if any_end_code:
            return self._any_end_code_address(card, k, end_code, field_name)
        if end_code not in (1, 2):
            raise DeckError(
                f"{card.mnemonic} carries {end_code} in its {field_name} "
                f"field; this dialect serves 0 (EZNEC's own sign-of-the-"
                f"node-field spelling) and 1 or 2 (antennaknobs' explicit "
                f"end code: {field_name} selects the end of the segment "
                f"the middle field names) -- no other value is observed or "
                f"documented" + range_note
            )
        tag = card.i(k)
        segment = card.i(k + 1)
        if segment <= 0:
            raise DeckError(
                f"{card.mnemonic} names segment {segment} with an explicit "
                f"end code ({end_code}); the middle field is a positive "
                f"element number once {field_name} selects the end "
                f"explicitly, and antennaknobs' own writer never emits "
                f"anything else"
            )
        wire = self._by_tag.get(tag)
        if wire is None:
            raise DeckError(
                f"{card.mnemonic} names tag {tag}, which no GW card in this "
                f"deck declares"
            )
        if segment > wire.segment_count:
            raise DeckError(
                f"{card.mnemonic} addresses segment {segment} of tag {tag}, "
                f"which has {wire.segment_count} segments"
            )
        node = segment if end_code == 2 else segment - 1
        return Nec5Node(tag=tag, node=node), segment

    def _load_address(self, card: Card, k: int) -> tuple[Nec5Node, int]:
        """Fields ``k``/``k+1``/``k+2`` of an ``LD`` card (LDTAG, LDTAGF,
        LDTAGT) — :meth:`_end_coded_address` under the manual's own name
        for the third field, with the reason this is never a range spelled
        out for ``LD`` specifically: the manual's LD section defines a
        discrete load as a single point, and a range is one ``LD`` card per
        element.
        """
        return self._end_coded_address(
            card,
            k,
            field_name="LDTAGT",
            range_note=", and a discrete load is one point, never a range "
            "(a range is one LD card per element)",
            any_end_code=True,
        )

    def _any_end_code_address(
        self, card: Card, k: int, end_code: int, field_name: str
    ) -> tuple[Nec5Node, int]:
        """A nonzero end code read as licensed NEC-5 reads it on ``LD``
        (momwire#1891): 1 is end 1 of segment ``|LDTAGF|`` (node
        ``|LDTAGF| - 1``), every other nonzero value end 2 (node
        ``|LDTAGF|``), and the loading table prints ``|LDTAGF|``.  Still ONE
        load: ``LD 4,1,5,7`` solves as ``LD 4,1,5,2``, never as a range.

        A zero middle field is refused (licensed NEC-5 stops on it), and so
        is a segment past the wire's end (licensed NEC-5 runs it as no load
        at all, an answer with no meaning)."""
        tag = card.i(k)
        written = card.i(k + 1)
        if written == 0:
            raise DeckError(
                f"{card.mnemonic} names segment 0 with {end_code} in its "
                f"{field_name} field; once {field_name} is nonzero the middle "
                f"field is an element number, and NEC-5 refuses 0 there"
            )
        segment = abs(written)
        wire = self._by_tag.get(tag)
        if wire is None:
            raise DeckError(
                f"{card.mnemonic} names tag {tag}, which no GW card in this "
                f"deck declares"
            )
        if segment > wire.segment_count:
            raise DeckError(
                f"{card.mnemonic} addresses segment {segment} of tag {tag}, "
                f"which has {wire.segment_count} segments"
            )
        node = segment - 1 if end_code == 1 else segment
        return Nec5Node(tag=tag, node=node), segment

    # -- geometry ----------------------------------------------------------

    def _gw(self, card: Card) -> None:
        tag = card.i(0)
        self.geometry_cards.append(card)
        if tag in self._by_tag:
            # EZNEC numbers its wires 1..N, one GW each; 4nec2's decks can
            # repeat a tag (momwire#1695).  Probed black-box on the licensed
            # NEC-5: a node address on the tag counts along the FIRST wire
            # carrying it, and a tag-wide load (LD 5 on the tag) reaches every
            # one.  `_by_tag` keeps the first; `deck` refuses the shapes whose
            # downstream reading is keyed by tag (see `_repeated_tag_refusal`).
            self._repeated_tags[tag] = None
        segments = card.i(1)
        if segments < 1:
            raise DeckError(
                f"GW tag {tag} asks for {segments} segments; a wire needs at least 1"
            )
        wire = Nec5Wire(
            tag=tag,
            segment_count=segments,
            end1=(card.f(2), card.f(3), card.f(4)),
            end2=(card.f(5), card.f(6), card.f(7)),
            radius=card.f(8),
        )
        self.wires.append(wire)
        self._by_tag.setdefault(tag, wire)

    # -- the geometry cards 4nec2 writes (momwire#1669) -------------------
    #
    # Each reads as the licensed engine reads it, measured as a black box on
    # nec5cl-simd-d0c1383 (2026-10-24, the probes and printouts under
    # tests/fixtures/nec5_4nec2_cards_1669).  A GA or GH is ONE wire of its
    # segment count, bent; GM, GX and GS act on the wires declared so far.

    def _open_geometry(self, card: Card) -> None:
        if self.ge_flag is not None:
            raise DeckError(
                f"{card.mnemonic} arrives after GE; GE closes the geometry "
                f"section, so every geometry card comes before it"
            )
        self.geometry_cards.append(card)

    def _reindex(self) -> None:
        """``_by_tag`` rebuilt from ``wires``, the first wire carrying a tag
        first (momwire#1695)."""
        self._by_tag = {}
        for w in self.wires:
            self._by_tag.setdefault(w.tag, w)

    def _repeated_tag_refusal(self) -> str | None:
        """Why this deck's repeated tags are not served, or ``None``.

        Two readings downstream answer in tags rather than in wires: the
        z = 0 crossing split (``_serve._plane_crossings``) and the phantom-
        node test a TL or NT card brings (``_serve._phantom_tags``).  A tag
        two wires share would cross them, so those shapes refuse by name
        until each is probed and keyed by wire.  Over free space there is no
        plane to cross, and z < 0 is ordinary geometry."""
        for tag in self._repeated_tags:
            carriers = [w for w in self.wires if w.tag == tag]
            if self.lines or self.networks:
                why = "a TL or NT card"
            elif not isinstance(self.ground, Nec5FreeSpace) and any(
                min(p[2] for p in (w.end1, w.end2, *w.path)) < 0.0 for w in carriers
            ):
                why = f"a wire carrying tag {tag} below the ground at z = 0"
            else:
                continue
            return (
                f"GW declares tag {tag} on more than one wire; this engine's nec5 "
                f"dialect serves a repeated tag as the licensed NEC-5 reads it (an "
                f"address on the tag names the first wire carrying it, a tag-wide "
                f"load every one) in a deck with no TL or NT card and no such wire "
                f"below a ground, and this deck has {why}"
            )
        return None

    def _add_wire(self, wire: Nec5Wire, card: Card) -> None:
        """A wire a GA, GH, GM or GX card made, under the GW tag rule."""
        if wire.tag in self._by_tag:
            raise DeckError(
                f"{card.mnemonic} gives a wire tag {wire.tag}, which another wire "
                f"already carries; this engine's nec5 dialect gives each wire its "
                f"own tag, because a node address names one wire's segment "
                f"boundary and a tag group has no single wire to count along (a "
                f"GM or GX with a tag increment of 0 copies every wire onto its "
                f"own tag)"
            )
        self.wires.append(wire)
        self._by_tag[wire.tag] = wire

    def _bent(self, card: Card, vertices, radius: float) -> Nec5Wire:
        points = tuple(tuple(float(c) for c in v) for v in vertices)
        return Nec5Wire(
            tag=card.i(0),
            segment_count=card.i(1),
            end1=points[0],
            end2=points[-1],
            radius=radius,
            path=points,
        )

    def _ga(self, card: Card) -> None:
        """``GA ITG NS RADA ANG1 ANG2 RAD``: NEC-2's arc in the XZ plane, the
        chord between each pair of its ``NS + 1`` vertices one element.  The
        licensed engine's segment centres and lengths are these chords' (probe
        a1-a5), and it reads a sweep of 360 degrees as a closed loop."""
        self._open_geometry(card)
        self._add_wire(self._bent(card, arc_vertices(card, "nec5"), card.f(5)), card)

    def _cw(self, card: Card) -> None:
        """``CW ITG NS X1 Y1 Z1 X2 Y2 Z2 RAD ICAT RHM ZM``: a catenary between
        two points, the chord between each pair of its ``NS + 1`` vertices one
        element.  The vertices are :func:`momwire.deck._nec4.
        catenary_vertices`, the curve both licensed engines build (probes
        c1-c5: the same segment count and catenary length on each)."""
        self._open_geometry(card)
        self._add_wire(self._bent(card, catenary_vertices(card), card.f(8)), card)

    def _gh(self, card: Card) -> None:
        """``GH ITG NS TURNS ZLEN HR1 HR2 WR1 WR2``: NEC-4.2's reading of the
        card, not NEC-2's — F1 is the number of turns, F5 and F6 the wire
        radius at the two ends (probes h1-h8: F7 and any field after it change
        nothing, a thicker F5/F6 moves Z, and zero turns stops the engine on a
        zero-length element).  The vertices are :func:`momwire.deck._nec4.
        helix_vertices`, and one radius serves the whole wire, so a GH whose
        two wire radii differ refuses: a tapered wire is two radii on one tag,
        which this dialect's one-radius wire cannot carry."""
        self._open_geometry(card)
        n, turns = card.i(1), card.f(2)
        r1, r2, w1, w2 = card.f(4), card.f(5), card.f(6), card.f(7)
        if n < 1:
            raise DeckError(f"GH segment count must be >= 1, got {n}")
        if turns == 0.0:
            raise DeckError(
                "GH with zero turns has no length: this engine's nec5 dialect "
                "reads F1 as the number of turns, as NEC-5 does, and NEC-5 stops "
                "on a zero-length element"
            )
        if r1 <= 0.0 or r2 <= 0.0:
            raise DeckError(
                f"GH needs a positive helix radius at both ends (F3, F4), got "
                f"{r1:g} and {r2:g}"
            )
        if w1 <= 0.0 or w2 <= 0.0:
            raise DeckError(
                f"GH needs a positive wire radius at both ends (F5, F6), got "
                f"{w1:g} and {w2:g}; this engine's nec5 dialect reads NEC-5's GH "
                f"(turns, length, two helix radii, two wire radii), not NEC-2's"
            )
        if w1 != w2:
            raise DeckError(
                f"GH with two wire radii ({w1:g} and {w2:g}, F5 and F6) tapers "
                f"its wire along the helix; this engine's nec5 dialect gives a "
                f"wire one radius, so it serves a GH whose two wire radii are equal"
            )
        self._add_wire(self._bent(card, helix_vertices(card), w1), card)

    def _moved(self, wire: Nec5Wire, xf, tag: int) -> Nec5Wire:
        end1, end2 = tuple(xf(wire.end1)), tuple(xf(wire.end2))
        path = tuple(tuple(xf(p)) for p in wire.path)
        if path:
            end1, end2 = path[0], path[-1]
        return Nec5Wire(
            tag=tag,
            segment_count=wire.segment_count,
            end1=end1,
            end2=end2,
            radius=wire.radius,
            path=path,
        )

    def _gm(self, card: Card) -> None:
        """``GM ITGI NRPT ROX ROY ROZ XS YS ZS ITS``: rotate about X, Y, then Z
        and translate the wires from the first one tagged ``ITS`` to the last
        (all of them for ``ITS`` 0).  NRPT 0 moves them in place and STILL adds
        ``ITGI`` to their tags (probe q1/q6: after ``GM 5 0 ..`` tag 1 answers
        as tag 6 and no longer as tag 1); NRPT > 0 leaves them and adds NRPT
        copies, each the transform of the one before, its tags ``ITGI`` higher
        (m2-m7).  A tag ITS that no wire carries stops the engine (q9)."""
        self._open_geometry(card)
        extra = [k for k in range(9, len(card.values)) if card.f(k) != 0.0]
        if extra:
            raise DeckError(
                f"GM carries {card.f(extra[0]):g} in field {extra[0] + 1}; this "
                f"engine's nec5 dialect reads GM's nine fields (ITGI, NRPT, three "
                f"rotations, three translations, ITS) and nothing after them"
            )
        itgi, nrpt = card.i(0), card.i(1)
        its = int(card.f(8) + 0.5)
        if nrpt < 0:
            raise DeckError(f"GM asks for {nrpt} copies; NRPT is 0 or more")
        first = 0
        if its > 0:
            first = next((k for k, w in enumerate(self.wires) if w.tag == its), -1)
            if first < 0:
                raise DeckError(
                    f"GM starts its block at tag {its} (ITS), which no wire "
                    f"before it carries"
                )
        xf = gm_transform(card)

        def tag_of(wire: Nec5Wire) -> int:
            return wire.tag + itgi if wire.tag != 0 else 0

        block = self.wires[first:]
        if nrpt == 0:
            del self.wires[first:]
            self._reindex()
            for wire in block:
                self._add_wire(self._moved(wire, xf, tag_of(wire)), card)
            return
        for _ in range(nrpt):
            block = [self._moved(wire, xf, tag_of(wire)) for wire in block]
            for wire in block:
                self._add_wire(wire, card)

    def _gx(self, card: Card) -> None:
        """``GX ITX IXYZ``: reflect every wire so far in Z = 0, then Y = 0,
        then X = 0, each plane the I2 digit names (100 X, 010 Y, 001 Z), the
        tag increment doubling after each — NEC-2's order and numbering (probe
        y2: tags 1-8 are the identity, then Z, Y, YZ, X, XZ, XY, XYZ).  A copy
        keeps its original's node order (x1/x2).  An element lying in a plane
        or crossing it stops the engine (x5), and refuses here."""
        self._open_geometry(card)
        code = card.i(1)
        if code not in _GX_CODES:
            raise DeckError(
                f"GX carries {code} as its plane code; this engine's nec5 dialect "
                f"reads one digit per plane, 0 or 1 (100 X = 0, 010 Y = 0, 001 "
                f"Z = 0), as 4nec2 writes it"
            )
        flags = (
            (2, code % 10, "Z = 0"),
            (1, (code // 10) % 10, "Y = 0"),
            (0, (code // 100) % 10, "X = 0"),
        )
        increment = card.i(0)
        self._gx_code = code
        self._gx_block = len(self.wires)
        for axis, flag, plane in flags:
            if not flag:
                continue
            images = []
            for wire in self.wires:
                nodes = wire.path or (wire.end1, wire.end2)
                for a, b in zip(nodes[:-1], nodes[1:], strict=True):
                    e1, e2 = a[axis], b[axis]
                    if abs(e1) + abs(e2) <= 1.0e-5 or e1 * e2 < -1.0e-6:
                        raise DeckError(
                            f"GX reflects tag {wire.tag} in the {plane} plane, "
                            f"which the wire lies in or crosses; its image would "
                            f"land on the wire itself, and NEC-5 stops on it "
                            f"(GEOMETRY DATA ERROR)"
                        )

                def mirror(p, axis=axis):
                    q = list(p)
                    q[axis] = -q[axis]
                    return q

                tag = wire.tag + increment if wire.tag != 0 else 0
                images.append(self._moved(wire, mirror, tag))
            for image in images:
                self._add_wire(image, card)
            increment *= 2

    def _gs(self, card: Card) -> None:
        """``GS 0 0 XSCALE``: scale every coordinate and every wire radius by
        XSCALE (probe s4: GS 0.5 answers the hand-halved deck to every printed
        digit).  The engine reads no tag range — ``GS 2 2 2`` answers ``GS 0 0
        2`` exactly (s1/s2), so the two integer fields are echoed and
        otherwise ignored, as NEC-5 ignores them."""
        self._open_geometry(card)
        factor = card.f(2)
        if factor <= 0.0:
            raise DeckError(
                f"GS scales by {factor:g}; this engine's nec5 dialect serves a "
                f"positive scale factor"
            )

        def scale(p):
            return [c * factor for c in p]

        scaled = [
            Nec5Wire(
                tag=w.tag,
                segment_count=w.segment_count,
                end1=tuple(scale(w.end1)),
                end2=tuple(scale(w.end2)),
                radius=w.radius * factor,
                path=tuple(tuple(scale(p)) for p in w.path),
            )
            for w in self.wires
        ]
        self.wires = scaled
        self._reindex()

    def _ge(self, card: Card) -> None:
        """``GE <ground-flag>[,<segment-check-flag>]``.

        NEC-2's ``GE`` takes one field; this dialect's normally carries a
        second, and it is ``-1`` in every EZNEC capture (capture study,
        "``GE`` takes a second parameter") — NEC-5's own flag for whether it
        runs its geometry segment check (illegal intersections, thin-wire
        violations), which EZNEC always asks it to skip.  Its value has no
        bearing on the solve, so it is recorded and not interpreted.

        A one-field ``GE`` also parses (momwire#1116): two of Mike WA7ARK's
        AutoEZ-side files carry a bare ``GE 0`` rather than EZNEC's own
        ``GE 0,-1``, NEC-5 accepts it and takes its own default for the
        missing flag, and ``card.i(1)`` already reads a missing field as 0 —
        the same default, so no separate "absent" sentinel is needed.

        A third field asks for a geometry file (momwire#1488): ``GE 0 0 1``
        is how 4nec2's NEC-5 package asks the engine to write
        ``<printout stem>.GMO`` (nodes, then elements), which it rebuilds its
        SEGMENTATION DATA table from.  Absent or 0 asks for nothing; ANY
        nonzero value asks for the same file.  That last rule is measured, not
        guessed: Ward AE6TY's port (76.7), the one engine that writes the file
        and the reference for its layout, writes it and solves for every
        nonzero value tried (Windows-builder sitting, 2026-10-15).  A C++
        reader (#1479) reads the field the same way.
        """
        self.ge_flag = card.i(0)
        self.ge_second = card.i(1)
        self.geometry_file = card.i(2) != 0

    # -- ground ------------------------------------------------------------
    #
    # LAST GROUND CARD WINS.  Measured, scored matrix "Probe family 1" item 5:
    # `GN 1` then `GD` -> MININEC; `GD` then `GN 1` -> perfect; `GD` then
    # `GN 0` -> Sommerfeld; `GN 0` then `GD` -> MININEC; two `GD`s -> the
    # second.  There is NO NEC-2-style merge of GD into a GN environment in
    # this dialect, so neither handler below reads the ground already in
    # force.  EZNEC emits exactly one ground card per deck, so this is
    # refusal-grammar armor rather than a hot path.

    def _mu(self, card: Card) -> complex:
        """A ground card's trailing complex relative permeability.

        Per the Users Manual and measured in probe family 1: the trailing
        pair is μr, it moves the far field only (Z is pinned throughout),
        and omitted or zero behaves as 1.  EZNEC always writes ``1.,0.``.
        A non-unity μr refuses loudly — momwire has no magnetic ground, and
        running one as if it were free of magnetization would be a wrong
        answer rather than a refusal.
        """
        mu = _complex(card, 6)
        if mu == 0j:
            mu = 1 + 0j
        if mu != 1 + 0j:
            raise DeckError(
                f"{card.mnemonic} asks for a ground of relative permeability "
                f"{mu.real:g}{mu.imag:+g}j; this engine has no magnetic ground and "
                f"serves mu_r = 1 only (EZNEC writes 1.,0. on every ground card it "
                f"emits)"
            )
        return mu

    def _sommerfeld_file(self, card: Card) -> None:
        """Validate ``GN`` 0/2's optional trailing Sommerfeld-table filename.

        NEC-5 writes ``NOFILE`` there to skip writing the table (the licensed
        binary accepts it — momwire#1084); EZNEC's own ``GN`` cards carry no
        file token at all.  So a bare card and one naming ``NOFILE`` describe
        the same ground: the token is validated here and then dropped —
        never stored on :class:`Nec5SommerfeldGround` — which is what makes
        the two parse identically.  Any OTHER name refuses, in the ``_mu``
        refusal's tone: this engine computes its own Sommerfeld solution and
        never had a table to skip writing under a different name.
        """
        trailer = card.trailer
        if trailer is None or trailer == "NOFILE":
            return
        raise DeckError(
            f"GN names a Sommerfeld-table file {trailer}; this engine computes "
            f"its own Sommerfeld solution and serves only NOFILE, the name NEC-5 "
            f"takes to skip writing the table"
        )

    def _refuse_file_trailer(self, card: Card, code: int) -> None:
        """``GN -1`` / ``GN 1`` carry no media payload and so no file field.

        A trailing token on either is not silently accepted just because the
        shared tokenizer now parses one for ``GN`` (momwire#1084) — only a
        finite ground (``GN 0`` / ``GN 2``) has a Sommerfeld table to name.
        """
        if card.trailer is not None:
            raise DeckError(
                f"GN {code} carries a trailing token {card.trailer}; only a "
                f"finite ground (GN 0 / GN 2) carries the Sommerfeld-table file "
                f"field"
            )

    def _gn(self, card: Card) -> None:
        code = card.i(0)
        if code == -1:
            self._refuse_file_trailer(card, code)
            self.ground = Nec5FreeSpace()
            return
        if code == 1:
            self._refuse_file_trailer(card, code)
            self.ground = Nec5PerfectGround()
            return
        if code in (0, 2):
            # GN 2 is the NEC-4-compatible spelling; probe family 1 measured
            # it identical to GN 0 to every printed digit.  EZNEC emits only
            # GN 0, but the spelling is recorded so a byte-gated printout can
            # echo the card the deck actually wrote.
            if len(card.values) < 5:
                raise DeckError(
                    f"GN {code} carries {len(card.values)} fields; a finite "
                    f"ground needs its relative permittivity (field 5): the "
                    f"NEC-5 engine reads a missing one as 0 and answers NaN"
                )
            self._sommerfeld_file(card)
            self.ground = Nec5SommerfeldGround(
                eps_r=card.f(4),
                sigma=card.f(5),
                mu_r=self._mu(card),
                spelling=code,
            )
            return
        raise DeckError(
            f"GN type {code} is not part of this engine's nec5 dialect, which serves "
            f"GN -1 (free space), GN 1 (perfect), and GN 0 / GN 2 (finite ground, "
            f"Sommerfeld solution)"
        )

    def _gd(self, card: Card) -> None:
        """A bare ``GD`` — the MININEC-type ground.

        Field layout is this dialect's, NOT NEC-2's (whose ``GD`` is a cliff:
        a second radial medium with distances and heights).  Here I1 is a
        cancel flag, I2-I4 are ignored, F1/F2 are ε and σ and F3/F4 are the
        complex μr.  No code is shared with
        :meth:`~momwire.deck._nec2._Nec2Parser._gd`, deliberately.
        """
        ix = card.i(0)
        if ix == -1:
            # Measured: `GD -1` cancels the GD ground and the deck answers as
            # free space.  Its media fields are then moot, so they are not
            # validated — including the mu refusal, which would be a false
            # refusal on a ground that is not there.
            self.ground = Nec5FreeSpace()
            return
        sigma = card.f(5)
        self.ground = Nec5MininecGround(
            ix=ix,
            eps_r=card.f(4),
            sigma=sigma,
            mu_r=self._mu(card),
            # Measured: a negative sigma sets Im(epsilon_c) directly rather
            # than being a conductivity (equivalent at the matched value).
            sigma_sets_im_epsc=sigma < 0.0,
        )

    # -- excitation, loading, networks -------------------------------------

    def _ex(self, card: Card) -> None:
        """``EX <type>,<tag>,<segment>,<end-code>,<Re drive>[,<Im drive>]``.

        EZNEC writes both drive fields. SimNEC's NEC-5 writer leaves the
        imaginary one off (``EX 0 1 11 0 1.000000e+00``), and the licensed
        NEC-5 reads the blank as exactly 0: momwire#1230 measured the
        five-field deck's printout identical to the explicit ``0.0`` deck's,
        timing lines aside, while ``0.5`` there prints V = 1+j0.5, so the
        field is live and the default is 0. ``card.f(5)`` already reads a
        missing field as 0, so ``_complex`` needs no special case.
        """
        kind = card.i(0)
        if kind not in _EX_KINDS:
            raise DeckError(
                f"EX type {kind} is not part of this engine's nec5 dialect, which "
                f"serves EX 4 (elementary current source) and EX 0 (voltage source) "
                f"- the two EZNEC's source-type setting picks between"
            )
        drive = _complex(card, 4)
        if kind == 0 and drive == 0:
            # NEC-5 (x13) drives a zero-volt voltage source at 1 V: the Moxon
            # deck's `EX 0 1 18 2 0 0` prints V = 1.0 and the 1 V impedance
            # (momwire#1041). A zero current source (EX 4) was not measured,
            # so its fields stay as written.
            drive = 1 + 0j
        at, printed_location = self._end_coded_address(
            card, 1, field_name="EX's own end-code field"
        )
        self.sources.append(
            Nec5Source(
                kind=kind,
                at=at,
                drive=drive,
                end_code=card.i(3),
                printed_location=printed_location,
            )
        )

    def _ld(self, card: Card) -> None:
        kind = card.i(0)
        if kind == 5:
            self._ld5(card)
            return
        if kind in (2, 3):
            self._ld23(card)
            return
        if kind not in (0, 1, 4):
            raise DeckError(
                f"LD type {kind} is not part of this engine's nec5 dialect, whose "
                f"loading is LD 0 / LD 1 (series / parallel RLC, evaluated to an "
                f"impedance at the deck's own frequency - momwire#1085), LD 2 / "
                f"LD 3 (per-unit-length RLC - momwire#1088), LD 4 (fixed "
                f"impedance) or LD 5 (wire conductivity)"
            )
        at, printed_location = self._load_address(card, 1)
        end_code = card.i(3)
        if kind == 4:
            spec = LoadSpec("fixed", r=card.f(4), x=card.f(5))
            is_noop = spec.r == 0.0 and spec.x == 0.0
        else:
            rlc = "series" if kind == 0 else "parallel"
            why = ld_rlc_refusal(rlc, card.f(4), card.f(5), card.f(6))
            if why is not None:
                raise DeckError(why)
            spec = LoadSpec(rlc, r=card.f(4), l=card.f(5), c=card.f(6))
            is_noop = spec.r == 0.0 and spec.l == 0.0 and spec.c == 0.0
        if is_noop:
            # A zero-valued load is a no-op: it is stamped in SERIES with the
            # wire, which is already a perfect conductor there, so Z=0 changes
            # nothing.  The nec2 dialect's own `_load_spec` drops the same
            # shape for the same reason; unobserved on this dialect (every
            # captured LD 4 and antennaknobs' own writer carry a nonzero R,
            # X, L or C), so this is armor, not a hot path.
            return
        load = Nec5Load(
            at=at, spec=spec, end_code=end_code, printed_location=printed_location
        )
        self.loads.append(load)
        self._load_cards.append(load)

    def _wire_boundaries(self) -> tuple[list[int], list[int]]:
        """Each declared wire's first and last ABSOLUTE segment number, in
        declaration order — the numbering NEC's tag-0 cards address."""
        starts, ends, at = [], [], 1
        for wire in self.wires:
            starts.append(at)
            at += wire.segment_count
            ends.append(at - 1)
        return starts, ends

    def _wires_in_absolute_range(self, first: int, last: int) -> list[int]:
        """The tags whose whole segment span lies inside absolute ``first``
        to ``last`` — what a tag-0 material card resolved by
        :meth:`_material_range` actually covers (momwire#1096)."""
        starts, ends = self._wire_boundaries()
        return [
            wire.tag
            for wire, a, b in zip(self.wires, starts, ends)
            if first <= a and b <= last
        ]

    def _material_range(
        self, card: str, what: str, tag: int, first: int, last: int
    ) -> tuple[int, int]:
        """The RESOLVED explicit segment range of a MATERIAL card.

        Two forms, each with two SPELLINGS: ``tag`` 0 spans the WHOLE
        STRUCTURE and a nonzero ``tag`` spans that WHOLE WIRE alone, and
        either range may be written EXPLICITLY (1 to the segment count) or
        as NEC's ordinary ``0,0`` "all segments" WILDCARD.  Anything else
        refuses by name: no partial range has a captured or written
        precedent, and a material is a property of a whole conductor.

        Shared by :meth:`_ld5` and :meth:`_ld23` rather than written twice
        (momwire#1088).  ``card`` names the caller's card in the refusal and
        ``what`` names what it sets, so each hears its own message back; the
        RULE is one.
        """
        if tag == 0:
            total = sum(wire.segment_count for wire in self.wires)
            if (first, last) == (0, 0):
                return 1, total
            # An ABSOLUTE segment span, accepted when it is aligned to wire
            # boundaries: EZNEC's whole-structure spelling stops before its
            # virtual wires (momwire#1096's field report writes 1..271 on a
            # 273-segment deck whose wire 4 is the two-segment virtual anchor),
            # so "whole structure" means every CONDUCTOR, not every wire. A
            # span that splits a wire still refuses: a material is a property
            # of a whole conductor.
            starts, ends = self._wire_boundaries()
            if first in starts and last in ends and first <= last:
                return first, last
            raise DeckError(
                f"{card} addresses tag 0 (whole structure) segments {first} to "
                f"{last}, which does not start and end on wire boundaries (this "
                f"deck's wires span {', '.join(f'{a}-{b}' for a, b in zip(starts, ends))}); "
                f"this engine serves the full range 1 to {total}, NEC's ordinary "
                f"``0,0`` wildcard, or a run of whole wires (EZNEC's own spelling "
                f"stops before its virtual wires, momwire#1096) - a span that "
                f"splits a wire has no captured or written precedent"
            )
        wire = self._by_tag.get(tag)
        if wire is None:
            raise DeckError(
                f"{card} names tag {tag}, which no GW card in this deck declares"
            )
        if (first, last) == (0, 0):
            return 1, wire.segment_count
        if first != 1 or last != wire.segment_count:
            raise DeckError(
                f"{card} addresses tag {tag} segments {first} to {last}; wire "
                f"{tag} has {wire.segment_count} segments and this engine's "
                f"{what} covers whole wires only, the full "
                f"range 1 to {wire.segment_count} or the ``0,0`` wildcard "
                f"for it"
            )
        return first, last

    def _ld23(self, card: Card) -> None:
        """``LD 2,tag,from,thru,R,L,C`` / ``LD 3,...`` — a per-unit-length
        series or parallel RLC (momwire#1088).

        A MATERIAL, not a lumped element: Z'(w) [Ohm/m] joins the conductor's
        internal impedance and the jacket's inductance in the one per-wire sum
        :func:`~momwire._wire_loading.series_impedance_per_wire` builds, which
        is why this card takes :meth:`_material_range` — ``LD 5``'s range rule
        — rather than :meth:`_address`'s single-point node addressing.  The
        terms ADD, so an ``LD 2`` and an ``LD 5`` on one wire compose.

        This is what antennaknobs' own NEC-5 writer emits for a jacketed wire
        (its issue #1523): ``LD 2,tag,0,0,0.,L',0.`` beside an ``LD 5`` for
        the conductivity — the equivalent-radius pair, a larger radius on the
        ``GW`` and the inductance that enlarging it would otherwise remove.
        R and C are ``0.`` there, and that is the shape with a consumer.

        **The CAPACITANCE field refuses**, on both dialects and for the same
        measured reason — see
        :meth:`momwire.deck._nec2._Nec2Parser._ld23`, which carries the
        measurement.  Briefly: NEC scales that field BY the segment length
        instead of per unit length, so it is a property of the deck's
        segmentation rather than of the wire, and it cannot cross a seam that
        four different testing schemes read.
        """
        kind = card.i(0)
        name = f"LD {kind}"
        tag, first, last = card.i(1), card.i(2), card.i(3)
        r, l, c = card.f(4), card.f(5), card.f(6)  # noqa: E741 — NEC's field name
        if c != 0.0:
            raise DeckError(
                f"{name} asks for a capacitance of {c:g} in its per-unit-length "
                f"RLC, which this engine does not serve: NEC scales that field "
                f"BY the segment length rather than per unit length (measured on "
                f"nec2c and against our licensed materials), so the wire's "
                f"per-metre impedance would carry a 1/(jw C d^2) term that "
                f"changes when the deck is re-segmented - the resistance and "
                f"inductance fields ARE per unit length and are served "
                f"(momwire#1088)"
            )
        if r < 0.0 or l < 0.0:
            raise DeckError(
                f"{name} asks for a negative per-unit-length "
                f"{'resistance' if r < 0.0 else 'inductance'} ({r:g}, {l:g}); a "
                f"passive distributed loading is non-negative and this engine "
                f"refuses it at the card rather than let an unobserved value "
                f"reach the solver"
            )
        first, last = self._material_range(
            name, "per-unit-length RLC", tag, first, last
        )
        if r == 0.0 and l == 0.0:
            # A card byte-identical to omitting it, AFTER the range rule so
            # a zero-valued card is still held to the same addressing —
            # the opposite order to the nec2 dialect's, whose no-op test
            # comes first because its cell rule can refuse a card NEC would
            # have honoured.  There is no cell here.
            return
        card_record = Nec5DistributedRLC(
            tag=tag,
            segment_from=first,
            segment_thru=last,
            spec=DistributedRLC("series" if kind == 2 else "parallel", r=r, l=l),
        )
        self.distributed_rlc.append(card_record)
        self._load_cards.append(card_record)

    def _ld5(self, card: Card) -> None:
        """``LD 5,tag,from,thru,sigma[,mu]`` — wire conductivity.

        NOT routed through :meth:`_address`: a material spans a RANGE, and
        ``_address``'s LD 4 branch already requires the fourth field to be a
        single point (0).  ``tag`` and the range are read directly, mirroring
        :meth:`momwire.deck._nec2._Nec2Parser._ld5`'s own field layout
        (``tag, first, last, sigma``) less that dialect's cell-symmetry
        widening — this one's vocabulary has no ``GX``/``GR`` at all, so
        there is no cell to widen into.

        Two forms, each with two SPELLINGS: ``tag`` 0 spans the WHOLE
        STRUCTURE and a nonzero ``tag`` spans that WHOLE WIRE alone, and
        either range may be written EXPLICITLY (1 to the segment count —
        momwire#1082's field report, ``LD 5,0,1,402,…`` on a 402-segment
        single wire, verified against our licensed materials) or as NEC's
        ordinary ``0,0`` "all segments" WILDCARD — measured against
        antennaknobs' own NEC-5 writer, which emits ``LD 5 0 0 0 sigma``
        for a whole-structure conductivity and the nonzero-tag form the
        same way for a single wire.  Both spellings are resolved to the
        explicit range before being recorded, since only the explicit form
        has a licensed printout to say what the table prints for it.
        Neither form has a PARTIAL-range precedent in any capture or
        writer, so a range that is not the full explicit range or the
        wildcard refuses rather than guesses which segments were meant —
        the same restriction ``_Nec2Parser._ld5`` places on its own ranged
        form.

        Field 6 (mu, relative permeability) is a bare real here, unlike a
        ground card's trailing COMPLEX pair — ``wire_internal_impedance``
        has no permeability parameter (it hard-codes vacuum permeability),
        so a value other than 1 would be silently modelled as copper; this
        engine refuses it instead.  Omitted (the field short) or written 0
        both read as the unstated 1 — antennaknobs' own writer spells it
        ``0.`` rather than omitting it, so this is a measured spelling and
        not only an inferred one — the same "absent means default" the LD
        4 branch above does NOT get (its R/X pair is never optional).
        """
        tag, first, last = card.i(1), card.i(2), card.i(3)
        sigma = card.f(4)
        if sigma <= 0.0:
            # `Card.f` reads a missing field as 0.0, which would otherwise
            # read as a legal-looking zero conductivity rather than the
            # short card it is; refusing here catches that too, and refuses
            # a written negative the same way `wire_internal_impedance`
            # would refuse it far downstream, in the solve rather than at
            # the card that caused it.
            raise DeckError(
                f"LD 5 asks for a conductivity of {sigma:g} S/m; a material's "
                f"conductivity must be positive (`wire_internal_impedance`, "
                f"which this value eventually reaches, refuses the same way) "
                f"and this engine refuses it at the card rather than let an "
                f"unobserved value reach the solver"
            )
        mu = card.f(5) or 1.0
        if mu != 1.0:
            raise DeckError(
                f"LD 5 asks for a relative permeability of {mu:g}; this engine's "
                f"wire internal-impedance model has no permeability parameter "
                f"(`wire_internal_impedance` hard-codes vacuum permeability) and "
                f"refuses a non-unity value rather than silently modelling it as "
                f"copper"
            )
        first, last = self._material_range(
            "LD 5", "per-wire conductivity", tag, first, last
        )
        conductivity = Nec5Conductivity(
            tag=tag, segment_from=first, segment_thru=last, sigma=sigma
        )
        self.conductivities.append(conductivity)
        self._load_cards.append(conductivity)

    def _geometry_tl(self, card: Card) -> None:
        """``TL 0 0 TNODE`` before ``GE`` -- the connection tolerance (momwire#2426).

        Before ``GE`` NEC-5's ``TL`` is not a transmission line: its third
        field is the relative tolerance within which two wire ends are one
        node, a fraction of the length of the segments at the node (default
        ``1e-4``, :data:`_JOIN_FRACTION`).  The card may stand anywhere in the
        geometry section, applies to the whole geometry, and a later one
        replaces an earlier one (licensed NEC-5, black box on invented decks,
        ``tests/fixtures/geometry_tl_2426``).  After ``GE`` it is the
        transmission-line card, as ever (:meth:`_tl`).
        """
        card.i(0)
        card.i(1)
        tnode = card.f(2)
        if not math.isfinite(tnode):
            raise DeckError(
                f"geometry tolerance card TL needs a finite TNODE (field 3, the "
                f"connection tolerance as a fraction of the segment length at a "
                f"node), got {tnode:g}; before GE, TL is the tolerance card, not a "
                f"transmission line"
            )
        if tnode > _MAX_TNODE:
            raise DeckError(
                f"geometry tolerance card TL asks for a tolerance of {tnode:g} "
                f"times the segment length, which leaves an element with no edge "
                f"length: NEC-5 stops on it, reporting that the edge length of an "
                f"element is zero after applying the tolerance"
            )
        self.geometry_cards.append(card)
        # A missing, zero or negative TNODE is NEC-5's default (licensed NEC-5,
        # black box: a 5e-5 m gap on 1 m segments still joins under each).
        self.join_fraction = tnode if tnode > 0.0 else _JOIN_FRACTION

    def _tl(self, card: Card) -> None:
        end_a = self._address(card, 0)
        end_b = self._address(card, 2)
        z0 = card.f(4)
        if z0 == 0.0:
            raise DeckError(
                "TL with a zero characteristic impedance is not a transmission line; "
                "Z0 must be nonzero, and its SIGN - not its magnitude - is what "
                "selects a crossed line"
            )
        self.lines.append(
            Nec5TransmissionLine(
                end_a=end_a,
                end_b=end_b,
                z0=z0,
                length_m=card.f(5),
                shunt=(card.f(6), card.f(7), card.f(8), card.f(9)),
            )
        )

    def _nt(self, card: Card) -> None:
        self.networks.append(
            Nec5Network(
                end_a=self._address(card, 0),
                end_b=self._address(card, 2),
                y11=_complex(card, 4),
                y12=_complex(card, 6),
                y22=_complex(card, 8),
            )
        )

    # -- requests ----------------------------------------------------------

    def _fr(self, card: Card) -> None:
        """``FR`` — one frequency, or a stepped list of them (momwire#1508).

        EZNEC and SimNEC never step: a sweep is one process launch per point,
        each with a freshly regenerated deck (capture study, "Sweep
        protocol"), so their decks always carry ``FR 0,1,0,0,<MHz>``.  A deck
        written by hand, or by a front end that hands the engine a whole
        sweep, may step.  The list is NEC-2's: ``I2`` frequencies starting at
        ``F``, each the last plus ``dF`` (``I1`` 0) or the last times ``dF``
        (``I1`` 1), accumulated step by step as NEC-2 does; ``I2`` of 1 or
        less is one frequency, as it always was here.  The licensed NEC-5
        reads the card the same way (probed black-box,
        ``tests/fixtures/eznec_fr_step_1508``).
        """
        n = card.i(1)
        self.frequency_mhz = card.f(4)
        if n <= 1:
            self.frequencies_mhz = ()
            return
        stepping = card.i(0)
        if stepping not in (0, 1):
            raise DeckError(
                f"FR stepping type {stepping} is not one NEC defines; 0 steps "
                f"the frequency by adding the increment and 1 by multiplying "
                f"by it"
            )
        self.frequencies_mhz = _stepped_frequencies(
            card.f(4), card.f(5), n, multiplicative=stepping == 1
        )

    def _rp(self, card: Card) -> None:
        mode = card.i(0)
        if mode != 0:
            raise DeckError(
                f"RP mode {mode} is not part of this engine's nec5 dialect, which "
                f"serves RP 0 (the normal far-field request) alone"
            )
        xnda = card.i(3)
        if xnda not in _RP_XNDA:
            raise DeckError(_rp_xnda_refusal(xnda))
        self.requests.append(
            Nec5FarFieldRequest(
                mode=mode,
                n_theta=max(card.i(1), 1),
                n_phi=max(card.i(2), 1),
                xnda=xnda,
                theta0_deg=card.f(4),
                phi0_deg=card.f(5),
                d_theta_deg=card.f(6),
                d_phi_deg=card.f(7),
                range_m=card.f(8),
                gnor_db=card.f(9),
            )
        )

    def _ne(self, card: Card) -> None:
        """``NE`` and ``NH`` — one field layout, one handler, one flag.

        Capture 0111 (momwire#513) pinned ``NH`` as ``NE``'s exact twin: the
        Near Field Analysis dialog's E/H radio button picks the mnemonic and
        nothing else about the card moves.

        The first field is the grid's coordinate system, rectangular (0) or
        spherical (1) — EZNEC writes ``NE 1`` when its user enters the grid
        in spherical form, and SimNEC's ``NearField("p", …)`` asks for the
        same thing (momwire#1257).  Anything else refuses by name.
        """
        coordinates = card.i(0)
        if coordinates not in (0, 1):
            raise DeckError(
                f"{card.mnemonic} coordinate system {coordinates} is not one "
                f"this engine reads; the grid is rectangular (0: X, Y, Z in "
                f"metres) or spherical (1: R in metres, then theta from the "
                f"zenith and phi from +x, in degrees)"
            )
        self.requests.append(
            Nec5NearFieldRequest(
                coordinates=coordinates,
                counts=(max(card.i(1), 1), max(card.i(2), 1), max(card.i(3), 1)),
                origin=(card.f(4), card.f(5), card.f(6)),
                step=(card.f(7), card.f(8), card.f(9)),
                magnetic=card.mnemonic == "NH",
            )
        )

    def _pq(self, card: Card) -> None:
        """``PQ`` — accepted and recorded; serving it is U4's business.

        Every captured printout carries a ``Wire Charge Densities`` block
        under ``PQ 0`` (all ten byte-gate fixtures; the header is mixed-case,
        which briefly hid it from the scored matrix's first pass), so unlike
        the nec2 dialect — which refuses charge requests — this seam owes the
        block: charge density is a readout from the solved current,
        q = -(1/jω) dI/ds.  The parser records the value; the physics unit
        answers it.
        """
        self.pq = card.i(0)

    def _pt(self, card: Card) -> None:
        """``PT``, as 4nec2's NEC-5 package writes it for its ItsHF requests
        (momwire#1669, #1650).  On the licensed engine ``PT -1`` drops the
        Wire Currents table and changes nothing else — Z is the same with and
        without it — and ``PT 0`` prints the table as a deck with no PT does;
        the last PT card wins (probe p5).  Every other form refuses: ``PT 2 1
        3 5`` prints no table at all there (p3), which is not NEC-2's reading
        and not one this seam has a printout for."""
        flag = card.i(0)
        rest = [card.i(k) for k in (1, 2, 3)]
        if flag not in (-1, 0) or (flag == 0 and any(rest)):
            raise DeckError(
                f"PT {flag} {rest[0]} {rest[1]} {rest[2]} is not served by this "
                f"engine's nec5 dialect, which reads PT -1 (no Wire Currents "
                f"table, as 4nec2's NEC-5 package writes it) and PT 0 (the table, "
                f"as with no PT)"
            )
        self.pt = flag

    # -- the loop ----------------------------------------------------------

    def feed(self, text: str) -> None:
        self.feed_lines(text.splitlines())
        self.close()

    def feed_lines(self, lines) -> None:
        """Read ``lines`` (no terminators) as the next lines of the deck.

        Split out of :meth:`feed` so that several decks sharing their leading
        lines can read those once (:func:`parse_nec5_shared`): reading a
        deck's lines in two calls is reading them in one."""
        if self._saw_en:
            return
        for line in lines:
            card = parse_card(line)
            if card is None:
                continue
            if card.mnemonic == "EN":
                # EN terminates; anything after it is not this deck.
                self._saw_en = True
                break
            self.card(card)

    def clone(self) -> _Nec5Parser:
        """An independent parser in exactly this one's state.

        Every attribute is a list or dict of immutable cards (frozen
        dataclasses, strings) or an immutable value, so copying the
        containers is a full copy; anything else is refused rather than
        shared, which is what keeps one deck's cards out of another's."""
        other = _Nec5Parser.__new__(_Nec5Parser)
        for name, value in self.__dict__.items():
            kind = type(value)
            if kind is list:
                value = list(value)
            elif kind is dict:
                value = dict(value)
            elif kind is tuple and all(isinstance(v, _IMMUTABLE_STATE) for v in value):
                pass  # a stepping FR's frequencies (momwire#1508)
            elif not (isinstance(value, _IMMUTABLE_STATE) or _frozen(value)):
                raise TypeError(f"parser state {name!r} is a {kind.__name__}")
            other.__dict__[name] = value
        return other

    def close(self) -> None:
        """The end of the text: refuse a deck that never reached ``EN``."""
        if not self._saw_en:
            # A divergence from the nec2 front-end, on purpose: `_nec2.feed`
            # closes a deck at EOF whether or not a terminator arrived,
            # because NEC's own reader does.  This seam serves EZNEC, which
            # writes EN on all 49 captures, and a deck that stops early is a
            # truncated file rather than a short deck — the failure mode the
            # fault-injection table showed EZNEC cannot diagnose for itself.
            raise DeckError(
                "deck has no EN card; every deck EZNEC writes terminates with one, "
                "so a deck that ends without EN is truncated"
            )

    def card(self, card: Card) -> None:
        if card.mnemonic == "CM":
            if self.ce_text is not None:
                raise DeckError(
                    "CM appears after the CE that closed the comment block; a deck's "
                    "comment cards are its first cards, and the printout echoes them "
                    "as one block"
                )
            self.comments.append(card.text)
            return
        if card.mnemonic == "CE":
            if self.ce_text is not None:
                raise DeckError("CE appears twice; one CE closes a comment block")
            # Bare in all 49 captures, but the card carries free text in NEC
            # and the renderer echoes whatever was written.
            self.ce_text = card.text
            return
        if self.ce_text is None:
            raise DeckError(
                f"{card.mnemonic} arrives before any CE card; a deck's comment block "
                f"must be closed by CE before its first data card"
            )
        if card.mnemonic == "SP":
            # Refused either way -- this engine models wires only -- but by the
            # right name: NEC-5's SP is a sphere, and a NEC-2-form patch card
            # in a deck handed to a NEC-5 reader is a DIALECT error. Stock
            # NEC5CL reads such a card as a sphere and silently solves without
            # the box (momwire#1022, from the manual's Example 4).
            raise DeckError(_SP_SPHERE if _classify_sp(card) == "sphere" else _SP_PATCH)
        if (message := _REFUSED_BY_NAME.get(card.mnemonic)) is not None:
            raise DeckError(message)
        if card.mnemonic not in _VOCABULARY:
            raise DeckError(
                f"{card.mnemonic} is not a card in this engine's nec5 dialect, whose "
                f"vocabulary is the fifteen mnemonics EZNEC emits (GW, GE, GN, GD, "
                f"EX, LD, TL, NT, FR, PQ, RP, XQ, NE, NH, EN), the six 4nec2's "
                f"NEC-5 package adds (GA, GH, GM, GX, GS, PT) and CW"
            )
        minimum = _MIN_FIELDS.get(card.mnemonic)
        if minimum is not None and (written := len(card.values)) < minimum:
            raise DeckError(
                f"{card.mnemonic} carries {written} "
                f"{'field' if written == 1 else 'fields'} and needs at least "
                f"{minimum}"
            )
        if card.mnemonic == "GW" and (why := gw_field_refusal(card)) is not None:
            raise DeckError(why)
        # The printout echoes these fields as integers (`_printout.
        # _geometry_echo`, `_card_echo`), whether or not this reader reads
        # them, so each is read here first: `Card.i` refuses a NaN or an
        # infinity by card and field rather than fail in the echo.
        for k in _ECHOED_INTEGERS.get(
            card.mnemonic, () if self.ge_flag is None else range(4)
        ):
            card.i(k)
        if card.mnemonic == "TL" and self.ge_flag is None:
            self._geometry_tl(card)
            return
        handler = {
            "GW": self._gw,
            "GA": self._ga,
            "GH": self._gh,
            "CW": self._cw,
            "GM": self._gm,
            "GX": self._gx,
            "GS": self._gs,
            "GE": self._ge,
            "GN": self._gn,
            "GD": self._gd,
            "EX": self._ex,
            "LD": self._ld,
            "TL": self._tl,
            "NT": self._nt,
            "FR": self._fr,
            "RP": self._rp,
            "NE": self._ne,
            "NH": self._ne,
            "PQ": self._pq,
            "PT": self._pt,
        }.get(card.mnemonic)
        if handler is not None:
            n_before = len(self.wires)
            handler(card)
            if card.mnemonic in _ECHOED_INTEGERS:
                # The wires the card built or moved (`_nec2_geometry.
                # _appends_only`, momwire#1929): a card that only appends left
                # the earlier wires as the card before it passed them.
                fresh = n_before if _appends_only(card) else 0
                for wire in self.wires[fresh:]:
                    why = wire_geometry_refusal(
                        card.mnemonic,
                        wire.tag,
                        (wire.end1, wire.end2, *wire.path),
                        wire.radius,
                    )
                    if why is not None:
                        raise DeckError(why)
            return
        assert card.mnemonic == "XQ"  # the vocabulary's remainder
        self.requests.append(Nec5ExecuteRequest(flag=card.i(0)))

    # -- the deck ----------------------------------------------------------

    def _resolved_conductivity(self) -> Mapping[int, float]:
        """``conductivities`` fanned out to ``{tag: sigma}``, one entry per
        wire — what :func:`~momwire.dropin.nec5._serve._solver_for` reads.

        A later ``LD 5`` overwrites an earlier one on the same wire, LAST
        CARD WINS, the same rule every other last-one-standing state in this
        parser follows (the ground cards' own comment: "LAST GROUND CARD
        WINS"); no capture has two, so this is armor rather than a hot path.
        """
        resolved: dict[int, float] = {}
        for card in self.conductivities:
            if card.tag == 0:
                # The wires inside the written span (momwire#1096): EZNEC's
                # whole-structure card stops before its virtual wires.
                for tag in self._wires_in_absolute_range(
                    card.segment_from, card.segment_thru
                ):
                    resolved[tag] = card.sigma
            else:
                resolved[card.tag] = card.sigma
        return MappingProxyType(resolved)

    def _resolved_distributed_rlc(self) -> Mapping[int, DistributedRLC]:
        """``distributed_rlc`` fanned out to ``{tag: spec}``, one entry per
        wire — :meth:`_resolved_conductivity`'s twin, same LAST CARD WINS
        rule (momwire#1088)."""
        resolved: dict[int, DistributedRLC] = {}
        for card in self.distributed_rlc:
            if card.tag == 0:
                for tag in self._wires_in_absolute_range(
                    card.segment_from, card.segment_thru
                ):
                    resolved[tag] = card.spec
            else:
                resolved[card.tag] = card.spec
        return MappingProxyType(resolved)

    def deck(self, source_text: str = "") -> Nec5Deck:
        if self.ge_flag is None:
            raise DeckError(
                "deck has no GE card; GE closes the geometry section and carries the "
                "ground flag, and EZNEC writes one on every deck"
            )
        why = self._repeated_tag_refusal()
        if why is not None:
            raise DeckError(why)
        return Nec5Deck(
            comments=tuple(self.comments),
            ce_text=self.ce_text or "",
            source_text=source_text,
            wires=_joined(self.wires, self.join_fraction),
            geometry_cards=tuple(self.geometry_cards),
            symmetry=self._symmetry(),
            ge_flag=self.ge_flag,
            ge_second=self.ge_second,
            geometry_file=self.geometry_file,
            ground=self.ground,
            sources=tuple(self.sources),
            loads=tuple(self.loads),
            conductivities=tuple(self.conductivities),
            load_cards=tuple(self._load_cards),
            wire_conductivity=self._resolved_conductivity(),
            distributed_rlc=tuple(self.distributed_rlc),
            wire_distributed_rlc=self._resolved_distributed_rlc(),
            transmission_lines=tuple(self.lines),
            networks=tuple(self.networks),
            frequency_mhz=self.frequency_mhz,
            frequencies_mhz=self.frequencies_mhz,
            requests=tuple(self.requests),
            pq=self.pq,
            pt=self.pt,
        )

    def _symmetry(self) -> Nec5Symmetry | None:
        """The last GX as the printout's symmetry block reads it — see
        :class:`Nec5Symmetry`.  A Z = 0 reflection over a ground puts the
        copy below the ground plane, where the licensed engine's own counts
        are ones this seam does not reproduce (probe y14: 22 elements and 32
        unknowns), so it refuses rather than print a block it cannot match."""
        code = self._gx_code
        if code is None:
            return None
        planes = [(code // 100) % 10, (code // 10) % 10]
        if code % 10:
            if self.ge_flag:
                raise DeckError(
                    f"GX reflects the structure in the Z = 0 plane over a ground "
                    f"(GE {self.ge_flag}); the copy lands below the ground plane, "
                    f"which this engine's nec5 dialect does not serve as a "
                    f"reflection - write the buried wires as GW cards"
                )
            planes.append(1)
        sections = 2 ** sum(1 for p in planes if p)
        if sections == 1:
            return None
        return Nec5Symmetry(sections=sections, block_wires=self._gx_block)


# GX's plane codes: one 0/1 digit per plane, X then Y then Z.
_GX_CODES = frozenset({0, 1, 10, 11, 100, 101, 110, 111})

# The licensed engine joins a wire end to a node already in the structure
# when the two stand closer than this fraction of the length of the element
# that node came from -- the EARLIER wire's element, not the later one's
# (momwire#1669, black box: with 1 m elements a 9e-5 m gap joins and 1e-4 m
# does not; 0.1 m elements join 5e-6 and not 1e-5; 10 m elements join 5e-4
# and not 1e-3, whatever the segment count; and a 0.1 m wire after a 1 m one
# joins at 5e-5 m where a 1 m wire after a 0.1 m one does not join at 2e-5).
_JOIN_FRACTION = 1e-4

# The largest TNODE a geometry-section TL may carry: past one whole segment
# length the tolerance swallows an element and NEC-5 stops (momwire#2426; 1 and
# 0.9 solve, 2 and 5 stop on invented decks.  Where it stops between 0.9 and 1
# depends on the geometry, which this reader does not model).
_MAX_TNODE = 1.0


def _element_length(wire: Nec5Wire, end: int) -> float:
    """The length of the element at ``wire``'s end 1 (``end`` 0) or end 2."""
    if wire.path:
        a, b = (wire.path[0], wire.path[1]) if end == 0 else wire.path[-2:]
        return math.dist(a, b)
    return math.dist(wire.end1, wire.end2) / wire.segment_count


def _joined(
    wires: list[Nec5Wire], join_fraction: float = _JOIN_FRACTION
) -> tuple[Nec5Wire, ...]:
    """``wires`` with every end that NEC-5 would join to an earlier end moved
    onto it exactly (:data:`_JOIN_FRACTION`, or a geometry-section ``TL``
    card's ``TNODE`` as ``join_fraction``, momwire#2426).

    EZNEC writes a shared end as the same decimal string twice, so its decks
    never move here.  A 4nec2 deck is typed: a ``GW`` meeting a ``GA`` arc's
    end at ``1.732`` stands 5e-5 m off the arc's ``2 cos 30`` (probe a5), and
    NEC-5 reads the two as one node.  Ends only, walked in wire order, each
    joined to the first earlier end in range; a joined end is the same node,
    so it adds no tolerance of its own.
    """
    nodes: list[tuple[Point, float]] = []
    out = []
    for wire in wires:
        ends = [wire.end1, wire.end2]
        for k in (0, 1):
            point = ends[k]
            target = next(
                (node for node, tol in nodes if math.dist(point, node) < tol), None
            )
            if target is not None:
                ends[k] = target
            elif k == 1 and math.dist(point, ends[0]) < join_fraction * _element_length(
                wire, 0
            ):
                ends[k] = ends[0]  # a closed GA: its own end 1
            else:
                nodes.append((point, join_fraction * _element_length(wire, k)))
        if (ends[0], ends[1]) != (wire.end1, wire.end2):
            path = wire.path
            if path:
                path = (ends[0], *path[1:-1], ends[1])
            wire = Nec5Wire(
                tag=wire.tag,
                segment_count=wire.segment_count,
                end1=ends[0],
                end2=ends[1],
                radius=wire.radius,
                path=path,
            )
        out.append(wire)
    return tuple(out)


@dataclass(frozen=True)
class Nec5Structure:
    """One structure of an ``NX``-chained stream.

    ``body`` is the structure's cards up to, not including, its terminator;
    ``terminator`` is the line that closed it — an ``NX`` for every structure
    but the last, the stream's ``EN`` for the last, or ``None`` when the
    stream ran out first (a truncated stream, which the last structure's own
    parse then refuses exactly as a truncated single deck is refused).
    """

    body: str
    terminator: str | None

    @property
    def deck_text(self) -> str:
        """The structure as a standalone deck: its body closed by ``EN``.

        What the solver is handed, so a chained structure is solved by the
        very path a one-structure deck takes. A truncated last structure stays
        unterminated, so it still refuses as truncated.
        """
        if self.terminator is None:
            return self.body
        return self.body + "EN\n"

    @property
    def echo_text(self) -> str:
        """The structure as the printout echoes it: its body and its own
        terminator line (``NX`` or ``EN``), as read."""
        if self.terminator is None:
            return self.body
        return self.body + self.terminator + "\n"


def _mnemonic(line: str) -> str:
    """The first two letters of a card line, upper-cased, or ``""``.

    A sniff rather than :func:`parse_card`: splitting a stream must never
    raise, because a bad field belongs to its own structure's parse, which
    names it."""
    tokens = line.strip().replace(",", " ").split()
    return tokens[0][:2].upper() if tokens else ""


def split_structures(
    text: str, *, open_end: bool = False
) -> list[Nec5Structure] | None:
    """An ``NX``-chained stream's structures, in order, or ``None`` when the
    text carries no ``NX`` before its ``EN`` (every EZNEC deck), which keeps
    the one-structure path exactly as it was.

    ``NX`` is NEC's "next structure": the licensed NEC-5 accepts it, solves
    and prints each structure in turn, and starts every structure from
    scratch — frequency, ground and loads do not carry across it (measured
    black-box on a two-structure deck). SimNEC sends one when it batches several queued
    runs into one engine call: each run's deck, ``NX`` between them, ``EN``
    after the last. Everything after ``EN`` is not this stream, as in a
    single deck.

    ``open_end`` is the streaming mode's (momwire#1512): the text is the
    part of a stream read so far, so an ``NX`` that ends it opens a
    structure still to come rather than an empty one to refuse as truncated.
    """
    structures: list[Nec5Structure] = []
    body: list[str] = []
    for line in text.splitlines():
        mnemonic = _mnemonic(line)
        if mnemonic in ("NX", "EN"):
            structures.append(Nec5Structure("".join(body), line.strip()))
            body = []
            if mnemonic == "EN":
                break
        else:
            body.append(line + "\n")
    else:
        # The stream ran out before EN. After an NX that is a truncated
        # stream, so the missing structure is kept (empty) for its parse to
        # refuse as truncated; with no NX at all it is a one-structure deck,
        # and the None below hands it to the one-structure path unchanged.
        # An open end keeps nothing after its last NX but what was read.
        if body or (
            not open_end and structures and structures[-1].terminator is not None
        ):
            structures.append(Nec5Structure("".join(body), None))
    if not any(ends_on_nx(s) for s in structures):
        return None
    return structures


def ends_on_nx(structure: Nec5Structure) -> bool:
    """Whether ``NX`` closed this structure (another follows it), not
    ``EN`` or the end of the text."""
    return structure.terminator is not None and _mnemonic(structure.terminator) == "NX"


def next_structure(text: str, *, final: bool) -> tuple[int, str] | None:
    """Where the first structure of a stream being read ends: ``(end,
    mnemonic)``, the offset just past the first complete ``NX`` or ``EN``
    line of ``text`` and which of the two it is, or ``None`` while no
    complete line is one (momwire#1512's streaming mode).

    A line is complete once a line break follows it, by the breaks
    :meth:`str.splitlines` reads, so the structure cut here is the one
    :func:`split_structures` would cut from the whole stream. ``final``: the
    text is all there will be, so its last line is complete without a break.
    """
    end = 0
    for line in text.splitlines(keepends=True):
        end += len(line)
        complete = final or line != line.splitlines()[0]
        if not complete:
            return None
        mnemonic = _mnemonic(line)
        if mnemonic in ("NX", "EN"):
            return end, mnemonic
    return None


def parse_nec5(text: str) -> Nec5Deck:
    """Parse one ``nec5`` deck body into a :class:`Nec5Deck`.

    Raises :class:`~momwire.deck.DeckError` — the same exception family every
    dialect front-end raises — naming the offending card, for anything
    outside the fourteen observed mnemonics or their observed field forms.
    """
    parser = _Nec5Parser()
    parser.feed(text)
    return parser.deck(text)


def parse_nec5_shared(texts) -> list[Nec5Deck | Exception]:
    """``[parse_nec5(t) for t in texts]``, with each outcome IN PLACE rather
    than raised: a text that fails to parse yields the exception its own
    ``parse_nec5`` would have raised, so a caller can raise them in the
    order it always did.

    The lines every text starts with are read ONCE (momwire#1420): a
    multi-run deck and the single-run decks :func:`~momwire.dropin.nec5._serve.
    split_runs` makes of it all begin with the same comment block and
    geometry, and parsing those four times was a tenth of a small SimNEC
    call. The parser is a straight-line reader, so its state after the
    shared lines is the same whichever text they came from; each text then
    continues from a copy of it (:meth:`_Nec5Parser.clone`).
    """
    texts = list(texts)
    if not texts:
        return []
    split = [text.splitlines() for text in texts]
    first = split[0]
    shared = 0
    limit = min(len(lines) for lines in split)
    while shared < limit and all(lines[shared] == first[shared] for lines in split):
        shared += 1
    prefix = _Nec5Parser()
    failed: Exception | None = None
    try:
        prefix.feed_lines(first[:shared])
    except Exception as exc:  # noqa: BLE001 — held; every text meets it at this card
        failed = exc
    out: list[Nec5Deck | Exception] = []
    for text, lines in zip(texts, split, strict=True):
        if failed is not None:
            out.append(failed)
            continue
        try:
            parser = prefix.clone()
            parser.feed_lines(lines[shared:])
            parser.close()
            out.append(parser.deck(text))
        except Exception as exc:  # noqa: BLE001 — held, the caller raises it
            out.append(exc)
    return out


# momwire#1964: the licensed NEC-5 engine reads a number WITH AN EXPONENT
# correctly only up to 20 characters for the whole token. Past that it misreads
# it, sometimes silently: measured black-box on an NT card's Y12, read back
# from its NETWORK DATA echo, `-5.79364253832523e-06` (21 characters) read as
# -5.7936 and `-1.234567890123456e-1` (21) stopped on INVALID NUMBER, where
# every 20-character spelling read as written. A token with no exponent read
# fine at 26 characters. momwire reads all of them as written, which is the
# reading the deck means, so it does not refuse: it says so (`_shell.render`
# raises :class:`LongExponentToken`). The C++ reader's copy is
# `_nec5_deck_core.cpp`'s `long_exponent_note`, held to these two functions by
# test_nec5_long_exponent_1964.
LONG_EXPONENT_LIMIT = 20
_LONG_EXPONENT_SHOWN = 3


class LongExponentToken(UserWarning):
    """A NEC-5 deck writes a number with an exponent in more than
    :data:`LONG_EXPONENT_LIMIT` characters, which the licensed NEC-5 engine
    misreads and momwire reads as written (momwire#1964)."""


def long_exponent_tokens(text: str) -> tuple[str, ...]:
    """Every numeric field token in ``text`` that has an exponent (``E`` or
    Fortran's ``D``) and is longer than :data:`LONG_EXPONENT_LIMIT`
    characters, in deck order.

    Tokenised as :func:`~momwire.deck._cards.parse_card` does (commas are
    separators, a fused first field is split off its mnemonic); comment and
    ``SY`` cards carry no numbers, and a token that is not a number (a
    ``GN`` table filename, a refused field) is not one either."""
    found: list[str] = []
    for line in text.splitlines():
        tokens = line.strip().replace(",", " ").split()
        if not tokens:
            continue
        head = tokens[0]
        if len(head) > 2 and head[:2].isalpha() and head[2] in _FUSED_FIELD_START:
            tokens = [head[:2], head[2:], *tokens[1:]]
        if tokens[0].upper() in ("CM", "CE", "SY"):
            continue
        for token in tokens[1:]:
            if (
                len(token) > LONG_EXPONENT_LIMIT
                and any(c in "eEdD" for c in token)
                and _to_float(token) is not None
            ):
                found.append(token)
    return tuple(found)


def long_exponent_note(tokens: tuple[str, ...]) -> str | None:
    """The sentence :class:`LongExponentToken` carries for ``tokens``
    (:func:`long_exponent_tokens`), or None when there are none."""
    if not tokens:
        return None
    shown = ", ".join(tokens[:_LONG_EXPONENT_SHOWN])
    if len(tokens) > _LONG_EXPONENT_SHOWN:
        shown += f" and {len(tokens) - _LONG_EXPONENT_SHOWN} more"
    one = len(tokens) == 1
    return (
        f"the deck writes {'a number' if one else f'{len(tokens)} numbers'} "
        f"with an exponent in more than {LONG_EXPONENT_LIMIT} characters "
        f"({shown}); momwire reads {'it' if one else 'each'} as written, but the "
        f"licensed NEC-5 engine misreads such a number, sometimes silently "
        f"(momwire#1964)"
    )
