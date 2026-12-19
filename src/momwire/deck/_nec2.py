"""The ``nec2`` dialect front-end.

Normative spec: ``site/src/content/docs/reference/deck-grammar-nec2.md``
("The nec2 deck dialect").  Every refusal message in this module is quoted
from that page's ``#refusals`` tables; the tests cite its anchors, so the page
cannot drift from the code without one going red.

This is where NEC's vocabulary lives and stops: the framing (comments,
geometry, the ``GE`` terminator), the execute-card state machine, the
environment (``GN``/``GD``), excitation and frequency (``EX``/``FR``),
loading and insulation (``LD``/``IS``) and the extended kernel (``EK``) are
all implemented here.  Nothing downstream of this module speaks NEC: a model
is handed to :func:`~momwire.deck.build_solver`, which knows about wires,
arclengths and ports and has never heard of a tag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import MappingProxyType

from .._wire_loading import nec2c_skin
from ._cards import Card, DeckError, gw_field_refusal, ld_rlc_refusal, parse_card
from ._nec2_geometry import _SMIN, Nec2Structure, build_geometry
from .model import (
    DeckModel,
    DeckWire,
    DistributedRLC,
    Environment,
    ExecuteGroup,
    FarFieldRequest,
    LoadSpec,
    NearFieldRequest,
    NetworkCard,
    PrintControl,
    SecondMedium,
    WireMaterial,
)

__all__ = ["parse_nec2"]


# The geometry section.  GA and GH are read with NEC-2's meaning, gated
# against nec2c (momwire#1651, spec ``#ga--wire-arc`` and ``#gh--helix``); the
# nec4 dialect reads GH as NEC-4.2 does, which is a different card
# (`deck._nec4`, momwire#1592).  GC and GF stay refused by name below.
_GEOMETRY_CARDS = frozenset({"GW", "GA", "GH", "GM", "GS", "GX", "GR", "GE"})

# Cards that RUN the pending group.  RP/NE/NH are not merely report requests:
# the engine executes on reading them and prints their table afterwards.
_EXECUTE_CARDS = frozenset({"XQ", "RP", "NE", "NH"})

# Cards that make the next execute card a real run rather than a no-op — the
# cards that move the operator or the drive (spec ``#arming``).  GD, MP and PT
# are deliberately absent: GD moves nothing outside the far field's cliff
# modes, MP is advisory, and PT changes what a run prints, not what it
# computes.  GN's membership is oracle-verified, and so is TL/NT's (probe
# ``c_xq_only``, momwire#456 phase C): a network card alone between two
# execute cards produces a whole second answer, and produces it WITHOUT a
# refill — one MATRIX TIMING block, one FREQUENCY block, two ANTENNA INPUT
# PARAMETERS blocks.  That is EX's shape exactly, which is the same fact from
# the other side as the cell-rule exemption: a network moves the composition
# on top of the operator, never the operator.
_ARMING_CARDS = frozenset({"EX", "FR", "LD", "GN", "EK", "TL", "NT"})

# The arming cards that move the OPERATOR — the matrix itself, not the drive
# it is solved against.  One of these between two execute cards refills
# without a fresh frequency list, which is `ExecuteGroup.refilled_partial`
# (spec ``#arming``).
#
# Measured on the oracle (probes ``XQ / <card> / XQ``, 2026-08-15): a ``GN``
# reprints the LOADING / ENVIRONMENT / MATRIX TIMING preamble with no
# FREQUENCY block and the impedance moves with the new half-space; an ``EK``
# prints the same shape; an ``EX`` prints no preamble at all, because moving
# the drive does not move the matrix.  ``LD`` prints the same shape as ``GN``
# and ``EK`` (probes ``ld_after_xq`` / ``ld_cleared_between_runs``,
# momwire#1069): the LOADING table it reprints is the one in force at that
# execute card, which is why the loads are scoped per group
# (`ExecuteGroup.loads`) and why the card joined this set only once they were.
#
# The test is the CARD, not the value it carries: NEC rebuilds because a
# ground, kernel or load card arrived, so ``EK`` at the kernel already in
# force refills exactly as a change does, and so does ``LD -1`` on a deck
# that carried no load.
_OPERATOR_CARDS = frozenset({"GN", "EK", "LD"})

# NX ends the deck; EN ends it and additionally ends the run.
_TERMINATORS = frozenset({"NX", "EN"})

# The nec2 dialect's own default frequency, MHz — oracle-verified (probe
# ``no_fr_probe.nec``, momwire#359 unit C): nec2c's FMHZ starts at CVEL
# (299.8, the speed of light in its own units — a 1 m wavelength), and a deck
# that never sends an FR card runs at that frequency.  The spec is silent on
# this because every corpus deck sends one; the probe is what fills the gap.
_DEFAULT_FREQUENCY_MHZ = 299.8

# LD types 0, 1 and 4 expand into one port per segment; the range width
# beyond which that expansion is refused rather than silently truncated.
#
# The width counted is the CARD AS WRITTEN — the range the deck's author
# typed — not the total after a live symmetric cell replicates it onto every
# copy (spec ``#the-symmetric-cell``).  NEC's own reader never sees the
# replicas as a range: they are stamped on afterwards, one segment at a time,
# by a rule that has no width at all.  So `LD 4 1 1 8` under a `GR 1 4` is
# eight segments as far as this limit is concerned and thirty-two loads
# afterwards, and it is the ninth typed segment that refuses.
_LD_EXPAND_MAX = 8

_REFUSED_BY_NAME = MappingProxyType(
    {
        "GC": (
            "GC (tapered wire continuation) is not part of this engine's nec2 dialect"
        ),
        "GF": (
            "GF (numerical Green's function) is not part of this engine's nec2 dialect"
        ),
        "SY": "SY (4nec2 symbolic variables) is not part of this engine's nec2 dialect",
        "SP": "SP (surface patch) is not supported by this engine yet",
        "SM": "SM (multiple-patch surface) is not supported by this engine yet",
        "SC": "SC (surface patch continuation) is not supported by this engine yet",
        "KH": "KH (interaction approximation limit) is not supported by this engine",
        "CP": "CP (coupling request) is not supported by this engine",
        "PL": "PL (plot request) is not supported by this engine",
        "WG": "WG (NGF write request) is not supported by this engine",
        "ZO": "ZO (impedance normalisation) is not supported by this engine",
    }
)

# The two network cards.  They share a shape — two ``(tag, seg)`` endpoints
# and six reals — and therefore one handler and one model record (spec
# ``#tl--transmission-line``, ``#nt--two-port-network``).
_NETWORK_CARDS = frozenset({"TL", "NT"})

# The cards a network card may be read ACROSS without NEC discarding the
# network cards before it (spec ``#network-contiguity``).  Everything else is
# the "destroy class": NEC resets its network list on reading a network card
# whose predecessor was not one, so an interposed card of any other kind makes
# every earlier TL/NT vanish with no diagnostic at all.
#
# Measured on the oracle, 2026-08-19/20 (probes ``contig_*``, ``c_*``, one per
# card, each read as "does the earlier TL still appear in NETWORK DATA"):
# transparent are PT, PQ and MP — the print-control and advisory cards, which
# change what a run reports and not what it computes; destroying are LD, EX,
# FR, GN, EK, GD and the execute cards themselves.  The set is written as the
# TRANSPARENT one because that is the short, measured, closed list; a card
# this dialect grows later destroys until somebody measures otherwise, which
# is the safe direction (a refusal, never a silent divergence).
_NETWORK_TRANSPARENT = frozenset({"PT", "PQ", "MP"})

# The cards an ``LD`` may follow without NEC DISCARDING every load read before
# them (momwire#1812).  Loads have the same contiguity rule as networks: NEC
# reads a run of consecutive LD cards as the deck's loading, and the first LD
# after any other card starts a new run that throws the old one away -- every
# type, the lumped 0/1/4, the distributed 2/3 and type 5's conductivity alike,
# a zero-valued card included, on segments the new run never names too.
#
# Measured 2026-11-05 on licensed NEC-4.2 (release build, black box) and nec2c
# 1.3, on an 11-segment free-space dipole: 10 ohm on segment 8, X, 20 ohm on
# segment 3 answers as "20 ohm alone" for X = FR, GN, GD, EX, XQ, RP, NE, NH,
# TL, NT (and IS on NEC-4.2), and as the two loads together for X = PT, PQ.  A
# comment between two LD cards keeps the run on NEC-4.2 (nec2c refuses a CM
# after CE), and MP is this engine's advisory card, which neither oracle
# reads; both stay transparent here, as they are for networks.  IS is never
# discarded: it is its own card, not a load.  The nec4 dialect adds EK, which
# NEC-4.2 reads past (an EK between two LD cards keeps the run there, while
# on nec2c it breaks it).
_LD_RUN_TRANSPARENT = frozenset({"PT", "PQ", "MP", "CM", "CE"})

# Two readings inside one run of LD cards that this engine refuses by name
# (momwire#1814).  Measured 2026-12-17 on licensed NEC-4.2 (release build)
# and nec2c 1.3.1, black box, on the 11-segment dipole of momwire#1807:
#
# * ``LD -1`` that OPENS a run clears every earlier load, as it always did
#   here.  Inside a run it clears nothing and is read as a load the loading
#   table never shows: 10 ohm on segment 8 then ``LD -1`` answers 148.53 +
#   j37.58 on both engines, with the "LOADED TWICE" note, where 10 ohm alone
#   is 89.45 + j45.04.  That is a number with no defined meaning, so it is
#   refused rather than copied.
# * A second conductivity (``LD 5``) or a second per-metre RLC (``LD 2`` /
#   ``LD 3``) on one wire, a structure-wide card included: both engines ADD
#   the two (LD 5 at 1e6 and 2e6 S/m answers 87.415 + j50.604 on NEC-4.2, the
#   last card alone 84.080 + j47.912; LD 2 at 50 and 30 ohm/m answers as one
#   at 80 to every digit).  This engine carries one material per wire, and
#   kept only the last card's.
REFUSE_LD_CLEAR_IN_RUN = (
    "LD -1 directly after another LD card is not served by this engine "
    "(momwire#1814): NEC does not clear the loads there, and answers with an "
    "extra load its loading table does not show; put LD -1 before the run of "
    "LD cards it is meant to clear, or drop it"
)


def refuse_second_material(ldtyp: int, where: str) -> str:
    """The momwire#1814 sentence for a second ``LD 5`` (or ``LD 2``/``LD 3``)
    on a wire that already carries one in this run; ``where`` names it."""
    what = "conductivity" if ldtyp == 5 else "per-unit-length RLC"
    return (
        f"LD {ldtyp} gives {where} a second {what} in one run of LD cards, "
        f"which this engine does not serve (momwire#1814): NEC adds the two, "
        f"and this engine carries one {what} per wire; write one card per wire"
    )


# Far-field modes this engine computes.  1 is the surface wave (nothing here
# computes one); 4-6 fold a radial-wire screen into the reflection
# coefficient, and momwire has no screen model at all — running the deck as
# bare ground would be a wrong answer rather than a refusal.
_RP_MODES = frozenset({0, 2, 3})

# `NE`/`NH` over `GN 0` (spec `#ne--near-electric-field`). One sentence for
# the parser and for the portal's runtime guard on the same cell.
REFUSE_NEAR_FIELD_REFL_COEF = (
    "{card} over the GN 0 reflection-coefficient ground is not supported by "
    "this engine (a reflection coefficient is a far-field construction); "
    "GN 2, the Sommerfeld ground, serves the near field"
)


def ex0_volts(card: Card) -> complex:
    """The volts an ``EX 0`` card drives: its fifth and sixth fields, with
    zero read as 1 V.

    NEC drives a voltage source written with zero volts at 1 V
    (momwire#1041). Measured on a dipole: `EX 0 1 6 0 0. 0.` and
    `EX 0 1 6 1 0` print V = 1.0 and the 1 V impedance on nec2c 1.3.1 and on
    the ae6ty oracle alike; licensed NEC-4.2 and NEC-5 do the same, with
    another source driving or not (momwire#2412). Taken literally, the port
    is not driven and its impedance reads 0/0 (momwire#962).

    The one rule for every reader of an ``EX 0``: this module's own dialect
    parse, the NEC-2 portal's walk of the deck's cards, and (through the
    C++ twin ``ex0_volts`` in ``_nec4_deck_core.h``) the NEC-4.2 slot's.
    """
    voltage = complex(card.f(4), card.f(5))
    return 1 + 0j if voltage == 0 else voltage


def _directive(text: str, keyword: str) -> int | None:
    """``QQ n`` / ``FF n`` out of a comment body."""
    parts = text.split()
    for i, token in enumerate(parts):
        if token.upper() == keyword and i + 1 < len(parts):
            try:
                return int(float(parts[i + 1]))
            except ValueError:
                return None
            except OverflowError:
                # an infinity: no directive anything can read (a NaN reads as
                # no directive at all, as an unreadable number does)
                raise DeckError(
                    f"the {keyword} directive in a comment reads {parts[i + 1]}, "
                    f"which is not a finite number"
                ) from None
    return None


def _is_finite_ground(ground: object) -> bool:
    """True for a ``GN 2`` Sommerfeld ground, the one with a lower medium."""
    return isinstance(ground, tuple) and ground[0] == "finite"


def _crossing_junction_at(wires, point, tol: float) -> bool:
    """True when the in-plane wire end at ``point`` is a crossing junction.

    That means at least one wire with an end there continues ABOVE the plane,
    and at least one continues BELOW it (antennaknobs plan U3). Ends coincide
    within the larger of the two wires' own contact tolerances, the same
    ``_SMIN``-scaled rule the GE -1 contact test uses.
    """
    above = below = False
    for w in wires:
        tol_w = max(tol, _SMIN * (w.length / w.n_seg))
        for end, other in ((w.p1, w.p2), (w.p2, w.p1)):
            if all(abs(float(end[k]) - float(point[k])) <= tol_w for k in range(3)):
                z = float(other[2])
                if z > tol_w:
                    above = True
                elif z < -tol_w:
                    below = True
    return above and below


@dataclass
class _PendingGroup:
    """One execute card's state, captured before the deck's feed union set is
    known.

    ``sources`` is in NEC address terms (``tag``, ``seg``, ``volts``) rather
    than resolved model terms, because the union port set — and therefore
    every group's ``ExecuteGroup.voltages`` vector — cannot be built until
    every group in the deck has been read (spec
    ``#one-geometry-one-port-set``).  :meth:`_Nec2Parser.model` is the second
    pass that turns these into real :class:`ExecuteGroup` objects.
    """

    sources: tuple[tuple[int, int, complex], ...]
    frequencies: tuple[float, ...]
    request: FarFieldRequest | NearFieldRequest | None
    print_control: PrintControl | None
    extended_kernel: bool
    multiprocessing: tuple[int, int] | None
    environment: Environment
    refilled: bool
    refilled_partial: bool
    # Indices into the parser's load log of the loads in force at this
    # execute card, and the wire materials in force there (momwire#1069).
    loads: tuple[int, ...] = ()
    materials: tuple = ()


class _Nec2Parser:
    """The deck's state machine.

    Cards accumulate state; execute cards run the structure with whatever is
    in force and produce a group's worth of output (spec ``#execution``).
    """

    # The dialect's geometry vocabulary, its by-name refusals and its
    # geometry builders (None: `build_geometry`'s own).  Class attributes so
    # a dialect that reads more geometry (the nec4 one's GA and GH,
    # momwire#1592) widens them without a second state machine.
    _geometry_mnemonics = _GEOMETRY_CARDS
    _refused_by_name = _REFUSED_BY_NAME
    _geometry_builders = None
    # Whether this dialect reads KH when the opt-in `nec2_far_approx` is on
    # (NEC-2's interaction approximation, `momwire._nec2_far_approx`). The
    # nec4 dialect's subclass does not: its engine's KH is not NEC-2's.
    _reads_kh = True
    # Whether an ``LD 5`` reads as nec2c's surface impedance (momwire#2400,
    # :func:`~momwire._wire_loading.nec2c_skin`) rather than the exact
    # internal impedance.  The nec4 dialect's subclass keeps the exact one,
    # which is what licensed NEC-4.2 answers.
    _nec2c_skin = True

    def __init__(self, nec2_far_approx: bool | None = None) -> None:
        # `nec2_far_approx` as a caller passed it (None defers to
        # MOMWIRE_X_NEC2_FAR_APPROX), read only at a KH card.
        self._far_approx_request = nec2_far_approx
        # KH's range, wavelengths (`_kh`); None while no KH was read.
        self._kh_range: float | None = None
        self.comments: list[str] = []
        self.quiet = False
        self.reduced_field: int | None = None

        self._geometry_cards: list[Card] = []
        self._structure: Nec2Structure | None = None

        self.groups: list[_PendingGroup | None] = []

        # Execution state.  `armed` starts True because the first execute
        # card of a deck always runs.
        self._armed = True
        self._executed = 0
        self._fresh_fr = False
        self._print_control: PrintControl | None = None
        self._multiprocessing: tuple[int, int] | None = None
        self._saw_ex = False
        # An operator card since the last execute card (see
        # `_OPERATOR_CARDS`): the operator rebuilds, the frequency list does
        # not.  Never set before the FIRST execute card, which refills whole.
        self._operator_dirty = False

        # Excitation retention (spec ``#excitation-retention``): the first EX
        # after an execution REPLACES the list, every further one before the
        # next execution ADDS to it, and a source list is cleared lazily (at
        # the next EX, not at the execute card) so a re-run with no new EX
        # re-drives the previous set unchanged.
        self._sources: list[tuple[int, int, complex]] = []
        self._sources_stale = False

        # FR (spec ``#fr--frequency``): every FR is read, and a later one
        # replaces the list entirely; the default is nec2c's own (see
        # `_DEFAULT_FREQUENCY_MHZ`).
        self._frequencies: tuple[float, ...] = (_DEFAULT_FREQUENCY_MHZ,)

        # GN / GD (spec ``#gn--ground-parameters`` / ``#gd--additional-
        # ground-medium``).  None is free space; the ground plane is always
        # at z = 0 (no card moves it).
        self._ground: None | str | tuple[str, float, float] = None
        self._second_medium: SecondMedium | None = None

        # EK (spec ``#ek--extended-thin-wire-kernel``): I1 == -1 is the only
        # thing that turns it off.  The card's effect on the refill lives in
        # `_operator_dirty`, which every operator card sets.
        self._extended_kernel = False

        # LD / IS (spec ``#ld--loading`` / ``#is--insulated-sheath``).
        # `_load_log` / `_live` (below) are the per-segment port loads (types
        # 0, 1, 4); `_loaded` is their (model wire, element) set, which holds
        # the CURRENT run of LD cards only (`_ld_run_open`, momwire#1812), so
        # a second load on one of its segments stacks (momwire#1807).  `LD -1`
        # clears `_live` and `_loaded`, and also the LD-family conductivity
        # state (type 5 is read under the LD mnemonic too) — but never
        # `_wire_insulation`, which is IS's own card and a wire property, not
        # a load (spec: "and *only* loads").
        # TL / NT (spec ``#tl--transmission-line``, ``#nt--two-port-network``).
        # `_networks` is the deck's network cards with their endpoints already
        # resolved; `_network_destroyer` is the mnemonic of the first card of
        # the destroy class read since one, which is what the contiguity
        # refusal names (see `_NETWORK_TRANSPARENT`).
        self._networks: list[NetworkCard] = []
        self._network_destroyer: str | None = None

        # `_load_log` is every distinct load the deck has put in force, in
        # first-appearance order, and `_live` the indices of the ones in force
        # NOW: each execute card snapshots `_live`, because an `LD` arms and
        # its loads are the execute card's, not the deck's (momwire#1069).
        # A load re-stated after an `LD -1` reuses its log entry.
        self._load_log: list[tuple[int, float, LoadSpec]] = []
        self._live: list[int] = []
        self._loaded: set[tuple[int, int]] = set()
        # What each loaded element carries, for the cell rule's restatement
        # test (momwire#471). `_loaded` answers "is this taken", which the
        # double-load refusal needs; this answers "taken by WHAT", which
        # deciding whether a copy-addressed card is a redundant restatement
        # or a genuine disagreement needs. Same keys, cleared together,
        # except that an element carrying a stacked pair (momwire#1807) has
        # no single spec and is absent here.
        self._load_spec_at: dict[tuple[int, int], LoadSpec] = {}
        # Whether the card just read leaves a run of LD cards open
        # (momwire#1812, `_LD_RUN_TRANSPARENT`).  An LD read while it is
        # closed first discards every LD-borne load, as NEC does, so the
        # loads in force are always one run's: a second lumped load on a
        # segment that run already loaded is served, because NEC-4.2 and
        # nec2c both add the two impedances (10 and 20 ohm answer as 30, to
        # every printed digit) and print the "LOADED TWICE - IMPEDANCES
        # ADDED" note (momwire#1807).
        self._ld_run_open = False
        # Whether the LD card being read OPENED its run (momwire#1814): an
        # `LD -1` is served only there.
        self._ld_opens_run = False
        self._global_conductivity: float | None = None
        self._wire_conductivity: dict[int, float] = {}
        self._wire_insulation: dict[int, tuple[float, float]] = {}
        # `LD 2` / `LD 3` per-metre RLC (momwire#1088), scoped exactly as
        # type 5's conductivity is: whole structure or whole wire, cleared
        # by `LD -1` because it is read under the LD mnemonic.
        self._global_distributed: DistributedRLC | None = None
        self._wire_distributed: dict[int, DistributedRLC] = {}

    # -- geometry ----------------------------------------------------------

    @property
    def structure(self) -> Nec2Structure:
        """The deck's geometry, built on first use and after every change.

        Built lazily rather than at ``GE`` so a geometry card's refusal fires
        in card order for a deck whose geometry section is well formed and at
        the first card that needs coordinates for one that is not.
        """
        if self._structure is None:
            self._structure = build_geometry(
                self._geometry_cards, self._geometry_builders
            )
        return self._structure

    def _geometry(self, card: Card) -> None:
        self._geometry_cards.append(card)
        self._structure = None
        if card.mnemonic == "GE":
            # GE terminates the section, so build now: a deck that never
            # reaches a data card still gets its geometry refusals.
            _ = self.structure

    # -- GN / GD (spec ``#gn--ground-parameters``, ``#gd--additional-
    # ground-medium``) ------------------------------------------------------

    def _gn(self, card: Card) -> None:
        if card.trailer is not None:
            # The shared tokenizer (momwire#1084) reads a GN card's
            # non-numeric last token as a trailer only so NEC-5's Sommerfeld-
            # table filename can tokenize at all; this dialect's own GN has
            # no such field, so a trailer here is not silently accepted just
            # because the tokenizer now knows the shape.
            raise DeckError(
                f"GN carries a trailing token {card.trailer!r}; this engine's "
                f"nec2 dialect has no Sommerfeld-table file field on GN "
                f"(momwire#1084 adds that field to the nec5 dialect only)"
            )
        code = card.i(0)
        nradl = card.i(1)
        # The radial-screen refusal is oracle-verified as scoped to the two
        # reflection-coefficient ground types (probe `gn_pec_radial_probe*
        # .nec`, unit C): nec2c's PEC branch never looks at NRADL at all, so
        # `GN 1 4 ...` runs as plain perfect ground rather than refusing —
        # the screen folds into a *reflection coefficient*, which PEC (an
        # exact image) and free space (no ground) do not have.
        if code in (0, 2) and nradl != 0:
            raise DeckError(
                f"GN {code} with a {nradl}-wire radial ground screen is not "
                f"supported by this engine"
            )
        if code == -1:
            self._ground = None
        elif code == 1:
            self._ground = "pec"
        elif code == 0:
            self._ground = ("finite-fast", card.f(4), card.f(5))
        elif code == 2:
            self._ground = ("finite", card.f(4), card.f(5))
        else:
            raise DeckError(f"GN type {code} is not supported by this engine")
        if nradl == 0:
            # F3-F6 carry a whole second medium in the same four /FPAT/ slots
            # a GD card writes; a GN that reaches here always rewrites them,
            # so a bare `GN 1` clears an earlier cliff.
            self._second_medium = SecondMedium(
                card.f(6), card.f(7), card.f(8), card.f(9)
            )

    def _gd(self, card: Card) -> None:
        self._second_medium = SecondMedium(card.f(4), card.f(5), card.f(6), card.f(7))

    # -- FR / EX (spec ``#fr--frequency``, ``#ex--voltage-source``) --------

    def _fr(self, card: Card) -> None:
        sweep_type = card.i(0)
        n = max(card.i(1), 1)
        start, step = card.f(4), card.f(5)
        if sweep_type == 0:
            self._frequencies = tuple(start + i * step for i in range(n))
        else:
            self._frequencies = tuple(
                start * step**i if step > 0 else start for i in range(n)
            )
        self._fresh_fr = True

    def _ex(self, card: Card) -> None:
        ex_type = card.i(0)
        if ex_type != 0:
            raise DeckError(
                f"EX type {ex_type} is not a voltage source; this engine "
                f"drives EX 0 only"
            )
        self._saw_ex = True
        if self._sources_stale:
            self._sources = []
            self._sources_stale = False
        tag, seg = card.i(1), card.i(2)
        self._sources.append((tag, seg, ex0_volts(card)))

    # -- EK (spec ``#ek--extended-thin-wire-kernel``) -----------------------

    def _kh_served(self) -> bool:
        """Whether KH is read rather than refused: on the nec2 dialect with
        `nec2_far_approx` on, and off it by the same sentence as always."""
        if not self._reads_kh:
            return False
        from .. import _features

        return _features.enabled("nec2_far_approx", self._far_approx_request)

    def _kh(self, card: Card) -> None:
        # NEC-2's KH: the range is F1, the card's fifth field (I1-I4 are
        # unused), in wavelengths; measured on nec2c 1.3.1, which prints it
        # back in its frequency block (`momwire._nec2_far_approx`). The range
        # is one per deck here, so a KH after an execute card refuses rather
        # than moving only the later fills.
        if self._executed:
            raise DeckError(
                "KH after an execute card is not supported by this engine: "
                "give the interaction approximation's range once, before the "
                "first execute card"
            )
        value = card.f(4)
        if not (math.isfinite(value) and value >= 0.0):
            raise DeckError(
                f"KH's range (field 5) must be a finite, non-negative number of "
                f"wavelengths, got {value!r}"
            )
        self._kh_range = float(value)

    def _ek(self, card: Card) -> None:
        # The test is I1 == -1 and nothing else: EK, EK 0, EK 1, EK 2 and
        # EK -2 all turn the extended kernel on.
        self._extended_kernel = card.i(0) != -1

    # -- LD (spec ``#ld--loading``) ------------------------------------------

    def _load_spec(self, ldtyp: int, card: Card) -> LoadSpec | None:
        """The card's ``LoadSpec``, or ``None`` for a zero-valued no-op."""
        if ldtyp in (0, 1):
            r, l, c = card.f(4), card.f(5), card.f(6)
            kind = "series" if ldtyp == 0 else "parallel"
            why = ld_rlc_refusal(kind, r, l, c)
            if why is not None:
                raise DeckError(why)
            if r == 0.0 and l == 0.0 and c == 0.0:
                return None
            return LoadSpec(kind, r=r, l=l, c=c)
        r, x = card.f(4), card.f(5)
        if r == 0.0 and x == 0.0:
            return None
        return LoadSpec("fixed", r=r, x=x)

    def _cell_rule(
        self, pairs: tuple[tuple[int, int], ...], spec: LoadSpec | None = None
    ) -> tuple[tuple[int, int], ...]:
        """The segments an ``LD`` card really reaches (spec
        ``#the-symmetric-cell``).

        A load enters the MATRIX, and while a ``GX``/``GR`` symmetry is live
        the matrix is the cell's, so an address INSIDE the cell loads the
        corresponding segment of every copy — identical to writing one card
        per copy by hand — and an address OUTSIDE it is silently dropped
        (issue #415, oracle-verified on nec2c and nec5cl to every printed
        digit).  The arithmetic is
        :meth:`Nec2Structure.under_the_cell_rule`; what lives here is the
        dialect's half of the decision.

        This engine SERVES the replication and REFUSES the drop.  Serving the
        replication is the faithful answer and the one the deck's author
        meant: putting the load where it was written instead reads 53 % off
        on ``k9ay_orig``.  Refusing the drop is a deliberate divergence from
        NEC, whose silence is a defect: a card the user wrote is discarded
        with no diagnostic and still echoed in the ``DATA CARD`` list as if
        honoured, and the message says what NEC does so a reader
        cross-checking against it is not surprised.

        The one exception is a RESTATEMENT (momwire#471).  ``1MHz_tower``
        writes one ``LD`` per tower leg under a ``GR 3 4``, so three of its
        four cards address copies — and NEC drops those three onto exactly
        the segments it then replicates the surviving card onto, so its
        printout is the one-card form's to every digit (oracle: **50.61 −
        j1.6296** either way; both forms are committed under
        ``tests/fixtures/nec2_symmetry/``).  When the copy-addressed card
        says precisely what the replication already said, the deck MEANS what
        NEC computes and there is nothing to refuse over: it is one loading
        written twice, not a card we failed to express.  Such a card is
        dropped, exactly as NEC drops it.

        The equality is CHECKED, never assumed, and both halves must hold:
        every dropped address is already loaded, and the value there equals
        this card's.  A copy card that disagrees still refuses — NEC silently
        prefers the cell's value, which is the silent-wrong class this
        refusal exists for.

        Two limits, both deliberate:

        * ORDER matters, per-card.  The cell card must have been read first;
          a pathological copy-card-first deck still refuses, because at that
          point nothing has been loaded to restate.  Deferring the whole
          decision to the execute card (the MININEC gate's shape) would lift
          this, and is the alternative if a real deck ever needs it.
        * ``LD 5`` conductivity does not participate — it reaches this method
          with no ``spec`` and so keeps the plain refusal.  The widening is
          scoped to what was measured.

        With the symmetry dead — the usual feed wire or mast after the ``GX``,
        and all but four of the 36 corpus decks that use these cards — this is
        the identity and ordinary per-tag addressing comes back untouched.
        """
        applied, dropped = self.structure.under_the_cell_rule(pairs)
        if not dropped:
            return applied
        if spec is not None and self._restates_the_replication(dropped, spec):
            return applied
        symmetry = self.structure.symmetry
        assert symmetry is not None  # nothing is dropped without a live cell
        n = len(dropped)
        raise DeckError(
            f"LD addresses {n} segment{'' if n == 1 else 's'} outside the "
            f"GX/GR symmetric cell in force (the cell is segments 1-"
            f"{symmetry.cell_segments} of {self.structure.n_segments}), which "
            f"this engine does not serve (momwire#415): while the symmetry is "
            f"live the matrix is the cell's, so NEC silently drops such a card "
            f"rather than loading the copy — address the cell instead, where a "
            f"load applies to every copy of it, or write the GX/GR out as "
            f"explicit GW cards"
        )

    def _restates_the_replication(
        self, dropped: tuple[tuple[int, int], ...], spec: LoadSpec
    ) -> bool:
        """Is every dropped address ALREADY loaded with exactly ``spec``?

        The momwire#471 predicate, kept whole in one place because both
        halves are load-bearing and the failure modes differ.  "Already
        loaded" alone would serve a copy card that CONTRADICTS the cell —
        the case NEC resolves silently in the cell's favour, which is the
        silent-wrong class the refusal exists to catch.  "Values equal"
        alone is meaningless without knowing the segment was reached.

        ``LoadSpec`` is a frozen dataclass, so ``==`` is field-wise and
        exact — no tolerance.  Two cards that differ in the last bit of a
        resistance are not restating each other, and the deck should say
        which it means.
        """
        for wire, seg in dropped:
            piece_index, elem = self.structure.element_of(wire, seg)
            if self._load_spec_at.get((piece_index, elem)) != spec:
                return False
        return True

    def _ld(self, card: Card) -> None:
        ldtyp = card.i(0)
        if ldtyp == -1:
            if not self._ld_opens_run:
                raise DeckError(REFUSE_LD_CLEAR_IN_RUN)
            self._discard_loads()
            return
        if ldtyp not in (0, 1, 2, 3, 4, 5):
            # 6/7 (4nec2 extensions) refuse by name, same as any type this
            # engine does not recognise.
            raise DeckError(f"LD type {ldtyp} is not supported by this engine")

        tag, first, last = card.i(1), card.i(2), card.i(3)

        if ldtyp in (2, 3):
            # Per-metre RLC (momwire#1088): a MATERIAL property like type
            # 5's conductivity rather than a lumped element, so it takes
            # that card's range rule and never reaches the per-segment
            # expansion or the double-load dedup below.
            self._ld23(ldtyp, tag, first, last, card)
            return

        if ldtyp == 5:
            # A conductivity is read under the LD mnemonic and lands in the
            # same matrix diagonal, so it is cell-scoped exactly as a lumped
            # load is.
            self._ld5(tag, first, last, card.f(4), card.f(5))
            return

        pairs = self.structure.ld_segment_range(tag, first, last)
        if len(pairs) > _LD_EXPAND_MAX:
            raise DeckError(
                f"LD over {len(pairs)} segments is not supported by this "
                f"engine — at most {_LD_EXPAND_MAX} segments expand into "
                f"per-segment loads"
            )
        spec = self._load_spec(ldtyp, card)
        if spec is None:
            return  # a zero-valued load is a no-op, dropped
        # The cell rule comes AFTER the no-op test, so a deck whose LD is
        # byte-identical to omitting the card is not refused for a rule it
        # cannot trip — and after the expansion limit, which counts the card
        # AS WRITTEN (see `_LD_EXPAND_MAX`).
        this_card: set[tuple[int, int]] = set()
        for wire, seg in self._cell_rule(pairs, spec):
            piece_index, elem = self.structure.element_of(wire, seg)
            key = (piece_index, elem)
            if key in this_card:
                # One card reaching one element twice (a range whose
                # addresses resolve onto the same segment, such as a
                # negative FROM) is not a stack: NEC-4.2 prints ONE load
                # row and a different antenna for such a card (momwire#1807,
                # the momwire#1300 junction decks), so it keeps the refusal
                # it always had.
                raise DeckError(
                    "LD on a segment that already carries a load is not "
                    "supported by this engine — a second load on one "
                    "segment is not merged"
                )
            this_card.add(key)
            if key in self._loaded:
                # Stacked in one run of LD cards (momwire#1807): both loads
                # stay in force and the port algebra adds them.  The element
                # no longer carries ONE spec, so no copy-addressed card can
                # be a restatement of it (`_restates_the_replication`).
                self._load_spec_at.pop(key, None)
            else:
                self._loaded.add(key)
                self._load_spec_at[key] = spec
            _, arclength = self.structure.resolve_of(wire, seg)
            entry = (piece_index, arclength, spec)
            if entry in self._load_log:
                index = self._load_log.index(entry)
            else:
                index = len(self._load_log)
                self._load_log.append(entry)
            self._live.append(index)

    def _discard_loads(self) -> None:
        """Every LD-borne load out of force: ``LD -1``'s reading, and what
        NEC does at the first LD card of a new run (momwire#1812).  Type 5's
        conductivity and types 2/3 are read under the same mnemonic, so they
        go too; IS's insulation (a different card) never does."""
        self._live = []
        self._loaded = set()
        self._load_spec_at = {}
        self._global_conductivity = None
        self._wire_conductivity = {}
        self._global_distributed = None
        self._wire_distributed = {}

    def _ld23(self, ldtyp: int, tag: int, first: int, last: int, card: Card) -> None:
        """``LD 2`` / ``LD 3`` — a DISTRIBUTED series or parallel RLC per unit
        length (momwire#1088).

        Read as a wire MATERIAL, not as a lumped element: Z'(w) [Ohm/m] joins
        the conductor's own internal impedance and the jacket's inductance in
        :func:`~momwire._wire_loading.series_impedance_per_wire`, which is
        why this card takes :meth:`_ld5`'s range rule (whole structure or
        whole wire) and not the segment expansion types 0/1/4 go through.
        The three terms ADD, so an ``LD 2`` and an ``LD 5`` on one wire
        compose.

        The whole-structure spelling is ``tag`` 0 with ``first`` 0, exactly as
        for ``LD 5``; a nonzero tag names one whole wire, through
        :meth:`_cell_rule` so a GX/GR cell address widens the way every other
        LD card's does.

        **The CAPACITANCE field is folded with the segment length**
        (momwire#1091).  Measured 2026-09-16 on nec2c and on our licensed
        NEC-5 materials, on a 1 m wire at 30 MHz at 4, 8 and 16 segments: the
        resistance and inductance fields are genuinely per unit length — a
        segment of length d gets R'd and jw L'd, and the answer converges as
        the mesh refines — but the capacitance field is scaled BY the segment
        length rather than divided by it.  ``LD 2`` with C' alone reproduces
        ``LD 0`` with a LUMPED C = C'*d on the same range, to every printed
        digit on nec2c; so the card's contribution to the wire's per-metre
        impedance is 1/(jw C' d^2), a property of the DECK'S SEGMENTATION
        rather than of the wire, and it grows without bound as the deck is
        re-segmented.  That is NEC's answer, so it is this dialect's:
        :meth:`_material_for` folds the field into a per-metre series
        capacitance C'*d^2 [F*m] with each wire's own d, which the seam's
        ``DistributedRLC.c`` already takes.

        Measured against nec2c 1.3.1 (2026-10-04, a 5 m dipole of 1 mm wire
        at 30 MHz, 5/9/17/33 segments): with ``LD 2`` C' = 1e-9 the card
        moves X by -13.8 / -44.8 / -153.7 / -495.9 ohm on nec2c, and the fold
        lands within 0.07-0.22 ohm of nec2c's whole Z on the point-matched
        sinusoidal basis and within 0.5-3.3 ohm (0.7 % of the card's own
        effect at 33 segments) on bspline.  ``LD 3`` R' = 100, C' = 1e-11
        lands within 0.21 ohm on sinusoidal and 1.8-5.4 ohm on bspline.  The
        sinusoidal row is NEC-2's own basis and agrees to its bare-deck gap;
        bspline's extra is its usual basis difference, larger here because a
        capacitor per segment concentrates the load at the segment scale.
        """
        r, l, c = card.f(4), card.f(5), card.f(6)  # noqa: E741 — NEC's field name
        if r < 0.0 or l < 0.0 or c < 0.0:
            name = (
                "resistance" if r < 0.0 else "inductance" if l < 0.0 else "capacitance"
            )
            raise DeckError(
                f"LD {ldtyp} asks for a negative per-unit-length {name} "
                f"({r:g}, {l:g}, {c:g}); a passive distributed loading is "
                f"non-negative and this engine refuses it at the card"
            )
        if r == 0.0 and l == 0.0 and c == 0.0:
            # The same no-op rule `_load_spec` applies to a zero-valued
            # lumped card: a deck byte-identical to omitting the card is
            # not refused for a range rule it never trips.
            return
        # `c` is the card's RAW field here, folded per wire at model time.
        spec = DistributedRLC("series" if ldtyp == 2 else "parallel", r=r, l=l, c=c)
        if tag == 0 and first == 0:
            if self._global_distributed is not None or self._wire_distributed:
                raise DeckError(refuse_second_material(ldtyp, "every wire"))
            self._global_distributed = spec
            return
        pairs = self._cell_rule(self.structure.ld_segment_range(tag, first, last))
        by_wire: dict[int, set[int]] = {}
        for wire, seg in pairs:
            by_wire.setdefault(wire, set()).add(seg)
        for wire, segs in by_wire.items():
            if segs != set(range(1, self.structure.wires[wire].n_seg + 1)):
                raise DeckError(
                    f"LD {ldtyp} per-unit-length loading on a partial-wire "
                    f"segment range is not supported by this engine — a "
                    f"distributed RLC is a wire property and covers whole "
                    f"wires only"
                )
        for wire in by_wire:
            if self._global_distributed is not None or wire in self._wire_distributed:
                raise DeckError(
                    refuse_second_material(
                        ldtyp, f"wire {self.structure.wires[wire].tag}"
                    )
                )
            self._wire_distributed[wire] = spec

    def _ld5(self, tag: int, first: int, last: int, sigma: float, mu: float) -> None:
        """``LD 5`` — whole-structure or per-wire conductivity, not a lumped
        element (spec: "a material property").

        The whole-structure form is served under a live symmetry without
        going near the cell rule: it already names every copy, so there is
        nothing to replicate and nothing to drop.  The ranged form runs
        through :meth:`_cell_rule` like any other load, which for a cell
        address widens the wire set to the matching wire of every copy.  The
        whole-wire test then reads the WIDENED set, which changes no outcome
        — replication maps a whole wire to whole wires and a partial range to
        partial ranges — while leaving the out-of-cell refusal as the first
        thing a copy-addressed card hears.

        ``mu`` (field 6, relative permeability) is read and refused when it
        is not 1 (momwire#1083): ``_wire_loading.wire_internal_impedance``,
        which ``sigma`` eventually reaches, hard-codes vacuum permeability
        and has no parameter for this value, so accepting a non-unity mu here
        would silently model a steel or ferrite-loaded wire as copper.
        Omitted or written 0 both read as the unstated 1, the same "absent
        means default" rule :meth:`~momwire.deck._nec5._Nec5Parser._ld5`
        applies to its own field 6 — the nec5 dialect already serves this
        card this way, and #1083 was found scoping #1082's twin request for
        it while auditing why this dialect did not.
        """
        if mu != 0.0 and mu != 1.0:
            raise DeckError(
                f"LD 5 asks for a relative permeability of {mu:g}; this engine's "
                f"wire internal-impedance model has no permeability parameter "
                f"(`wire_internal_impedance` hard-codes vacuum permeability) and "
                f"refuses a non-unity value rather than silently modelling it as "
                f"copper"
            )
        if tag == 0 and first == 0:
            if self._global_conductivity is not None or self._wire_conductivity:
                raise DeckError(refuse_second_material(5, "every wire"))
            self._global_conductivity = sigma
            return
        pairs = self._cell_rule(self.structure.ld_segment_range(tag, first, last))
        by_wire: dict[int, set[int]] = {}
        for wire, seg in pairs:
            by_wire.setdefault(wire, set()).add(seg)
        for wire, segs in by_wire.items():
            if segs != set(range(1, self.structure.wires[wire].n_seg + 1)):
                raise DeckError(
                    "LD 5 conductivity on a partial-wire segment range is "
                    "not supported by this engine — per-wire conductivity "
                    "covers whole wires only"
                )
        for wire in by_wire:
            if self._global_conductivity is not None or wire in self._wire_conductivity:
                raise DeckError(
                    refuse_second_material(5, f"wire {self.structure.wires[wire].tag}")
                )
            self._wire_conductivity[wire] = sigma

    # -- IS (spec ``#is--insulated-sheath``) ---------------------------------

    def _is(self, card: Card) -> None:
        if self._executed:
            raise DeckError(
                "IS after an execute request is not supported by this "
                "engine: wire insulation is part of the structure, so it "
                "cannot change between runs"
            )
        tag, first, last = card.i(1), card.i(2), card.i(3)
        eps_r, sigma, radius = card.f(4), card.f(5), card.f(6)
        if sigma != 0.0:
            raise DeckError(
                "IS with a conductive sheath (F2 != 0) is not modelled by "
                "this engine — the insulation jacket is a lossless "
                "dielectric; set the sheath conductivity to 0"
            )
        if radius <= 0.0 or eps_r <= 1.0:
            return  # electrically a vacuum: a no-op
        if self.structure.symmetry is not None:
            # A sheath moves the matrix the way a load does, so the cell rule
            # of spec ``#the-symmetric-cell`` must apply to it — but IS is
            # this dialect's own extension, absent from NEC-2, so there is no
            # oracle to measure that rule against the way `LD`'s was measured
            # on nec2c and nec5cl.  Refusing costs nothing observed (no
            # corpus deck pairs an IS with a live cell) and beats guessing at
            # a scoping rule nothing can check.
            raise DeckError(
                "IS while a GX/GR symmetric cell is in force is not "
                "supported by this engine (momwire#415): a sheath moves the "
                "matrix the way a load does, so the cell rule applies to it, "
                "but NEC-2 has no IS card to measure that rule against — "
                "write the GX/GR out as explicit GW cards"
            )
        pairs = self.structure.ld_segment_range(tag, first, last)
        by_wire: dict[int, set[int]] = {}
        for wire, seg in pairs:
            by_wire.setdefault(wire, set()).add(seg)
        for wire, segs in by_wire.items():
            if segs != set(range(1, self.structure.wires[wire].n_seg + 1)):
                raise DeckError(
                    "IS: insulation on a partial-wire segment range — "
                    "per-wire specs cover whole wires only"
                )
        for wire in by_wire:
            if radius <= self.structure.wires[wire].radius:
                raise DeckError(
                    "IS: insulation whose outer radius does not exceed the "
                    "wire's conductor radius"
                )
        for wire in by_wire:
            self._wire_insulation[wire] = (radius, eps_r)

    # -- TL / NT (spec ``#tl--transmission-line``, ``#nt--two-port-network``)

    def _network(self, card: Card) -> None:
        """One ``TL`` or ``NT``, resolved but not interpreted.

        The two cards share a field layout for their first four integers — a
        ``(tag, seg)`` pair per end — so the addressing guard and the
        resolution are one piece of code; only the ``Z0`` test below is
        ``TL``'s alone.  What the six reals MEAN is deliberately not decided
        here (see :class:`~momwire.deck.model.NetworkCard`): this reader
        resolves where a network attaches and records what the deck said about
        it.

        Three staged guards, in the order NEC's own reader meets them, each
        measured against the oracle rather than reasoned about.  The
        contiguity test comes first because it is about the card's POSITION,
        which is settled before a single field of it is read.

        No symmetry guard, unlike :meth:`_ld` and :meth:`_is`.  Networks are
        EXEMPT from the cell rule (spec ``#the-cell-rule``): a ``GX``/``GR``
        cell replicates what enters the MATRIX, and NEC's network solve is a
        composition on top of the solved matrix rather than a term in it — the
        same argument that already exempts ``EX``.  Measured, not assumed: the
        probe triple under ``tests/fixtures/nec2_symmetry/`` puts an ``NT``
        under a live ``GX 2 100`` and the oracle's answer is byte-identical to
        the hand-expanded deck carrying ONE card as written, while the deck
        carrying one card per copy differs.  So the endpoints resolve against
        the fully generated structure, image tags and all, and the card
        attaches exactly once, exactly where it is addressed.
        """
        if self._network_destroyer is not None:
            raise DeckError(
                f"{card.mnemonic} with an interposed {self._network_destroyer} "
                f"card between it and an earlier network card is not supported "
                f"by this engine (momwire#456): NEC silently DESTROYS every "
                f"TL/NT read before such a card, so this deck's earlier network "
                f"cards would vanish with no diagnostic while still being "
                f"echoed in its DATA CARD list as read — keep a deck's TL/NT "
                f"cards contiguous (only PT, PQ and MP may sit between them)"
            )
        ends = ((card.i(0), card.i(1)), (card.i(2), card.i(3)))
        for tag, seg in ends:
            if seg < 1:
                # NEC halts the whole run here — the message quoted is its
                # own, printed by ISEGNO — and it does so whether or not the
                # paired tag is zero, which is why this reads the segment
                # field alone (probes ``neg_seg``, ``c_tag0_zero``,
                # ``c_tag0_neg``).  It matters because `locate` reads a
                # nonpositive segment as 1, so without this guard a deck NEC
                # refuses outright would quietly attach to the wrong segment.
                raise DeckError(
                    f"{card.mnemonic} addresses segment {seg} of "
                    + (f"tag {tag}" if tag else "the structure")
                    + ", which is not a segment: NEC halts on this card with "
                    "CHECK DATA, PARAMETER SPECIFYING SEGMENT POSITION IN A "
                    "GROUP OF EQUAL TAGS MUST NOT BE ZERO — a network endpoint "
                    "names one segment, so its segment number must be 1 or more"
                )
        if card.mnemonic == "TL" and card.f(4) == 0.0:
            # NEC aborts reading the deck on this one rather than running a
            # line of no impedance (probe ``zero_z0``: "Error reading input
            # file - aborting").  A short TL card reaches here too, and
            # should: a card that names two endpoints and no line is not a
            # transmission line.
            raise DeckError(
                "TL with a zero characteristic impedance is not a "
                "transmission line — NEC aborts reading the deck on this "
                "card; Z0 must be nonzero, and its SIGN, not its magnitude, "
                "is what selects a crossed line"
            )
        self._networks.append(
            NetworkCard(
                kind=card.mnemonic,
                end_a=self.structure.resolve(*ends[0]),
                end_b=self.structure.resolve(*ends[1]),
                address_a=ends[0],
                address_b=ends[1],
                payload=tuple(card.f(k) for k in range(4, 10)),  # type: ignore[arg-type]
                # Retention runs from HERE (spec ``#network-retention``): an
                # execute card already read is answered without this network,
                # which is what the oracle prints.
                first_group=len(self.groups),
            )
        )

    # -- requests ----------------------------------------------------------

    def _far_field(self, card: Card) -> FarFieldRequest:
        mode = card.i(0)
        if mode not in _RP_MODES:
            raise DeckError(
                f"RP mode {mode} is not supported by this engine "
                f"(modes {', '.join(str(m) for m in sorted(_RP_MODES))} only)"
            )
        # momwire#490: a cliff request over a ground with NO second medium
        # stated.  An all-zero EPSR2/SIG2 pair is no medium, not a vacuum one
        # (it is what a bare GN writes when it clears a GD), and the oracle's
        # own pattern table is all-NaN in this state — measured 2026-08-21 on
        # every route into it (no GD at all, empty GD, GD cleared by a later
        # GN).  Serving the vacuum-image cliff momwire used to compute here
        # was a confident wrong answer; the state gets a sentence instead.
        # A cliff in FREE SPACE stays served: with no ground there is no
        # image for the medium to steer, and the oracle prints the block and
        # moves no number.
        if mode != 0 and self._ground is not None:
            second = self._second_medium
            if second is None or (second.eps_r == 0.0 and second.sigma == 0.0):
                raise DeckError(
                    f"RP {mode} asks for a cliff pattern over a ground with "
                    f"no second medium stated (an all-zero EPSR2/SIG2 pair "
                    f"is no medium, not a vacuum one); state the far side "
                    f"with a GD card, or use RP 0"
                )
        return FarFieldRequest(
            mode=mode,
            n_theta=max(card.i(1), 1),
            n_phi=max(card.i(2), 1),
            theta0_deg=card.f(4),
            phi0_deg=card.f(5),
            d_theta_deg=card.f(6),
            d_phi_deg=card.f(7),
            range_m=card.f(8),
        )

    def _near_coordinates(self, card: Card) -> int:
        """An ``NE``/``NH`` card's coordinate system, or the refusal.

        Rectangular only in this dialect.  nec2c reads ``I1 = 1`` as a
        spherical grid, but its table of the same card walks a different
        point order from the one NEC-4.2 and NEC-5 print (checked on a
        ``2, 4, 3`` grid, 2026-10-05) and no capture pins its layout, so the
        nec2 door keeps refusing it.  The nec4 dialect overrides this
        (momwire#1352).
        """
        if card.i(0) != 0:
            raise DeckError(
                f"{card.mnemonic} coordinate system {card.i(0)} (spherical) is "
                f"not supported by this engine; rectangular (0) only"
            )
        return 0

    def _near_field(self, card: Card) -> NearFieldRequest:
        coordinates = self._near_coordinates(card)
        if isinstance(self._ground, tuple) and self._ground[0] == "finite-fast":
            # GN 0's reflection-coefficient model is a far-field construction
            # and no near field has been measured against it (momwire#550's
            # scope note). GN 2 is served since momwire#1336: the near field
            # over the Sommerfeld ground is the NEC-5 seam's composition,
            # direct + C2*image + remainder, through `momwire._near_readout`.
            # The cells a finite-ground composition cannot answer (a point in
            # the soil, a point on a ground contact, a buried deck) need the
            # geometry and refuse at the portal.
            raise DeckError(REFUSE_NEAR_FIELD_REFL_COEF.format(card=card.mnemonic))
        return NearFieldRequest(
            magnetic=card.mnemonic == "NH",
            coordinates=coordinates,
            counts=(max(card.i(1), 1), max(card.i(2), 1), max(card.i(3), 1)),
            origin=(card.f(4), card.f(5), card.f(6)),
            step=(card.f(7), card.f(8), card.f(9)),
        )

    def _print_control_card(self, card: Card) -> PrintControl:
        """``PT`` — a persistent toggle on the element-current table.

        ``-1`` suppresses it, ``-2`` restores it, ``0`` with a real range
        prints only those segments, and every other flag is the ordinary full
        report.  An all-zero range means "no restriction" rather than "no
        rows".
        """
        flag = card.i(0)
        if flag == -1:
            return PrintControl(suppressed=True)
        tag, first, last = card.i(1), card.i(2), card.i(3)
        if flag == 0 and (first or last):
            return PrintControl(
                elements=self.structure.wire_of_segment_range(tag, first, last)
            )
        return PrintControl()

    def _pq(self, card: Card) -> None:
        """``PQ`` — charge-density print control (spec ``#pq--charge-print-
        control``).

        Accepted in every form since momwire#652, which gave this engine the
        ``CHARGE DENSITIES`` report the card asks for.  The card selects what
        is PRINTED and changes nothing about the solve, so the deck model
        records nothing: the portal reads the card itself, the way it reads
        ``PT`` (see ``momwire.dropin.nec2c._portal.ChargePrintControl``, which
        carries the measured form-by-form semantics). Its four integers are
        read here all the same, so a NaN or an infinity among them refuses by
        card and field (`Card.i`) rather than fail in the printout.
        """
        for k in range(4):
            card.i(k)

    def _multiprocessing_card(self, card: Card) -> tuple[int, int]:
        """``MP`` — advisory, and read strictly: NEC's integer-field reader
        refuses a fractional field, and so does this one."""
        for k in (0, 1):
            if card.f(k) != float(card.i(k)):
                raise DeckError(
                    f"MP field {k + 1} must be an integer, not {card.f(k)!r}"
                )
        return card.i(0), card.i(1)

    # -- execution ---------------------------------------------------------

    def _unarmed_execute(self, card: Card) -> None:
        """An execute card that runs nothing (the arming rule above).

        A further ``RP``/``NE``/``NH`` asks for one more table of the run
        before it, so it is read as strictly as the card that ran: a form
        this dialect refuses is refused here too, not skipped because nothing
        was solved for it.  The rule was the nec4 dialect's first
        (momwire#1463), and is both dialects' since momwire#1611: nec2c
        prints that table as well (oracle ``5b4az.ae6ty.1.17``, the four
        decks of momwire#1465 in ``tests/fixtures/nec_portal/``), and the
        nec2 portal prints it since.  An idle ``XQ`` reads no field.
        """
        if card.mnemonic == "RP":
            self._far_field(card)
        elif card.mnemonic in ("NE", "NH"):
            self._near_field(card)

    def _execute(self, card: Card) -> None:
        if not self._armed and self._executed:
            # An execute card with nothing new since the previous one runs
            # nothing; an RP/NE/NH prints one more table of the run before
            # it (`_unarmed_execute`), an XQ only its echo.
            self._unarmed_execute(card)
            self.groups.append(None)
            return
        request: FarFieldRequest | NearFieldRequest | None = None
        if card.mnemonic == "RP":
            request = self._far_field(card)
        elif card.mnemonic in ("NE", "NH"):
            request = self._near_field(card)
        refilled = self._fresh_fr or not self._executed
        self.groups.append(
            _PendingGroup(
                sources=tuple(self._sources),
                frequencies=self._frequencies
                if self._fresh_fr
                else self._frequencies[-1:],
                request=request,
                print_control=self._print_control,
                extended_kernel=self._extended_kernel,
                multiprocessing=self._multiprocessing,
                environment=Environment(
                    ground=self._ground,
                    # No card moves the plane; it is always z = 0 (spec
                    # ``#gn--ground-parameters``).
                    ground_z=0.0,
                    # The second medium travels AS STATED, including under a
                    # perfect ground — ``GN 1`` + ``GD`` is how both frontends
                    # spell MININEC-type ground and it is served letter-
                    # faithfully to NEC-2 (momwire#487; decision record
                    # ``docs/design/mininec-ground-idiom.md``, which retired
                    # momwire#458's refusal here).  Two facts that refusal
                    # encoded stay true and stay worth knowing:
                    #
                    # * an all-zero ``EPSR2``/``SIG2`` pair is NO MEDIUM, not
                    #   a vacuum one — it is what a bare ``GN 1`` writes into
                    #   these same four /FPAT/ slots when it clears a cliff.
                    #   The cliff path collapses it to vacuum instead and is
                    #   wrong to (momwire#490); nothing on THIS side of the
                    #   record depends on the difference.
                    # * only ``RP 2``/``RP 3`` ever read the record.  Under
                    #   ``RP 0`` or a request-less execute the medium is
                    #   carried and never consulted, which is exactly what
                    #   the oracle does — byte-level, banner ``PERFECT
                    #   GROUND``, the ``GD`` echo its only trace.
                    second_medium=self._second_medium,
                ),
                refilled=refilled,
                refilled_partial=self._operator_dirty and not refilled,
                loads=tuple(self._live),
                materials=self._material_state(),
            )
        )
        self._executed += 1
        self._fresh_fr = False
        self._operator_dirty = False
        self._armed = False
        self._sources_stale = True

    # -- the loop ----------------------------------------------------------

    def feed(self, text: str) -> None:
        for line in text.splitlines():
            head = line.strip().replace(",", " ").split()
            if (
                head
                and (message := self._refused_by_name.get(head[0].upper())) is not None
                and not (head[0].upper() == "KH" and self._kh_served())
            ):
                # By-name refusals fire BEFORE the tokenizer converts fields
                # (#486): SY's fields are 4nec2 symbolic expressions, so the
                # generic NON-NUMERICAL CHARACTER error would otherwise outrun
                # the sentence that names the card — same reason the network
                # contiguity guard runs before field reads.  `card()` keeps
                # its own roster check for callers that arrive with a Card.
                raise DeckError(message)
            card = parse_card(line)
            if card is None:
                continue
            if card.mnemonic in _TERMINATORS:
                # Everything after the terminator is a new deck.
                break
            self.card(card)
        # Always close the geometry section, so a deck that never sent a GE
        # (or a data card) still gets its geometry refusals.
        _ = self.structure

    # The cards an LD run survives (`_LD_RUN_TRANSPARENT`); the nec4 dialect
    # adds EK.
    _ld_run_transparent = _LD_RUN_TRANSPARENT

    def card(self, card: Card) -> None:
        if card.mnemonic == "LD":
            self._ld_opens_run = not self._ld_run_open
            if self._ld_opens_run:
                # The first LD of a new run: NEC discards every load the
                # earlier runs put in force (momwire#1812).
                self._discard_loads()
            self._ld_run_open = True
        elif card.mnemonic not in self._ld_run_transparent:
            self._ld_run_open = False
        if card.mnemonic in ("CM", "CE"):
            text = card.text
            self.comments.append(text)
            if (qq := _directive(text, "QQ")) and qq > 0:
                self.quiet = True
            if (ff := _directive(text, "FF")) is not None:
                self.reduced_field = ff
            return
        if card.mnemonic == "KH" and self._kh_served():
            self._kh(card)
            return
        if (message := self._refused_by_name.get(card.mnemonic)) is not None:
            raise DeckError(message)
        if card.mnemonic in _ARMING_CARDS:
            # Above the network dispatch below, so TL/NT arm through the one
            # set the spec's ``#arming`` publishes rather than through a
            # second rule written out by hand.  No geometry card is in the
            # set, so the order against `_GEOMETRY_CARDS` does not matter.
            self._armed = True
            if card.mnemonic in _OPERATOR_CARDS and self._executed:
                self._operator_dirty = True
        if card.mnemonic in _NETWORK_CARDS:
            self._network(card)
            return
        if self._networks and card.mnemonic not in _NETWORK_TRANSPARENT:
            # The first such card ARMS the contiguity refusal; a second one
            # must not overwrite the mnemonic, because the deck's mistake is
            # the first interposition and that is the card the message should
            # name (spec ``#network-contiguity``).
            if self._network_destroyer is None:
                self._network_destroyer = card.mnemonic
        if card.mnemonic == "GW" and (why := gw_field_refusal(card)) is not None:
            # On the card, as the nec5 reader asks it, rather than when the
            # geometry is built: the C++ reader asks it in the same place.
            raise DeckError(why)
        if card.mnemonic in self._geometry_mnemonics:
            self._geometry(card)
            return
        if card.mnemonic == "GN":
            self._gn(card)
            return
        if card.mnemonic == "GD":
            self._gd(card)
            return
        if card.mnemonic == "FR":
            self._fr(card)
            return
        if card.mnemonic == "EX":
            self._ex(card)
            return
        if card.mnemonic == "LD":
            self._ld(card)
            return
        if card.mnemonic == "IS":
            self._is(card)
            return
        if card.mnemonic == "EK":
            self._ek(card)
            return
        if card.mnemonic == "PT":
            self._print_control = self._print_control_card(card)
            return
        if card.mnemonic == "PQ":
            self._pq(card)
            return
        if card.mnemonic == "MP":
            self._multiprocessing = self._multiprocessing_card(card)
            return
        if card.mnemonic in _EXECUTE_CARDS:
            self._execute(card)
            return
        raise DeckError(f"unrecognised NEC card {card.mnemonic!r}")

    # -- the model ---------------------------------------------------------

    def _material_state(self) -> tuple:
        """The ``LD 5`` / ``LD 2`` / ``LD 3`` wire materials in force now —
        compared across execute cards, so dicts are frozen into sorted
        tuples.  ``IS`` is absent: it refuses after an execute card."""
        return (
            self._global_conductivity,
            tuple(sorted(self._wire_conductivity.items())),
            self._global_distributed,
            tuple(sorted(self._wire_distributed.items())),
        )

    def _material_for(self, wire: int, state: tuple) -> WireMaterial | None:
        global_conductivity, wire_conductivity, global_distributed, wire_distributed = (
            state
        )
        conductivity = dict(wire_conductivity).get(wire, global_conductivity)
        insulation = self._wire_insulation.get(wire)
        distributed = dict(wire_distributed).get(wire, global_distributed)
        if distributed is not None and distributed.c:
            # The card's capacitance field, folded with THIS wire's segment
            # length (momwire#1091, `_ld23`): C'·d² farad-metres is the
            # per-metre series capacitance whose integral over one segment
            # is NEC's lumped C'·d.
            piece = self.structure.wires[wire]
            d = piece.length / piece.n_seg
            distributed = replace(distributed, c=distributed.c * d * d)
        if conductivity is not None and self._nec2c_skin:
            # nec2c reads LD 5 as the strong-skin-effect surface impedance at
            # every skin depth (momwire#2400), a per-metre series term the
            # wire's distributed RLC carries beside any LD 2 / LD 3 of its
            # own, so the two still ADD as in NEC.
            skin = nec2c_skin(self.structure.wires[wire].radius, conductivity)
            if distributed is None:
                distributed = DistributedRLC("series", skin=skin)
            else:
                distributed = replace(distributed, skin=skin)
            conductivity = None
        if conductivity is None and insulation is None and distributed is None:
            return None
        if insulation is not None:
            radius, eps_r = insulation
            return WireMaterial(
                conductivity=conductivity,
                insulation_radius=radius,
                insulation_eps_r=eps_r,
                distributed_rlc=distributed,
            )
        return WireMaterial(conductivity=conductivity, distributed_rlc=distributed)

    def _loads_and_materials(
        self,
    ) -> tuple[tuple[tuple[int, float, LoadSpec], ...], dict[int, int], tuple]:
        """The model's load union, each log index's place in it, and the wire
        materials every group solves with (momwire#1069).

        The union is the loads in force at SOME execute card, in log order,
        so a load cleared by ``LD -1`` before any card ran it never cuts a
        gap.  A deck with no execute card keeps what is in force at its end.

        The materials enter the FILL rather than the port algebra, and the
        fill is one per operating point, not per group.  So a deck whose
        ``LD 5`` / ``LD 2`` / ``LD 3`` state differs between two of its
        execute cards refuses rather than answer one group with the other's
        metal.  A material card after the last execute card reaches no run,
        exactly as in NEC, so the groups' common state is used, not the
        deck's final one.
        """
        ran = [pending for pending in self.groups if pending is not None]
        if not ran:
            used = sorted(set(self._live))
            states = [self._material_state()]
        else:
            used = sorted({index for pending in ran for index in pending.loads})
            states = [pending.materials for pending in ran]
        if any(state != states[0] for state in states[1:]):
            raise DeckError(
                "LD 2 / LD 3 / LD 5 wire loading that changes between execute "
                "cards is not supported by this engine (momwire#1069): a "
                "material enters the matrix fill, which is shared by every "
                "group at one frequency — run each loading as its own deck"
            )
        place = {index: k for k, index in enumerate(used)}
        loads = tuple(self._load_log[index] for index in used)
        return loads, place, states[0]

    def _feeds_and_groups(
        self, structure: Nec2Structure, place: dict[int, int] | None = None
    ) -> tuple[tuple[tuple[int, float, complex], ...], tuple[ExecuteGroup | None, ...]]:
        """The union feed set and the final :class:`ExecuteGroup` tuple.

        Every EX segment across every group becomes a port in one union set,
        in discovery order (spec ``#one-geometry-one-port-set``); a group's
        own drive is then a voltage vector over that set, zero at a port it
        did not drive.  This is the second pass over `self.groups`'
        `_PendingGroup` records that resolves NEC addresses into the model's
        own (wire, arclength) terms once every group has been read.
        """
        order: list[tuple[int, int]] = []
        position: dict[tuple[int, int], int] = {}
        resolved: list[tuple[int, float]] = []
        discovery_volts: list[complex] = []
        for pending in self.groups:
            if pending is None:
                continue
            for tag, seg, volts in pending.sources:
                key = (tag, seg)
                if key not in position:
                    position[key] = len(order)
                    order.append(key)
                    resolved.append(structure.resolve(tag, seg))
                    discovery_volts.append(volts)

        feeds = tuple(
            (wire, arclength, discovery_volts[i])
            for i, (wire, arclength) in enumerate(resolved)
        )

        groups: list[ExecuteGroup | None] = []
        for pending in self.groups:
            if pending is None:
                groups.append(None)
                continue
            voltages = [0j] * len(order)
            for tag, seg, volts in pending.sources:
                voltages[position[(tag, seg)]] = volts
            groups.append(
                ExecuteGroup(
                    frequencies=pending.frequencies,
                    voltages=tuple(voltages),
                    request=pending.request,
                    print_control=pending.print_control,
                    extended_kernel=pending.extended_kernel,
                    multiprocessing=pending.multiprocessing,
                    refilled=pending.refilled,
                    refilled_partial=pending.refilled_partial,
                    environment=pending.environment,
                    loads=None
                    if place is None
                    else tuple(sorted(place[index] for index in pending.loads)),
                )
            )
        return feeds, tuple(groups)

    def model(self) -> DeckModel:
        if not self._saw_ex:
            raise DeckError("deck has no EX card — nothing drives the structure")
        structure = self.structure
        loads, place, materials = self._loads_and_materials()
        wires = tuple(
            DeckWire(
                vertices=(piece.p1, piece.p2),
                radius=structure.wires[piece.wire].radius,
                edge_elements=(piece.n_seg,),
                material=self._material_for(piece.wire, materials),
            )
            for piece in structure.pieces
        )
        feeds, groups = self._feeds_and_groups(structure, place)
        # momwire#489: GE's SIGN, at the one combination where ignoring it
        # would serve a silently different answer than the oracle.  A negative
        # GE declares the plane while asking for NO ground-contact current
        # expansion, and nec2c's two readings of a grounded quarter-wave
        # vertical differ wildly (GE 1: 39.8+23.3j; GE -1: 57-4012j).
        # momwire's contact machinery interpolates unconditionally — the GE 1
        # treatment — so a GE -1 deck whose wire actually stands in the plane
        # under a ground refuses by name instead.  The contact test is
        # nec2c's own (conect): |z| within _SMIN of the end's segment length.
        # GE -1 with every wire clear of the plane serves as before (the sign
        # then moves printout connection columns only), as does GE -1 in free
        # space, where no image exists to disagree about.
        #
        # A CROSSING JUNCTION is not a contact end (antennaknobs plan U3). In
        # NEC-4/NEC-5 decks GE -1 is also the flag for buried and
        # interface-crossing wires, which are joined above and below at z = 0.
        # There the current continues into the buried member, so nothing ends
        # on the plane, and the crossing serve is the model regardless of the
        # sign. Only a FREE end in the plane refuses: an in-plane node with no
        # wire continuing both above and below.
        #
        # momwire#1457: GE 0 over a ground reads the same way.  It declares no
        # plane, so NEC leaves an end standing in it unconnected, exactly as
        # GE -1 does: a 10 m vertical at 7 MHz with its foot at z = 0 over
        # GN 1 prints 47.902 - j6779.0 under GE 0 and under GE -1 on nec2c
        # and on licensed NEC-4.2 alike, and 32.364 - j32.501 under GE 1
        # (Sommerfeld and GN 0 grounds split the same way).  This engine
        # connected it, the GE 1 answer, so GE 0 refuses with GE -1 here.  A
        # GE 0 deck with buried wires is left to the momwire#2210 refusal
        # below, which names its real mistake.
        ge_zero = not structure.ground_plane_flag
        if not structure.ground_plane_interpolates:
            grounded = any(
                g is not None and g.environment.ground is not None for g in groups
            ) or (not groups and self._ground is not None)
            buried = any(
                min(float(w.p1[2]), float(w.p2[2])) < -_SMIN * (w.length / w.n_seg)
                for w in structure.wires
            )
            if grounded and not (ge_zero and buried):
                for w in structure.wires:
                    tol = _SMIN * (w.length / w.n_seg)
                    for p, other in ((w.p1, w.p2), (w.p2, w.p1)):
                        if abs(float(p[2])) > tol or _crossing_junction_at(
                            structure.wires, p, tol
                        ):
                            continue
                        if float(other[2]) < -tol:
                            # momwire#2222: the end of a BURIED wire, not a
                            # contact.  Free, the solver reads it as ending
                            # in the soil (`_medium_spec.soil_free_ends`);
                            # joined to other buried wires, the solver's own
                            # refusal names it.
                            continue
                        if ge_zero:
                            raise DeckError(
                                f"GE 0 declares no ground plane, and wire "
                                f"{w.tag}'s end stands in the plane "
                                f"(z = {float(p[2]):g}) over a ground: NEC "
                                f"leaves that end unconnected there, as it "
                                f"does under GE -1 (momwire#1457), and this "
                                f"engine serves the interpolated (GE 1) "
                                f"contact only — write GE 1, or lift the wire "
                                f"clear of the plane"
                            )
                        if buried:
                            # Never "write GE 1" here: GE 1 is refused for a
                            # deck with buried wires (momwire#2210).
                            raise DeckError(
                                f"wire {w.tag}'s end stands in the ground "
                                f"plane (z = {float(p[2]):g}) on a deck with "
                                f"buried wires, and nothing below continues "
                                f"it: a contact beside buried wires is not "
                                f"served.  Join it to a buried wire at that "
                                f"point (a crossing junction, served under "
                                f"GE -1), or lift it clear of the plane"
                            )
                        raise DeckError(
                            f"GE -1 declares the ground plane without the "
                            f"ground-contact current expansion, and wire "
                            f"{w.tag}'s end stands in the plane "
                            f"(z = {float(p[2]):g}); this engine serves "
                            f"the interpolated (GE 1) contact only — "
                            f"write GE 1, or lift the wire clear of the "
                            f"plane"
                        )
        # momwire#2210: GE -1 is also the card a structure with buried wires
        # is written with (above).  Under GE 0 or GE 1 a wire below a
        # SOMMERFELD interface would be served with GE -1's meaning, so the
        # deck is refused by name.  The other grounds have their own refusal
        # for a buried wire.
        if not structure.ground_plane_flag or structure.ground_plane_interpolates:
            finite = any(
                g is not None and _is_finite_ground(g.environment.ground)
                for g in groups
            ) or (not groups and _is_finite_ground(self._ground))
            if finite:
                for w in structure.wires:
                    tol = _SMIN * (w.length / w.n_seg)
                    zmin = min(float(w.p1[2]), float(w.p2[2]))
                    if zmin < -tol:
                        ge = "1" if structure.ground_plane_interpolates else "0"
                        raise DeckError(
                            f"wire {w.tag} runs below the ground plane (min z = "
                            f"{zmin:g} m) on a deck whose GE card says GE {ge}; "
                            f"GE {ge} declares a structure on or above the "
                            f"ground, and a structure with buried wires is "
                            f"written with GE -1 - write GE -1, or raise the "
                            f"wire to the surface"
                        )
        return DeckModel(
            wires=wires,
            feeds=feeds,
            loads=loads,
            ground=self._ground,
            ground_z=0.0,
            second_medium=self._second_medium,
            ground_plane_flag=structure.ground_plane_flag,
            ground_plane_interpolates=structure.ground_plane_interpolates,
            groups=groups,
            comments=tuple(self.comments),
            quiet=self.quiet,
            reduced_field=self.reduced_field,
            deferred=(),
            networks=tuple(self._networks),
            interaction_range=self._kh_range,
        )


def parse_nec2(text: str, *, nec2_far_approx: bool | None = None) -> DeckModel:
    """Parse one ``nec2`` deck body into a :class:`DeckModel`.

    `nec2_far_approx` is the opt-in feature's value for this deck (None
    defers to MOMWIRE_X_NEC2_FAR_APPROX): on, a KH card is read into
    :attr:`DeckModel.interaction_range`; off, it is refused as always."""
    return parsed_with_structure(_Nec2Parser(nec2_far_approx), text)[0]


def parsed_with_structure(
    parser: _Nec2Parser, text: str
) -> tuple[DeckModel, Nec2Structure]:
    """``text`` read by ``parser``: the model, and the geometry the parser
    built on the way to it (`build_geometry` over the deck's geometry cards,
    run once). The nec2c portal's printout reads that geometry too, and
    building it a second time was half of a large deck's parse
    (momwire#1929). Nothing reads or writes the structure after `model`, so
    handing it on shares nothing a caller could disturb."""
    parser.feed(text)
    return parser.model(), parser.structure
