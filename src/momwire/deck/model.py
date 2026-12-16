"""The dialect-neutral deck model.

``momwire.deck.parse()`` returns a :class:`DeckModel` whatever dialect it
read.  The normative contract for this module — the model's vocabulary, and
card by card what every dialect front-end must put in it — is the reference
page ``site/src/content/docs/reference/deck-grammar-nec2.md`` ("The nec2 deck
dialect"), section ``#the-deckmodel``.  The code may not drift from that page
without a test going red; the tests cite its anchors.

The model speaks momwire's language and only momwire's: wires, arclengths,
feeds, gaps, loads, grounds.  NEC's tags, segment numbers and card mnemonics
stop at the dialect front-end.  A second dialect (a NEC-5 flavour is the
probable second) is a second parser, not a second model, so anything a
consumer needs in *card* terms — an echo, a table addressed by segment —
travels alongside the model rather than inside it.

Nothing here is populated by the geometry front-end alone: ``wires`` and the
Every field here is a dialect front end's to fill and
:func:`~momwire.deck.build_solver`'s to read; ``node_gaps`` is the one the
``nec2`` dialect never writes, and it is here anyway because it is how a
NEC-5 dialect's segment-end sources will land.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .._wire_loading import DistributedRLC, rlc_impedance
from ._cards import DeckError, ld_rlc_refusal

__all__ = [
    "DeckModel",
    "DeckWire",
    "WireMaterial",
    "LoadSpec",
    "SecondMedium",
    "Environment",
    "FarFieldRequest",
    "NearFieldRequest",
    "PrintControl",
    "ExecuteGroup",
    "NetworkCard",
]


# A point is a plain 3-tuple of floats rather than an ndarray: the model is a
# frozen, hashable, comparable record (a solver cache keys on it), and numpy
# arrays are neither.  Consumers that want (M, 3) call np.asarray themselves.
Point = tuple[float, float, float]


@dataclass(frozen=True)
class WireMaterial:
    """A wire's optional material: finite conductivity and/or a dielectric
    jacket.

    Both are per *wire* — never per element — because both are wire
    properties in every dialect that has them (NEC's ``LD 5`` and ``IS``),
    and because momwire's solvers take one value per wire.  This is the
    model's "insulation" record; the spec folds it into the wire row rather
    than giving it a top-level field.
    """

    # Mhos/metre.  None is a perfect conductor (momwire's default).
    conductivity: float | None = None
    # Jacket outer radius in metres and its relative permittivity.  Both or
    # neither: a jacket with no radius is not a jacket.
    insulation_radius: float | None = None
    insulation_eps_r: float | None = None
    # NEC's ``LD 2`` / ``LD 3`` per-metre RLC (momwire#1088), the third
    # per-metre series term beside the two above.  A wire may carry it and
    # a conductivity at once: they ADD in
    # :func:`~momwire._wire_loading.series_impedance_per_wire`, so this is
    # a fourth optional field rather than an alternative to the first.
    distributed_rlc: DistributedRLC | None = None
    # The jacket's dielectric loss tangent (momwire#765).  None is a lossless
    # jacket, and it means nothing without ``insulation_radius``.  Last so the
    # positional order of the fields above is unchanged.
    insulation_loss_tangent: float | None = None

    def __post_init__(self) -> None:
        if self.insulation_loss_tangent is not None and self.insulation_radius is None:
            raise ValueError(
                "insulation_loss_tangent needs a jacket (insulation_radius)"
            )


@dataclass(frozen=True)
class DeckWire:
    """One conductor: a polyline of ``M`` vertices, ``M-1`` edges.

    ``edge_elements[k]`` is how many solver elements edge ``k`` carries, so a
    wire's element boundaries are exactly the deck's — no remeshing happens
    between a card and a matrix row.  ``radius`` is carried per wire with no
    averaging across the structure.

    The ``nec2`` front-end emits two-vertex wires (a ``GW`` card is a straight
    wire, and a wire another wire's end lands on mid-span is *split* at that
    point so the crossing is a shared wire END — see the spec's
    ``#connections``).  Longer polylines are legal and a NEC-5 dialect will
    produce them; nothing downstream may assume ``M == 2``.
    """

    vertices: tuple[Point, ...]
    radius: float
    edge_elements: tuple[int, ...]
    material: WireMaterial | None = None

    def __post_init__(self) -> None:
        if len(self.vertices) < 2:
            raise ValueError("a wire needs at least two vertices")
        if len(self.edge_elements) != len(self.vertices) - 1:
            raise ValueError(
                f"edge_elements has {len(self.edge_elements)} entries for "
                f"{len(self.vertices) - 1} edges"
            )
        if self.radius <= 0.0:
            raise ValueError(f"wire radius must be > 0, got {self.radius}")

    @property
    def edge_lengths(self) -> tuple[float, ...]:
        return tuple(
            math.dist(a, b) for a, b in zip(self.vertices[:-1], self.vertices[1:])
        )

    @property
    def length(self) -> float:
        return math.fsum(self.edge_lengths)

    @property
    def n_elements(self) -> int:
        return sum(self.edge_elements)

    def point_at(self, arclength: float) -> Point:
        """The point ``arclength`` metres along the polyline from vertex 0.

        Clamped at both ends: an arclength off the wire is a caller bug, but
        a clamp keeps a rounding-noise overshoot from producing a point off
        the conductor.
        """
        remaining = arclength
        lengths = self.edge_lengths
        for k, seg_len in enumerate(lengths):
            if remaining <= seg_len or k == len(lengths) - 1:
                t = 0.0 if seg_len == 0.0 else max(0.0, min(1.0, remaining / seg_len))
                a, b = self.vertices[k], self.vertices[k + 1]
                return tuple(ai + (bi - ai) * t for ai, bi in zip(a, b))  # type: ignore[return-value]
            remaining -= seg_len
        raise AssertionError("unreachable: a wire always has one edge")


@dataclass(frozen=True)
class LoadSpec:
    """A lumped impedance stamped at a point on a wire.

    ``kind`` is ``"series"`` (R + jωL + 1/jωC), ``"parallel"`` (their parallel
    combination) or ``"fixed"`` (a frequency-independent ``r + 1j*x``).  The
    load is stamped as a port impedance *outside* the solver — see the spec's
    ``#one-geometry-one-port-set`` — so it costs a gap in the fill and nothing
    else.
    """

    kind: str
    r: float = 0.0
    l: float = 0.0  # noqa: E741 — NEC's own field name for the inductance
    c: float = 0.0
    x: float = 0.0

    def __post_init__(self):
        why = ld_rlc_refusal(self.kind, self.r, self.l, self.c)
        if why is not None:
            raise DeckError(why)

    def impedance(self, freq_hz: float) -> complex:
        omega = 2.0 * math.pi * freq_hz
        if self.kind == "fixed":
            return complex(self.r, self.x)
        if self.kind in ("series", "parallel"):
            # The arithmetic — INCLUDING the zero convention, where an
            # absent element drops out of its branch rather than shorting a
            # series one or opening a parallel one — lives in
            # `_wire_loading.rlc_impedance`, because the per-metre reading
            # of the same three fields (``LD 2``/``LD 3``, momwire#1088)
            # needs it too and two copies of a convention this easy to get
            # subtly different would eventually disagree.  The UNITS are
            # the caller's: ohms/henries/farads here, per metre there.
            if self.r == 0.0 and self.l == 0.0 and self.c == 0.0:
                return 0j  # series: a parallel one refuses in __post_init__
            return complex(rlc_impedance(self.kind, self.r, self.l, self.c, omega))
        raise ValueError(f"unknown load kind {self.kind!r}")


@dataclass(frozen=True)
class SecondMedium:
    """A second ground medium and the edge where medium 1 stops.

    It reaches an answer only through a far-field request's cliff modes; the
    moment method never sees it (spec ``#gd--additional-ground-medium``).
    """

    eps_r: float = 0.0
    sigma: float = 0.0
    edge_distance: float = 0.0
    height: float = 0.0


@dataclass(frozen=True)
class Environment:
    """The half-space a run sits over: the ground, its plane, and the second
    medium of a cliff.

    The three spellings are :class:`DeckModel`'s own, gathered into one value
    because a deck states them together and because they are a PER EXECUTE
    GROUP quantity: a ground card arms the next execute card (spec
    ``#arming``), so one deck may run once in free space and once over ground
    and each group is answered over whatever the cards had reached by then.
    :attr:`ExecuteGroup.environment` is the environment in force at that
    group's execute card; ``DeckModel``'s own three fields are the deck's
    LAST one (spec ``#the-deckmodel``).

    Only :attr:`ground` and :attr:`ground_z` reach the matrix.
    :attr:`second_medium` is read by a far-field request's cliff modes alone,
    which is why a consumer keying a filled operator on the environment keys
    it on the ground.
    """

    # None (free space), "pec", or (model, eps_r, sigma) with model one of
    # "finite-fast" / "finite" — momwire's own spellings.
    ground: None | str | tuple[str, float, float] = None
    ground_z: float = 0.0
    second_medium: SecondMedium | None = None


@dataclass(frozen=True)
class FarFieldRequest:
    """A far-field pattern.  ``mode`` 0 is the plain space wave, 2 and 3 the
    linear and circular cliffs that read :class:`SecondMedium`."""

    mode: int = 0
    n_theta: int = 1
    n_phi: int = 1
    theta0_deg: float = 0.0
    phi0_deg: float = 0.0
    d_theta_deg: float = 0.0
    d_phi_deg: float = 0.0
    # 0 selects the gain-only form: the field columns carry the far-field
    # amplitude itself rather than the field at a range.
    range_m: float = 0.0


@dataclass(frozen=True)
class NearFieldRequest:
    """A grid of near-field samples, the first axis varying fastest.

    ``coordinates`` is the card's first field: ``0`` reads ``counts``,
    ``origin`` and ``step`` as ``(X, Y, Z)`` in metres; ``1`` (the nec4
    dialect only, momwire#1352) as ``(R, θ, φ)`` — R in metres, θ from the
    zenith and φ from +x in degrees.  The points either spells are
    :func:`momwire._near_readout.grid_points`.
    """

    magnetic: bool = False
    counts: tuple[int, int, int] = (1, 1, 1)
    origin: Point = (0.0, 0.0, 0.0)
    step: Point = (0.0, 0.0, 0.0)
    coordinates: int = 0


@dataclass(frozen=True)
class PrintControl:
    """Which element-current rows a run reports.

    ``elements`` is ``None`` for "no restriction" and otherwise a tuple of
    ``(wire, element)`` pairs, 0-based within the wire — the model's own
    addressing, not the dialect's.
    """

    suppressed: bool = False
    elements: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class ExecuteGroup:
    """One execute card's worth of state.

    A group is a voltage vector over :attr:`DeckModel.feeds`, a frequency
    list, the environment it sits in, and what it asks to be reported.
    ``voltages`` is parallel to ``feeds``: a port undriven in this group
    carries 0, which with a zero load collapses to a shorted gap — present in
    the matrix, invisible to the physics (spec ``#one-geometry-one-port-set``).
    """

    frequencies: tuple[float, ...] = ()
    voltages: tuple[complex, ...] = ()
    request: FarFieldRequest | NearFieldRequest | None = None
    print_control: PrintControl | None = None
    extended_kernel: bool = False
    # Advisory only, recorded so a consumer can echo it in the right block:
    # (processor count, block size).
    multiprocessing: tuple[int, int] | None = None
    # True when the operator this group is answered from had to be rebuilt —
    # a fresh frequency list, or the first group of the deck.
    refilled: bool = True
    # An OPERATOR card between two execute cards rebuilds the operator without
    # a new frequency list (spec ``#arming``).
    refilled_partial: bool = False
    # The ground and cliff in force AT THIS EXECUTE CARD.  A ground card arms
    # (spec ``#arming``), so this is not always the deck's — see
    # :class:`Environment`.  Last in the field order because the class is
    # public API: a positional construction written against an earlier
    # release keeps meaning what it meant.
    environment: Environment = field(default_factory=Environment)
    # The loads IN FORCE at this execute card, as indices into
    # :attr:`DeckModel.loads` (momwire#1069).  An ``LD`` arms (spec
    # ``#arming``) and ``LD -1`` clears, so a deck may run its first group
    # bare and its second loaded, and NEC answers each with its own: the
    # first group's printout says THIS STRUCTURE IS NOT LOADED and its
    # impedance is the bare antenna's.  ``None`` means every load in the
    # model, which is what a model built by hand, without per-group scoping,
    # has always meant; both dialect readers fill it.  Last for the reason
    # :attr:`environment` gives.
    loads: tuple[int, ...] | None = None


@dataclass(frozen=True)
class NetworkCard:
    """One two-port circuit attached between two points on the structure.

    NEC spells these ``TL`` (a transmission line) and ``NT`` (an explicit
    two-port admittance matrix); the spec's ``#tl--transmission-line`` and
    ``#nt--two-port-network`` are the normative field layouts.  Both are the
    same SHAPE — two endpoints and six reals — so they are one record with a
    :attr:`kind` discriminator rather than two.

    The record is deliberately *half* translated.  Its endpoints are in the
    model's own vocabulary — ``(wire index, arclength)``, the segment CENTRE,
    resolved exactly the way a feed's ``EX`` address is (spec
    ``#addressing``) — because addressing is the dialect's job and no consumer
    downstream of this module has ever heard of a tag.  Its :attr:`payload` is
    the card's six real fields VERBATIM, uninterpreted: what those six numbers
    mean is card semantics (a characteristic impedance and a sign that selects
    a crossed line, or three Y-matrix entries with a forced reciprocity), and
    that translation belongs to whoever composes the network with the antenna,
    not to the reader that resolved where it attaches.

    :attr:`address_a` / :attr:`address_b` keep the card's own ``(tag, seg)``
    pair alongside the resolved endpoint.  That is NEC vocabulary inside the
    model, which the rest of this module refuses on principle — it is here
    because the ``NETWORK DATA`` printout block is addressed in exactly those
    terms and reconstructing them from an arclength is not possible for a deck
    whose tags repeat.  Nothing in the physics reads them.
    """

    # "TL" or "NT" — the card that wrote this record.
    kind: str
    # (model wire index, arclength in metres) at each end.
    end_a: tuple[int, float] = (0, 0.0)
    end_b: tuple[int, float] = (0, 0.0)
    # The card's own NEC addressing, (tag, segment), for the printout only.
    address_a: tuple[int, int] = (0, 0)
    address_b: tuple[int, int] = (0, 0)
    # F1-F6 as the deck wrote them, zero-filled for a short card.  For TL:
    # Z0, length, then the two end shunt admittances (G, B) per end.  For NT:
    # Y11, Y12, Y22 as (real, imaginary) pairs.
    payload: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    # The first execute group this card is live for — the number of execute
    # cards that preceded it.  A network card is RETAINED from there to the
    # end of the deck (spec ``#network-retention``), so this is the whole of
    # its group scoping: 0 for the ordinary deck that states its networks
    # before the first execute card, and nonzero only for one that runs the
    # bare antenna first and then attaches a network.  A group EARLIER than
    # this one is answered with no network at all, which is what the oracle
    # prints (probe ``c_after_xq``).
    first_group: int = 0


@dataclass(frozen=True)
class DeckModel:
    """A parsed deck, in momwire's vocabulary.

    See the spec's ``#the-deckmodel`` for the normative field list.  Two of
    that table's rows are exposed here as derived properties rather than
    stored fields, because both are stated there as *per execute group*
    quantities: :attr:`frequencies` and :attr:`requests`.
    """

    # Ordered conductors.  Feed/load/gap indices address this tuple.
    wires: tuple[DeckWire, ...] = ()

    # (wire, arclength, volts) — a delta gap at a point on a wire.  The union
    # of every group's drive points, in discovery order; a group's own drive
    # is its ExecuteGroup.voltages vector over this list.
    feeds: tuple[tuple[int, float, complex], ...] = ()

    # (wire, vertex, volts) — a gap at a polyline KNOT rather than mid-span.
    # The nec2 dialect emits none; the seam exists because a NEC-5 dialect's
    # edge sources are exactly this.
    node_gaps: tuple[tuple[int, int, complex], ...] = ()

    # (wire, arclength, spec) — stamped at the same kind of point a feed is.
    # The UNION over every execute group, the way :attr:`feeds` is: each one
    # cuts its gap in every group's matrix, and a group stamps only the loads
    # its :attr:`ExecuteGroup.loads` names (momwire#1069).  A load in force at
    # no execute card at all is not here.
    loads: tuple[tuple[int, float, LoadSpec], ...] = ()

    # The deck's LAST environment (see :attr:`environment`).  A ground card
    # arms, so a deck may pass through several: the per-group value is
    # :attr:`ExecuteGroup.environment`, and these three are what the cards
    # had reached by the end of the deck.  Most decks state their ground once
    # before the first execute card, and then the two are the same thing.
    #
    # `ground` is None (free space), "pec", or (model, eps_r, sigma) with
    # model one of "finite-fast" / "finite" — momwire's own spellings.
    ground: None | str | tuple[str, float, float] = None
    ground_z: float = 0.0
    # The second medium of a cliff, read only by a far-field request's modes
    # 2 and 3.
    second_medium: SecondMedium | None = None
    # Whether the deck declared that it sits over a ground PLANE.  Not the
    # ground's physics — that is `ground` alone — but a structure-report
    # annotation the dialect records as written.
    ground_plane_flag: bool = False
    # The same card's SIGN: a positive `GE` asks for the ground-contact
    # current expansion.  Printout-only here — it names the interpolation
    # banner and a touching segment's connection column; the solve does not
    # read it (momwire#489).
    ground_plane_interpolates: bool = False

    # One entry per execute card, in deck order; None marks an execute card
    # that ran nothing (nothing had changed since the previous one).
    groups: tuple[ExecuteGroup | None, ...] = ()

    # The deck's free text, in card order, and the two directives a parser
    # consumes out of it rather than passing through.
    comments: tuple[str, ...] = ()
    quiet: bool = False
    reduced_field: int | None = None

    # Dialect front-ends that have not yet grown a card's semantics record
    # the card mnemonics they deferred here.  Empty in a finished dialect;
    # it exists so an unfinished one is honest rather than silent.
    deferred: tuple[str, ...] = field(default=())

    # The deck's TL/NT cards, in card order, endpoints resolved (spec
    # ``#tl--transmission-line`` / ``#nt--two-port-network``).  DECK-LEVEL and
    # not per group: a network card is retained across execute cards the way
    # an EX is (spec ``#network-retention``), so the set in force at a group
    # is the set in force at the deck's end.  Last in the field order for the
    # same reason `ExecuteGroup.environment` is: a positional construction
    # written against an earlier release keeps meaning what it meant.
    networks: tuple[NetworkCard, ...] = ()

    # Indices into :attr:`feeds` driven as CURRENT sources (the nec4
    # dialect's ``EX 6``, momwire#1295).  For these ports the feed's complex
    # amplitude, and each group's :attr:`ExecuteGroup.voltages` entry, is the
    # set current in AMPERES.  A consumer solves a sole current source as a
    # voltage drive rescaled so the source current comes out at that value,
    # and several sources with a current source among them as a phased drive:
    # the port voltages that deliver every set current at once, the voltage
    # sources keeping theirs.  Empty for every dialect but ``nec4``.  Last in the
    # field order for the reason :attr:`networks` gives.
    current_feeds: tuple[int, ...] = ()

    # True when the extended kernel in every group is the DIALECT's default
    # rather than something the deck asked for (momwire#1326): the ``nec4``
    # dialect, whose engine has one thin-wire model and ignores ``EK``.  A
    # default the basis or the deck cannot serve falls back to the reduced
    # kernel with an advisory (`build_solver`), where a request refuses —
    # the default is ours, not the deck's.  False for ``nec2``, whose ``EK``
    # card is the deck's own request.  Last for the reason :attr:`networks`
    # gives.
    extended_kernel_default: bool = False

    # The point-matched sinusoidal basis's junction rule the dialect defaults
    # to (momwire#1644): ``"nec42"`` for the ``nec4`` dialect, whose engine
    # solves a junction's charge (NEC-4 theory manual, UCRL-MA-109338 Pt. II,
    # Section 3.4), ``"nec2"`` (NEC-2's log rule) for every other.  A
    # DEFAULT, not a fixed choice: `build_solver` reads it for the one family
    # that takes the option, and `MOMWIRE_JUNCTION_RULE` overrides it on
    # either dialect.  Last for the reason :attr:`networks` gives.
    junction_rule: str = "nec2"

    # The KH card's range, in wavelengths (NEC-2's interaction approximation,
    # read only with the opt-in `nec2_far_approx` on; `momwire._nec2_far_
    # approx`), or None when the deck sent none. `build_solver` passes it to
    # the one family that honours the feature and refuses it for any other.
    # Last for the reason :attr:`networks` gives.
    interaction_range: float | None = None

    @property
    def environment(self) -> Environment:
        """The deck's last environment, as one value.

        The same three fields above, gathered so a consumer can pass "the
        deck's half-space" around without unpacking it.  A run's environment
        is its group's — :attr:`ExecuteGroup.environment` — and this is the
        fallback for a model with no group to ask.
        """
        return Environment(
            ground=self.ground,
            ground_z=self.ground_z,
            second_medium=self.second_medium,
        )

    @property
    def frequencies(self) -> tuple[tuple[float, ...], ...]:
        """The frequency list, in MHz, per execute group (None for a group
        that ran nothing)."""
        return tuple(g.frequencies if g is not None else () for g in self.groups)

    @property
    def requests(self) -> tuple[FarFieldRequest | NearFieldRequest | None, ...]:
        """What each execute group asks for: None is a plain solve."""
        return tuple(g.request if g is not None else None for g in self.groups)
