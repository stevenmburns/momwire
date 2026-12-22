"""The drive spelling belongs to the BASIS, not to the deck (momwire#603 U1).

This seam used to have one basis and one spelling of a series EMF at a node:
a ``node_gaps`` port, and a CUT through any ``GW`` a card addressed inside,
because that port needs the node to be a wire end on both sides.  The cut is
what kept the NEC-5 formulation twin off its own dialect — not the physics.
``RazorSolver`` has no node gaps, and a cut that lands one element from a
wire's end leaves a one-segment polyline it refuses outright.

So :func:`~momwire.dropin.nec5._serve.build_mesh` now takes the solver class and
reads ``capabilities.node_gaps`` off it.  Three gates carry the unit:

**Nothing moves for bspline.**  Not tested here — it is tested by the 75
printout-carrying captures still round-tripping byte for byte in
``test_eznec_printout.py``,
which is the only gate that could see a change and the reason the spelling is
per-basis rather than replaced.

**The two spellings are one source.**  Measured in-basis below, both ways
round: degree-2 B-splines answer within 2.03 % of themselves across the cut,
and razor answers a junction-knot gap and an interior-knot gap to the last
ulp.

**The corpus reaches razor.**  80 committed captures, 11 served under the cut
and 77 without it, with every one of the remaining 3 named — and on the 72 of
those 77 that carry a printout, razor-nec5's input impedance lands a median
0.004 % from the licensed engine's own.  That is REPRODUCTION, not accuracy: razor is the
engine's twin and inherits its discretization error by design, so nothing in
this file claims it is the better answer (see ``_serve``'s module docstring,
"Two spellings of a series EMF").  It is a gate on the TRANSLATION.
"""

from __future__ import annotations

import cmath
import math
import re

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render
from momwire.razor import RazorSolver
from test_eznec_printout import MANIFEST, deck_text, printout_text

CAPTURE_IDS = tuple(entry["id"] for entry in MANIFEST["captures"])


def mesh_for(cid: str, solver_class: type):
    deck = parse_nec5(deck_text(cid))
    return deck, _serve.build_mesh(
        deck, _serve.structure_of(deck), solver_class=solver_class
    )


# --------------------------------------------------------------------------
# the cut, and its absence


@pytest.mark.integration
def test_a_node_gap_basis_cuts_the_wire_and_a_delta_gap_basis_does_not():
    """0010 drives ``EX 4,1,6`` — six segments into an eleven-segment dipole.

    Under bspline that address cuts the ``GW`` in two and the source is a
    node gap across the join.  Under razor the wire stays whole and the
    source is a delta gap at that node's own arc length, which on a 0.5 m
    dipole of eleven equal segments is 6/11 of the way along.
    """
    _deck, cut = mesh_for("0010", BSplineSolver)
    assert [(p.first_node, p.last_node) for p in cut.pieces] == [(0, 6), (6, 11)]
    assert len(cut.gaps) == 1 and not cut.feeds

    _deck, whole = mesh_for("0010", RazorSolver)
    assert [(p.first_node, p.last_node) for p in whole.pieces] == [(0, 11)]
    assert not whole.gaps
    (site,) = whole.feeds
    assert site.spelling == "gap"
    assert site.end == "interior"
    assert site.arclength == pytest.approx(0.5 * 6 / 11)
    # The port is the wire's own direction either way: the cut hands the
    # address to the LATER piece's `start`, whose sigma is +1, and an uncut
    # wire's delta gap drives with increasing arc length.
    assert site.weight == 1.0
    assert cut.gaps[0].weight == 1.0


@pytest.mark.integration
@pytest.mark.parametrize("cid", CAPTURE_IDS)
def test_no_capture_hands_razor_a_piece_the_cut_invented(cid):
    """One polyline per ``GW`` that is GEOMETRY, for every deck in the corpus.

    The delta-gap spelling cuts nothing, so the mesh's pieces are the deck's
    own wires — which is also what keeps a one-segment piece from being
    manufactured where a card addressed the node next to a wire's end.

    Since momwire#1139 the wires are the deck's own MINUS the phantom, which
    is one wire in 23 of the 80 decks and no polyline in any of them: EZNEC
    parks it ~100 lambda out to spell a circuit node, and this gate is about
    the CUT inventing pieces, not about which wires are structure.  The
    subtraction is stated with ``_phantom_tags`` rather than with a list of
    the 23, because a list would be a second copy of the detector.
    """
    deck, mesh = mesh_for(cid, RazorSolver)
    phantom = _serve._phantom_tags(
        deck, _serve.SPEED_OF_LIGHT_MHZ_M / deck.frequency_mhz
    )
    wires = [w for w in deck.wires if w.tag not in phantom]
    assert [p.tag for p in mesh.pieces] == [w.tag for w in wires]
    assert [p.n_elements for p in mesh.pieces] == [w.segment_count for w in wires]


@pytest.mark.integration
def test_only_the_two_apexes_still_ask_razor_for_a_node_gap():
    """K = 2 is a through-current path and becomes a delta gap; K >= 3 is not.

    At a K >= 3 apex an ARCLENGTH cannot say which of the node's K-1
    through-current tents the gap sits in, so ``feeds`` cannot spell it and
    this seam keeps the node port — which leaves exactly the two decks
    momwire#603 U4 is about, and no others.  Not a statement that the source
    has no meaning there: NEC-5 serves 0013's ``EX 4,5,-1``, and the address
    names the branch through its favored tag.
    """
    needing = [cid for cid in CAPTURE_IDS if mesh_for(cid, RazorSolver)[1].gaps]
    assert needing == ["0013", "0033"]


def test_an_addressed_interior_node_another_wire_lands_on_is_a_junction():
    """A delta gap drives ONE wire's knot, so a T at an addressed node used to
    refuse on the delta-gap spelling. Since momwire#2093 every basis cuts the
    wire where another wire's node lands, so the node is a three-end junction
    on both spellings and its source is the node gap there.
    """
    tee = (
        "CM T junction addressed at the stem's landing node\n"
        "CE\n"
        "GW 1,4,0.,-2.,0.,0.,2.,0.,.001\n"
        "GW 2,2,0.,0.,0.,0.,0.,2.,.001\n"
        "GE 0,-1\n"
        "FR 0,1,0,0,30.\n"
        "GN -1\n"
        "EX 4,1,2,0,1.,0.\n"
        "EN\n"
    )
    deck = parse_nec5(tee)
    structure = _serve.structure_of(deck)
    for solver_class in (BSplineSolver, RazorSolver):
        mesh = _serve.build_mesh(deck, structure, solver_class=solver_class)
        assert [len(j) for j in mesh.junctions] == [3]
        assert len(mesh.gaps) == 1 and not mesh.feeds


def test_an_addressed_node_on_overlapping_wires_refuses():
    """Overlapping metal is not a junction (`_junction_cuts`), so an address
    inside the overlap is still a knot other element ends meet at, which the
    delta gap cannot drive."""
    overlap = (
        "CM collinear wires overlapping over two elements\n"
        "CE\n"
        "GW 1,4,0.,-2.,0.,0.,2.,0.,.001\n"
        "GW 2,2,0.,0.,0.,0.,2.,0.,.001\n"
        "GE 0,-1\n"
        "FR 0,1,0,0,30.\n"
        "GN -1\n"
        "EX 4,1,3,0,1.,0.\n"
        "EN\n"
    )
    deck = parse_nec5(overlap)
    structure = _serve.structure_of(deck)
    assert _serve._junction_cuts(structure, frozenset()) == {}
    with pytest.raises(_serve.ServeRefusal, match="element ends meet"):
        _serve.build_mesh(deck, structure, solver_class=RazorSolver)


# --------------------------------------------------------------------------
# the two spellings are one source


def test_the_cut_and_the_whole_wire_are_one_source_in_one_basis():
    """5 m dipole, 30 MHz, 10 elements, fed at the centre, degree-2 B-splines.

    The same physics twice: cut into two polylines with a node gap across the
    join, and whole with a delta gap at the same arc length.  They differ by
    1.64 % — the expansion is clamped on each side of the node in one and
    runs through it in the other — which is the same class as the 2–6 %
    envelope this seam already reports against the licensed engine, and is
    what makes the spelling a per-basis choice rather than a correction.

    That figure was 2.03 % until momwire#743 raised the cross-edge quadrature
    default from 4 to 8, and the correction is instructive: the CUT deck has
    cross-edge pairs across the join while the WHOLE one is a single edge with
    none, so the old number bundled ~0.4 points of quadrature error at the cut
    into what this docstring attributes entirely to the basis. The divergence
    falls monotonically with cross-edge order — 2.032 / 1.734 / 1.638 % at
    q = 4 / 6 / 8 — so ~1.64 % is the part that is really about the expansion.
    `z_whole` does not move at all, which is the tell: a single-edge deck has
    no cross-edge pairs to integrate.

    momwire#2296 took the rest: the two segments meeting at the cut are
    coaxial and touching, and on the graded rule the cut deck moved from
    80.334 + 45.440j to 80.338 + 45.612j, so the expansion's own share is
    1.54 %, not 1.64 %.
    """
    wavelength, half = 299.792458 / 30.0, 2.5
    common = dict(wire_radius=0.001, wavelength=wavelength, degree=2)
    cut = BSplineSolver(
        wires=[
            np.array([[0.0, -half, 0.0], [0.0, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.0, half, 0.0]]),
        ],
        n_per_edge_per_wire=[[5], [5]],
        # An empty `feeds` and not a missing one: leave it out and the solver
        # adds its default gap at wire 0's midpoint, which becomes port 0 and
        # answers 165.87 + 77.186j for a quarter-point drive.
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(1, "start", 1.0 + 0j)],
        **common,
    )

    # momwire#2407: feed_break is opt-in (Steve, 12-22), and on a whole
    # wire it puts a C0 break at the knot feed, which IS the clamp the cut
    # spells: the two answers then agree to 8e-10. The 1.54 % expansion split
    # this test records is the flag-off basis, so the whole wire pins it off.
    def whole_wire(**kwargs):
        return BSplineSolver(
            wires=[np.array([[0.0, -half, 0.0], [0.0, half, 0.0]])],
            n_per_edge_per_wire=[[10]],
            feeds=[(0, half, 1.0 + 0j)],
            **common,
            **kwargs,
        )

    z_cut = 1.0 / cut.compute_port_solution().y[0, 0]
    z_whole = 1.0 / whole_wire(feed_break=False).compute_port_solution().y[0, 0]
    assert z_cut == pytest.approx(80.338 + 45.612j, abs=1e-3)
    assert z_whole == pytest.approx(79.117 + 46.321j, abs=1e-3)
    assert abs(z_cut - z_whole) / abs(z_whole) == pytest.approx(0.0154, abs=5e-4)
    # The break-on whole wire is the cut, digit for digit.
    z_whole_on = 1.0 / whole_wire(feed_break=True).compute_port_solution().y[0, 0]
    assert abs(z_whole_on - z_cut) / abs(z_cut) < 1e-8, (z_whole_on, z_cut)


def test_razor_reads_a_k2_junction_knot_and_an_interior_knot_alike():
    """The K = 2 half of the spelling, and the reason it needs no cut either.

    A 12 m dipole at 30 MHz split into two 6-element polylines and driven at
    the joint IS the uncut 12-element wire driven at its middle knot — the
    junction's through-current tent and the interior tent are the same
    function.  To the last ulp: 2e-16 in the impedance and 7e-16 across all
    thirteen knot currents, which is the same arithmetic reached through a
    different mesh rather than a second answer that happens to be close.

    And the two ways to NAME that joint are bit for bit equal to each other,
    because the port does not know which address reached it — which is why
    :func:`~momwire.dropin.nec5._serve._assign_columns` signs a junction gap off
    the junction's own side A rather than off arrival order.
    """
    wavelength, half = 299.792458 / 30.0, 6.0
    west = np.array([[0.0, -half, 0.0], [0.0, 0.0, 0.0]])
    east = np.array([[0.0, 0.0, 0.0], [0.0, half, 0.0]])
    common = dict(wire_radius=0.001, wavelength=wavelength, nec5_quadrature=True)

    def solved(solver):
        sol = solver.compute_port_solution()
        knots = solver.currents_at_knots(sol.coeffs[:, 0])
        chained = (
            np.concatenate([np.asarray(knots[0]), np.asarray(knots[1])[1:]])
            if len(knots) == 2
            else np.asarray(knots[0])
        )
        return 1.0 / sol.y[0, 0], chained

    named_start = solved(
        RazorSolver(
            wires=[west, east],
            n_per_edge_per_wire=[[6], [6]],
            feeds=[(1, 0.0, 1.0 + 0j)],
            **common,
        )
    )
    named_end = solved(
        RazorSolver(
            wires=[west, east],
            n_per_edge_per_wire=[[6], [6]],
            feeds=[(0, half, 1.0 + 0j)],
            **common,
        )
    )
    interior = solved(
        RazorSolver(
            wires=[np.array([[0.0, -half, 0.0], [0.0, half, 0.0]])],
            n_per_edge_per_wire=[[12]],
            feeds=[(0, half, 1.0 + 0j)],
            **common,
        )
    )
    assert named_start[0] == named_end[0]
    assert np.array_equal(named_start[1], named_end[1])
    for other in (named_start, named_end):
        assert abs(other[0] - interior[0]) / abs(interior[0]) < 1e-14
        assert (
            np.max(np.abs(other[1] - interior[1])) / np.max(np.abs(interior[1])) < 1e-14
        )


@pytest.mark.integration
def test_the_junction_gap_is_signed_off_side_a_and_not_arrival_order():
    """0011 addresses both ends of one head-to-head join — ``4,1`` and ``5,20``.

    Two wires meeting END to END carry one through current, and the deck's
    two addresses read it along OPPOSITE wire directions, so their weights
    are opposite.  Which one is ``+1`` is momwire's, not this seam's: ``+1 A``
    of a junction tent flows IN along the group's first end
    (:meth:`RazorSolver._junction_wings`), and first means
    :func:`~momwire.dropin.nec5._serve._canonical_end`'s order — wire, then start
    before end — which is what ``canonical_groups`` promises a declared spec
    is normalized to.
    """
    _deck, mesh = mesh_for("0011", RazorSolver)
    joint = [s for s in mesh.sites if (s.at.tag, s.at.node) == (4, 1)]
    (site,) = joint
    junction = next(
        members for members in mesh.junctions if (site.piece, site.end) in members
    )
    assert len(junction) == 2
    assert junction == sorted(junction, key=_serve._canonical_end)
    side_a = junction[0] == (site.piece, site.end)
    assert site.weight == (-site.sign if side_a else site.sign)


# --------------------------------------------------------------------------
# the corpus reaches razor

# What razor-nec5 still cannot serve, written out rather than counted so that
# a deck moving between rows is a diff.  There is ONE row left and it is not
# razor's: the near-field point at the base of a contact-fed monopole, which
# the seam refuses under EVERY basis (`test_eznec_serve.py`'s module
# docstring).
REFUSED_UNDER_EVERY_BASIS = ("0022", "0107", "0112")
# Emptied rows, kept as history because each one is a refusal that turned out
# to be narrower than it read:
#   the five-wire apexes (0013, 0033) — momwire#603 U4 gave razor the node-gap
#     port and they serve;
#   the five declaring a genuine one-segment ``GW`` (0011, 0029, 0030, 0034,
#     0035) — momwire#608 narrowed that refusal to the wire it is actually
#     true of, one junctioned at neither end, and the corpus has none;
#   CONTACT OVER A FINITE GROUND (0021, 0047, 0048, 0110, 0111) — momwire#624
#     measured what the refusal protected and served the row.
UNSERVED = REFUSED_UNDER_EVERY_BASIS


@pytest.mark.integration
@pytest.mark.parametrize("cid", CAPTURE_IDS)
def test_razor_nec5_serves_every_capture_but_the_three_named(cid):
    """11 of 62 before U1, 49 after U4, 54 after #608, 59 after #624.

    The unit's headline gate, driven through the real seam since U3 made the
    basis selectable.  A deck that starts serving belongs in neither list and
    should be taken OUT of :data:`UNSERVED`; a deck that stops is a
    regression this catches by name rather than by count.

    The three that remain are not razor's limit — every basis in the roster
    refuses them, for what their ``NE`` card asks for rather than for
    anything about a formulation. So razor's own list is EMPTY, which is
    what momwire#635's parity gate now states as an equality.

    Every unserved deck comes back as a PRINTOUT carrying a ``NEC ERROR``
    line, never as an exception — which is the whole point of routing the
    capability refusals through :func:`~momwire.dropin.nec5._serve.serve` rather
    than letting a constructor raise into EZNEC's face.
    """
    text = render(deck_text(cid), basis="razor2p")
    assert ("NEC ERROR" in text) == (cid in UNSERVED)


FLOAT = re.compile(r"-?\d\.\d+E[-+]\d+")


@pytest.mark.integration
def test_the_five_wire_apex_lands_on_the_licensed_engine(razor_seam=None):
    """momwire#603 U4's gate, and the sharpest one in this file.

    0013 drives ``EX 4,5,-1`` — a series source at the node where four
    sloping radials and a vertical meet.  It is the ONE apex capture with a
    trustworthy reference: 0033 is in ``test_eznec_serve.DIVERGENT_IDS``,
    sitting in a 275 ohm gap of its own (momwire#510, Sommerfeld at grazing
    wire height), so it is served here and pinned nowhere.

    razor-nec5 is the licensed engine's formulation twin, so the bar is the
    twin's and not a basis envelope: it lands where the engine lands, while
    the B-spline row — a different discretization of the same source on a
    six-segment radial — sits 20 % away.  Which of the two is nearer the
    CONVERGED answer this test does not say and must not be read as saying:
    a six-segment radial is deep in the regime where NEC-5's own O(1/N) walk
    is largest.  The gate is that the twin reproduces its reference, which
    is what makes it a check on the apex PORT.
    """
    reference = input_impedance(printout_text("0013"))
    served = input_impedance(render(deck_text("0013"), basis="razor2p"))
    bspline = input_impedance(render(deck_text("0013")))
    assert reference == pytest.approx(55.621 + 8.273j, abs=1e-3)
    assert abs(served - reference) / abs(reference) < 1e-4
    assert abs(bspline - reference) / abs(reference) > 0.15


def input_impedance(text: str) -> complex | None:
    """The ``ANTENNA INPUT PARAMETERS`` row's Z, third of its four pairs."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" not in line:
            continue
        for row in lines[i + 1 : i + 8]:
            cells = FLOAT.findall(row)
            if len(cells) >= 6:
                return complex(float(cells[4]), float(cells[5]))
    return None


# One per drive spelling the unit touches, plus the sign gate.  0010 is the
# interior knot (``EX 4,1,6``), 0012 the K = 2 junction knot (``EX 4,2,-1``),
# 0019 the ground contact that never moved (``EX 4,1,-1``), and 0017 is the
# W7EL triple's config C — the one deck whose answer depends on the RELATIVE
# sign of two addresses at one junction (manifest ``w7el_gate``).
ACCURACY_IDS = ("0010", "0012", "0017", "0019")


@pytest.mark.integration
@pytest.mark.parametrize("cid", ACCURACY_IDS)
def test_razor_nec5_lands_on_the_licensed_engine_it_is_a_twin_of(cid):
    """The twin reproduces its reference to four figures.

    NOT a claim that it is more accurate than the B-spline row.  Razor
    inherits NEC-5's discretization error on purpose, and NEC-5's is worst
    at the coarse meshes this corpus writes (20–42 segments per wavelength,
    against an O(1/N) impedance walk), so the two rows differ by more than
    either differs from the truth and this file does not say which is
    nearer it.

    What it IS: the sharpest available check on the translation.  A delta
    gap at the wrong arclength, on the wrong knot, or with the wrong sign
    does not land on ANY reference to four figures, so 0.00 % gates the
    seam's spelling in a way no envelope bar can.  Measured across the
    corpus the served decks sit a median 0.00 % and a worst 0.03 % away;
    these four are pinned so the claim has a gate.
    """
    served = input_impedance(render(deck_text(cid), basis="razor2p"))
    reference = input_impedance(printout_text(cid))
    assert reference is not None and served is not None
    assert abs(served - reference) / abs(reference) < 1e-3


@pytest.mark.integration
def test_the_w7el_triple_still_answers_series_where_it_must():
    """Config C is 70 % from config A, and a lost junction sign hides that.

    ``2,3`` and ``3,-1`` name the two sides of ONE port, so their EMFs add in
    series; a seam that folds them into one node — or that signs one of them
    wrong — answers A's number for C.  The licensed engine prints
    114.470 + 21.096j for A and B and 195.340 − 57.458j for C, and razor-nec5
    reproduces the pair through the delta-gap spelling.
    """
    z = {
        cid: input_impedance(render(deck_text(cid), basis="razor2p"))
        for cid in ("0012", "0014", "0016", "0017")
    }
    assert z["0012"] == z["0014"] == z["0016"]  # one point, two tags, one answer
    assert z["0012"] == pytest.approx(114.470 + 21.096j, abs=5e-3)
    assert z["0017"] == pytest.approx(195.340 - 57.458j, abs=5e-3)


@pytest.mark.integration
@pytest.mark.parametrize("cid", ACCURACY_IDS)
def test_the_current_table_is_not_printed_180_degrees_out(cid):
    """The one error an impedance cannot see.

    A globally flipped port cancels between the drive and the readout, so Z
    never moves; the current TABLE is where it shows, as a systematic half
    turn.  Read on the largest currents in the table, where a phase is
    meaningful.
    """
    served = _wire_currents(render(deck_text(cid), basis="razor2p"))
    reference = _wire_currents(printout_text(cid))
    assert len(served) == len(reference) and served
    pairs = sorted(zip(reference, served), key=lambda p: -abs(p[0]))[:5]
    turn = [abs(cmath.phase(b / a)) for a, b in pairs if abs(a) and abs(b)]
    assert max(turn) < math.radians(5.0)


def _wire_currents(text: str) -> list[complex]:
    """Every element's current from the ``Wire Currents`` table, in order."""
    lines = text.splitlines()
    out: list[complex] = []
    for i, line in enumerate(lines):
        if "Wire Currents" not in line:
            continue
        for row in lines[i + 1 :]:
            cells = FLOAT.findall(row)
            if len(cells) >= 7:
                # X Y Z length, then real and imag; the phase is not E-notation
                out.append(complex(float(cells[4]), float(cells[5])))
            elif out and not row.strip():
                break
        break
    return out
