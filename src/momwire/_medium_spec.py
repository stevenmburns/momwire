"""Which MEDIUM each wire sits in — the per-segment medium label, and the two
geometries a buried wire is still refused for (momwire#553 U5).

`_ground_spec` answers "what ground is this"; this layer answers the question
that only exists once the ground below the interface is a real half-space with
a wavenumber of its own: **which side of the interface is this wire on**. It
is a pure geometry-plus-ground-decision question, asked identically by the
fill and by the EZNEC seam, so — like `_ground_spec.contact_ends` — it is
answered once here and quoted by both.

Three labels and nothing else
-----------------------------
* ``ABOVE`` — every polyline point at or above ``ground_z`` within the wire's
  own `_ground_spec.ground_touch_tol`. A wire END exactly IN the plane is
  ABOVE and is the ground-CONTACT case momwire#151 already serves; the tol is
  the solver's own so this layer and the contact tagging cannot disagree.
* ``BELOW`` — every polyline point STRICTLY below the plane by more than that
  tolerance. Detached buried wires and fed buried wires are both this. Since
  momwire#524 phase 2, so is a wholly-below wire whose plane-touching ANCHOR
  is a crossing-junction member (`crossing_ends`): its current reaches the
  interface through the crossing junction the solver owns, and the matching
  contact end above is exempt from the contact-with-buried refusal for the
  same reason.
* refused — anything else. A wire with points on both sides of the plane
  crosses it mid-span, and the served spelling is the SPLIT one, a below wire
  ending in the plane joined there to an above wire. The split is not made
  here: this layer labels the CALLER's wires, whose indices the feeds,
  loads, junctions and per-wire results are keyed on, and inserting one
  would renumber all of them. The deck seams make it, where a card's own
  addresses survive it (`deck._polylines.split_at_plane`, momwire#667, and
  the EZNEC seam's `_plane_crossings`, momwire#1281).

There is no per-SEGMENT crossing to worry about after that, which is the point
of labelling per WIRE: a wire that is wholly on one side has every segment on
that side, so `segment_media` is a broadcast rather than a second test with
its own tolerance to drift.

The medium a buried wire is buried IN
-------------------------------------
`BELOW` is only a label if there is a lower medium to label. Two of momwire's
four grounds do not have one at all, and the refusals below say WHICH rather
than saying "not served": a PEC plane has no interior, and the reflection-
coefficient ground is a boundary condition on the upper half-space that never
solves the lower one. Only ``ground_model='sommerfeld'`` with a `ground_eps`
carries ε̃ and therefore k_m, and that is the ground momwire#553 widens.
"""

from __future__ import annotations

import re

import numpy as np

from . import _ground_spec, _wire_spec

ABOVE = "above"
BELOW = "below"


# The engine's print for the phase-0 crossing deck (a 2 m buried vertical
# joined at z = 0 to a 10 m monopole over eps_r 13 / sigma 0.005 S/m soil at
# 7 MHz), CAPTURED UNDER THE TRANSPOSED GROUND CARD (`GE 1,-1`,
# antennaknobs#1025 / momwire#929). It was adjudicated on 2026-08-26 as "a
# different experiment" — a point-electrode sink at the interface with a
# ~2 A KCL deficit — and that reading was the card, not the engine: under
# the documented card the engine sits ~2 ohm in R from momwire's crossing
# serve on the connected screen, flat in radial count and length (#931,
# #956, still open), and agrees with it to 0.01 ohm on the elevated-detached
# panel (2026-09-09). Kept as the record of what that card printed; the
# crossing serve's own answer is pinned by test_crossing_serve_524. NEVER a
# gate (the house rule: never gate cross-formulation agreement).
ENGINE_CROSSING_PRINT = "74.761 - 57.730j ohm"

# Each of the four geometry refusals below is a per-deck PREAMBLE naming the
# offending wire and the numbers that made it offending, followed by a CONSTANT
# reason. The split is what lets a `Capabilities` row declare the reason
# (momwire#792): a matrix cell is written before any deck exists, so it
# can carry the second half and not the first, and `tests/
# test_refusals_are_declared.py` gates every raise here as
# preamble-plus-declared-reason. Before the split these were declared by
# filling the placeholders with `("<wire>", 0.0, 0.0, 0.0)`, which read as
# prose in an exception and as noise in a generated document.

CROSSING_REFUSAL = (
    "momwire serves "
    "wires wholly at or above the interface, wires strictly below it, and "
    "current CROSSING it only through a crossing junction (momwire#524 "
    "phase 2): split the wire AT the interface into a below wire whose end "
    "stands in the plane and an above wire starting there, and declare the "
    "junction between them - that deck is served, with continuity of "
    "current and the interface slope condition emerging from the fill "
    "itself. A single polyline with points on both sides is not split for "
    "you here, because feeds, loads, junctions and per-wire results are "
    "keyed on its wire index and a split would renumber them; the deck seams "
    "split a card wire at the plane themselves and keep its addresses (the "
    "NEC-2 portal since momwire#667, the EZNEC seam since momwire#1281). "
    "Alternatively leave the "
    "buried part DETACHED (a buried radial screen under a base-fed "
    "vertical is served that way, momwire#553), or raise the whole wire "
    "clear of the interface"
)

_REFUSE_CROSSING = (
    "wire {w} crosses the ground interface mid-span (polyline z runs "
    "{zmin:.6g} to {zmax:.6g} across ground_z = {gz:g}): "
) + CROSSING_REFUSAL

# A buried wire whose END stands in the plane and that nothing rises from
# crosses nothing: the same tail serves it (momwire#2057).
_REFUSE_ENDS_IN_PLANE = (
    "wire {w} ends in the ground plane with no crossing junction there "
    "(polyline z runs {zmin:.6g} to {zmax:.6g} to ground_z = {gz:g}): "
) + CROSSING_REFUSAL

# `_REFUSE_ENDS_IN_PLANE` up to its first field's tail (the C++ seams match
# the same head: `names_an_end_in_the_plane`).
_ENDS_IN_PLANE_HEAD = re.compile(
    r"wire \d+ ends in the ground plane with no crossing junction there \("
)

BURIED_PEC_REFUSAL = (
    "over a PERFECTLY CONDUCTING ground, which has no lower medium "
    "to put it in: the field inside a perfect conductor is identically zero, "
    "so a wire there is not buried, it is shorted out. A buried wire is "
    "served only under ground_model='sommerfeld' with a ground_eps, where "
    "the half-space below the interface is a real medium with a wavenumber "
    "k_m = k0*sqrt(eps_tilde) of its own (momwire#553). Raise the wire to or "
    "above the plane, or give the solve a Sommerfeld ground"
)

_REFUSE_BURIED_PEC = (
    "{wire} runs below the ground plane (min z = {zmin:.6g} < ground_z = {gz:g}) "
) + BURIED_PEC_REFUSAL

BURIED_REFL_REFUSAL = (
    "under ground_model='refl-coef', which has no lower medium to "
    "put it in: the reflection-coefficient ground is a plane-wave boundary "
    "condition applied on the UPPER half-space alone - it multiplies an "
    "image by a Fresnel coefficient and never solves the field inside the "
    "ground at all, so there is nothing there for a wire to be buried in. A "
    "buried wire is served only under ground_model='sommerfeld' with a "
    "ground_eps, where the half-space below the interface is a real medium "
    "with a wavenumber k_m = k0*sqrt(eps_tilde) of its own (momwire#553). "
    "Raise the wire to or above the plane, or ask for the Sommerfeld ground"
)

_REFUSE_BURIED_REFL = (
    "{wire} runs below the ground plane (min z = {zmin:.6g} < ground_z = {gz:g}) "
) + BURIED_REFL_REFUSAL


# The one combination momwire#553 U5 measured itself OUT of, and the number
# that measured it. See `contact_with_buried_refusal`.
CONTACT_WITH_BURIED_REFUSAL = (
    "that COMBINATION is not served, though each "
    "half is. momwire's contact model continues the wire's current into the "
    "ground as the C2-scaled IMAGE (momwire#151), which is a fiction that "
    "works because no observer is ever inside the ground to look at it - and "
    "a buried wire is exactly such an observer. What it should see is the "
    "contact current SPREADING in the lower medium - a real soil current "
    "this deck has NO CONDUCTOR for. momwire#524 phase 2 measured every "
    "consistent spelling of the missing cross-medium physics against "
    "engine prints for exactly these decks - and those prints have since "
    "been withdrawn as a reference (momwire#929). They were captured with "
    "the ground card's two fields written in the wrong order (antennaknobs#1025), and this "
    "deck class turns out to have no documented spelling at all: the flag "
    "that serves buried wires leaves a conductor ENDING on the interface "
    "without a basis function there, and the flag that bonds such an end is "
    "documented as not usable when wires are buried. So the ~3 ohm (lone) / "
    "~6 ohm (fan) residual was measured against a combination the engine "
    "does not document, and neither it nor the point-electrode reading "
    "drawn from it is evidence about this deck. The refusal itself is "
    "unchanged and rests on momwire's own physics: the contact model has no "
    "conductor for the spreading current, so there is nothing honest to "
    "serve here in either convention. "
    "Serve it by giving the spreading current its conductor: respell the "
    "radial - or the whole SCREEN of them - to RISE to the surface and "
    "junction-join the monopole at z = 0; that crossing junction is served "
    "for one above wire over N below wires (momwire#524 phase 2, fan "
    "widening), including the screen's buried-hub spelling (one rise, N "
    "radials joined at depth). Or raise the above-ground wire clear of "
    "the interface (an elevated feed over a buried counterpoise is "
    "served), or solve the buried structure on its own"
)

_REFUSE_CONTACT_WITH_BURIED = (
    "wire {cw} stands an END in the ground plane (ground CONTACT) and wire "
    "{bw} is buried below it: "
) + CONTACT_WITH_BURIED_REFUSAL


def contact_with_buried_refusal(contact_wire, buried_wire):
    """The ground-contact-plus-buried sentence.

    Refusing this is momwire#553 U5's own scope decision and it costs the
    unit its two headline decks, so the reasoning is worth stating once:

    The buried fill mixes two testing conventions, because momwire always
    has. The direct and image blocks are MIXED-POTENTIAL — the
    integrate-by-parts rewrite of ⟨f, E⟩ — and the Sommerfeld remainder
    block is FIELD-form. The rewrite drops a boundary term `[f·Φ]` at each
    end of a basis's support, and for every basis that vanishes at its own
    ends (which is every basis except a junction's or a ground contact's)
    that term is zero and the two conventions agree exactly. At a ground
    CONTACT the basis has value 1 in the plane and the term is not zero; the
    shipped path gets away with it because its field-form block is a small
    REMAINDER, so a boundary term on a small block is a small error.

    That is the fifth of momwire#553's inversions and it is the same shape as
    the other four: **a ±=+ convenience whose licence is "the remainder is
    small", used where the field-form block is not a remainder at all.** The
    cross-medium block is the WHOLE interaction between the two media, so its
    boundary term is O(1) of the block, and the measurement in the refusal
    text says so.

    Fixing it needs the transmitted family's scalar POTENTIALS, so that the
    cross block can be written mixed-potential like its neighbours — or the
    crossing basis, which removes the contact fiction altogether. Both are
    momwire#524 phase 2 / a recorded follow-up, and neither is this unit.

    The measured residual this refusal used to quote — momwire's closest
    consistent spelling landing ~3 ohm (lone) / ~6 ohm (fan) from the
    engine — was removed by momwire#929: it was a distance to a print of a
    geometry with no documented ground card, so it was not a residual.
    Re-deriving it against the CONNECTED spelling at converged meshes is
    momwire#931. The refusal below never depended on it.
    """
    return _REFUSE_CONTACT_WITH_BURIED.format(cw=contact_wire, bw=buried_wire)


def crossing_refusal(w, zmin, zmax, ground_z, *, ends_in_plane=False):
    """The interface-crossing sentence for wire `w`: mid-span, or, with
    `ends_in_plane`, a wire that only ENDS in the plane (no junction)."""
    template = _REFUSE_ENDS_IN_PLANE if ends_in_plane else _REFUSE_CROSSING
    return template.format(w=w, zmin=zmin, zmax=zmax, gz=ground_z)


def is_ends_in_plane_refusal(exc):
    """Whether `exc` is :func:`crossing_refusal`'s ends-in-the-plane sentence
    (momwire#2057): a buried wire whose end stands in the plane with no
    crossing junction there. A statement about the deck's geometry, which the
    deck seams refuse by name rather than as an INTERNAL ERROR frame."""
    return _ENDS_IN_PLANE_HEAD.match(str(exc)) is not None


def buried_no_medium_refusal(w, zmin, ground_z, *, pec, wire_labels=None):
    """The no-lower-medium sentence for wire `w`: PEC or refl-coef. It names
    the deck's own tags when `wire_labels` carries them (momwire#2111, as
    `_wire_spec.wire_name`), else the index in the C++ front cores' words."""
    template = _REFUSE_BURIED_PEC if pec else _REFUSE_BURIED_REFL
    return template.format(
        wire=_wire_spec.wire_name(wire_labels, w, bare=True), zmin=zmin, gz=ground_z
    )


def grounded_crossing_exemption(polylines, ground_z, groups):
    """The `(wire, "start"|"end")` pairs a grounded junction EXEMPTS from the
    refusals above — the crossing-junction exemption `wire_media` keys on
    (momwire#524 phase 2), answered once here for both trunks (momwire#700).

    `groups` is each junction's member list, and it is the ONLY thing the two
    formulations differ by: `BSplineSolver` passes its DECLARED `junctions`,
    `RazorSolver` passes the groups it DETECTS. Everything else about the
    exemption is geometry, so it is written once — momwire#700 found the two
    copies of it answering differently, and one copy cannot.

    Two NECESSARY conditions, both pure geometry, because the labels this
    feeds do not exist yet (the SUFFICIENT condition needs them and is
    `_crossing_junctions`' #698 audit):

    * **at least two members** (momwire#698) — one wire end cannot join two
      media, so a lone grounded end can never be the crossing junction the
      exemption is granted for;
    * **at least one member reaching ABOVE the plane** (momwire#700) — a
      junction every member of which is wholly at-or-below the interface has
      no above side to cross TO, so it can never span it either. Without this
      the exemption was granted to a WHOLLY-BELOW deck whose wires merely
      meet in the plane: `wire_media`'s contact-with-buried refusal went
      silent, `_crossing_junctions`' audit never ran (both its call sites sit
      behind "the deck has an above segment"), and the deck was filled with
      the grounded junction's KCL row DROPPED — 99.3 % of the current
      arriving at the node vanishing into an interface with no conductor,
      no contact image and no crossing block to carry it, against 5e-17 for
      the identical topology half a metre lower.

    Both conditions are cheap, and each is a fact about the junction rather
    than about the fill, which is why they belong here and not at a dispatch
    site.
    """
    if ground_z is None:
        return frozenset()
    gz = float(ground_z)

    def _pl(w):
        return np.asarray(polylines[w], dtype=np.float64)

    ends = set()
    for members in groups:
        members = [(int(w), e) for w, e in members]
        if len(members) < 2:
            continue
        w, end = members[0]
        pl = _pl(w)
        pt = pl[0] if end == "start" else pl[-1]
        if abs(float(pt[2]) - gz) > _ground_spec.ground_touch_tol(pl):
            continue
        if not any(
            float(_pl(m)[:, 2].max()) > gz + _ground_spec.ground_touch_tol(_pl(m))
            for m, _e in members
        ):
            continue
        ends.update(members)
    return frozenset(ends)


# momwire#2222: how deep a buried wire's FREE end in the plane is read, in
# units of the wire's own touch tolerance, and how far another wire must stay
# from that end for it to count as free. See `soil_free_ends`.
SOIL_END_DEPTH_TOLS = 10.0
SOIL_END_CLEAR_TOLS = 100.0


def soil_free_ends(polylines, ground_z):
    """The polylines with every buried wire's FREE end in the plane read as
    ending in the soil, and the `(wire, "start"|"end")` pairs it moved
    (momwire#2222).

    A wire wholly below the interface whose end rises exactly to it, with
    nothing joined there, crosses nothing and contacts nothing: under GE -1 it
    is a buried wire whose current goes to zero at its free end, a hair below
    the surface. The licensed NEC-5 reads it that way and is continuous
    through z = 0 (221.69 + j52.20 ohm on the issue's deck at -10 mm, -1 mm,
    0, +1 mm and +10 mm). Every solver here refused it instead, because the
    end falls inside the touch band, where an end is either a ground CONTACT
    (only for a wire above) or a crossing-junction member (only with a wire
    joined there).

    Such an end is moved to ``ground_z - SOIL_END_DEPTH_TOLS * tol``, where
    ``tol`` is the wire's own `_ground_spec.ground_touch_tol` (1e-6 of its
    polyline length). Why those numbers:

    * the DETECTION band is ``tol``, the solvers' own, so exactly the ends
      that were refused move and an end already clear of the band is served
      at its real depth, as before;
    * the depth, ``10 * tol`` = 1e-5 of the wire's length, clears that band
      by an order of magnitude, so every downstream "touches the plane" test
      reads the end as below, and it is where the answer has already reached
      its depth -> 0 limit: the issue's deck moves by < 1e-6 relative from
      -0.4 um to -10 um on both bs2 and razor2p
      (``scratch/2222-free-end/PLAN.md``);
    * "free" means no point of any OTHER wire within ``100 * tol`` of the
      end, so a junction there (a crossing, or the wholly-below junction
      momwire#700 refuses) is never moved and keeps its own rules.

    Only the one end moves; every other point is the caller's. A wire with an
    interior point at or above ``ground_z - tol``, or an end above it, is not
    a candidate (that is a crossing, or a contact above). Over free space,
    or when nothing qualifies, the input list comes back as given.
    """
    if ground_z is None:
        return polylines, ()
    gz = float(ground_z)
    arrays = [np.asarray(pl, dtype=np.float64) for pl in polylines]
    candidates = []
    for w, pl in enumerate(arrays):
        if pl.ndim != 2 or pl.shape[0] < 2 or pl.shape[1] != 3:
            continue  # the constructor's own shape check names it
        tol = _ground_spec.ground_touch_tol(pl)
        z = pl[:, 2]
        if not float(z.min()) < gz - tol:
            continue  # nothing of it is buried
        if pl.shape[0] > 2 and not float(z[1:-1].max()) < gz - tol:
            continue  # an interior point reaches the plane: not this case
        ends = (("start", 0), ("end", -1))
        if any(float(z[i]) > gz + tol for _e, i in ends):
            continue  # an end above: a crossing, not a buried wire
        candidates += [
            (w, end, i, tol) for end, i in ends if abs(float(z[i]) - gz) <= tol
        ]
    if not candidates:
        return polylines, ()
    moved = []
    out = list(arrays)
    for w, end, i, tol in candidates:
        point = arrays[w][i]
        clear = SOIL_END_CLEAR_TOLS * tol
        if any(
            v != w
            and pl.ndim == 2
            and pl.shape[-1] == 3
            and float(np.min(np.linalg.norm(pl - point, axis=1))) <= clear
            for v, pl in enumerate(arrays)
        ):
            continue
        if out[w] is arrays[w]:
            out[w] = arrays[w].copy()
        out[w][i, 2] = gz - SOIL_END_DEPTH_TOLS * tol
        moved.append((w, end))
    if not moved:
        return polylines, ()
    return out, tuple(moved)


def wire_media(
    polylines, ground_z, *, lower_medium, pec, crossing_ends=(), wire_labels=None
):
    """One label per wire — `ABOVE` or `BELOW` — or a named `ValueError`.

    `lower_medium` is True exactly when the solve's ground carries a medium
    below the interface (`ground_model='sommerfeld'` with a `ground_eps`);
    `pec` picks which of the two no-lower-medium sentences a buried wire gets.

    `crossing_ends` is the crossing-junction exemption (momwire#524 phase 2):
    the `(wire, "start"|"end")` pairs that participate in a junction whose
    shared point lies IN the ground plane. A wholly-below wire whose
    plane-touching anchor is such a junction member is `BELOW` — its current
    reaches the interface through the crossing junction the caller owns —
    and a contact end that is such a member is exempt from the
    contact-with-buried refusal for the same reason. A caller with no
    crossing basis (razor) passes nothing and keeps the refusals verbatim.

    Over free space (`ground_z is None`) every wire is `ABOVE`: z < 0 is legal
    geometry with no interface under it, and this layer must not invent one.

    `wire_labels`: per wire, the deck's own tags (momwire#2111), which the
    no-lower-medium refusal names.
    """
    if ground_z is None:
        return tuple(ABOVE for _ in polylines)
    gz = float(ground_z)
    # momwire#1420: the common answer — every wire ABOVE — asked of all the
    # wires at once, with the walk's own test (``zmin >= gz - tol`` on each
    # wire's own `ground_touch_tol`). Anything else, including a NaN, takes
    # the walk below, which owns every refusal.
    ends = _ground_spec.two_point_ends(polylines)
    if ends is not None:
        start, end = ends
        tol = _ground_spec.segment_touch_tols(start, end)
        if np.all(np.minimum(start[:, 2], end[:, 2]) >= gz - tol):
            return tuple(ABOVE for _ in polylines)
    crossing_ends = frozenset(crossing_ends)
    labels = []
    for w, pl in enumerate(polylines):
        pl_arr = np.asarray(pl, dtype=np.float64)
        tol = _ground_spec.ground_touch_tol(pl_arr)
        zmin = float(pl_arr[:, 2].min())
        zmax = float(pl_arr[:, 2].max())
        if zmin >= gz - tol:
            labels.append(ABOVE)
            continue
        if zmax >= gz - tol and not _is_crossing_below(
            pl_arr, w, gz, tol, crossing_ends
        ):
            ends_in_plane = zmax <= gz + tol and (
                abs(float(pl_arr[0, 2]) - gz) <= tol
                or abs(float(pl_arr[-1, 2]) - gz) <= tol
            )
            raise ValueError(
                crossing_refusal(w, zmin, zmax, gz, ends_in_plane=ends_in_plane)
            )
        if not lower_medium:
            raise ValueError(
                buried_no_medium_refusal(w, zmin, gz, pec=pec, wire_labels=wire_labels)
            )
        labels.append(BELOW)
    labels = tuple(labels)
    if BELOW in labels:
        contacts = [
            c
            for c in _ground_spec.contact_ends(polylines, gz)
            if c not in crossing_ends
        ]
        if contacts:
            raise ValueError(
                contact_with_buried_refusal(contacts[0][0], labels.index(BELOW))
            )
    return labels


def _is_crossing_below(pl_arr, w, gz, tol, crossing_ends):
    """Whether wire `w` is a legitimate crossing-junction BELOW wire: it
    touches the plane ONLY at anchor(s), nothing pokes above, and every
    touching anchor is an exempted junction member."""
    z = pl_arr[:, 2]
    if float(z.max()) > gz + tol:
        return False
    touch_start = abs(float(z[0]) - gz) <= tol
    touch_end = abs(float(z[-1]) - gz) <= tol
    if not (touch_start or touch_end):
        return False
    interior = z[1:-1]
    if interior.size and float(interior.max()) >= gz - tol:
        return False
    if touch_start and (w, "start") not in crossing_ends:
        return False
    if touch_end and (w, "end") not in crossing_ends:
        return False
    return True


def segment_media(labels, seg_offsets):
    """`(n_segs,)` boolean "this segment is BELOW the interface".

    A broadcast of the per-wire labels over `geom["seg_offsets"]` — see the
    module docstring for why there is no per-segment test.
    """
    n = int(seg_offsets[-1])
    below = np.zeros(n, dtype=bool)
    for w, label in enumerate(labels):
        if label == BELOW:
            below[seg_offsets[w] : seg_offsets[w + 1]] = True
    return below
