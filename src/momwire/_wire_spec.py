"""Constructor-side normalisation of the wire spec, shared by every solver.

The formulations disagree about basis, testing rule, kernel and ground —
they do not disagree about what `wire_radius=[…]` means. The audit
momwire#429 measured 464 of 749 constructor code lines sitting in verbatim
clones across the four roots; this module is where those land as they are
extracted, starting with the radius (rank 3, with momwire#425) and the
junction spec (rank 8).

Nothing here knows a formulation. A function that would have to branch on
one belongs in the solver.
"""

import functools
import warnings
from typing import NamedTuple

import numpy as np

from ._identity_memo import IdentityMemo, frozen_tuple
from ._junction_rule import coincident_end_groups
from ._vec3 import norm3

# momwire#1943: the geometry-only checks below, held per structure by the
# IDENTITY of a prepared mesh's frozen polylines (`_identity_memo`), so a
# solver per FR step of one deck runs each once. Arrays that are not frozen
# never hit, and a check that raises stores nothing.
_DUPLICATES_MEMO = IdentityMemo()
_COINCIDENCE_MEMO = IdentityMemo()
_SHORT_SEGMENTS_MEMO = IdentityMemo()
_JUNCTIONS_MEMO = IdentityMemo()


def _counts_key(n_per_edge_per_wire):
    """The segment counts BY VALUE, as a memo's ``extra``. ``tuple`` of each
    wire's counts, not a Python loop over every one: equal counts give equal
    tuples whether they are ints or numpy integers."""
    key = tuple(map(tuple, n_per_edge_per_wire))
    hash(key)  # an unhashable count is the caller's TypeError, as int() was
    return key


def format_numbers(values) -> str:
    """Numbers for a message, spelled the same in every language: each one
    printf-style ``%.12g``, comma-separated, in square brackets. A message
    that embeds Python's or numpy's own printing (an array repr, a tuple
    shape) cannot be reproduced by the C++ path without copying that
    printing, so the shared refusals use this instead."""
    return "[" + ", ".join("%.12g" % float(v) for v in values) + "]"


def format_shape(shape) -> str:
    """An array shape for a message: its extents joined by ``x`` (``3``,
    ``2x3``; a 0-d value is ``scalar``), not Python's tuple repr."""
    return "x".join(str(int(n)) for n in shape) if len(shape) else "scalar"


def normalize_wire_radius(value, n_wires, *, per_wire_refusal=None):
    """`wire_radius` → ``((n_wires,) float array, uniform value or None)``.

    A scalar applies to every wire; a length-n_wires sequence gives each
    wire (polyline) its own conductor radius (stevenmburns/momwire#147).
    Every entry must be positive and finite — a radius of zero is not a
    thin wire, it is the singular kernel the reduced form exists to avoid.

    The second return value is the SCALAR FAST PATH: the common radius when
    every wire shares one (including a uniform array), else None. It is
    what keeps the historical scalar code paths — and the single-`a` C++
    kernels — bit-identical whenever a model is uniform, however the caller
    spelled it.

    `per_wire_refusal` is for a formulation whose kernel takes exactly one
    `a`: pass the refusal prose and a non-scalar value raises
    `NotImplementedError` with it instead of being accepted. That is one
    spelling of the refusal rather than one per solver, and dropping the
    argument is the whole of what "this formulation gained per-wire radii"
    means at the constructor.
    """
    if per_wire_refusal is not None and not np.isscalar(value):
        raise NotImplementedError(per_wire_refusal)
    radius = np.asarray(value, dtype=float)
    if radius.ndim == 0:
        radius = np.full(n_wires, float(radius))
    elif radius.shape != (n_wires,):
        raise ValueError(
            f"wire_radius: expected a scalar or a length-{n_wires} sequence "
            f"(one entry per wire), got shape {format_shape(radius.shape)}"
        )
    if not np.all(np.isfinite(radius)) or np.any(radius <= 0.0):
        raise ValueError(
            "wire_radius entries must be positive and finite, got "
            + format_numbers(radius.ravel())
        )
    uniform = float(radius[0]) if np.all(radius == radius[0]) else None
    return radius, uniform


# The validation floor: the deck front fuses span endpoints onto its
# `deck/_polylines._NODE_EPS` = 1e-6 m grid, so two ends it calls one node
# can differ by up to ~1.8e-6 m Euclidean. 1e-5 m accepts everything that
# grid can produce with a 5x margin, whatever the mesh scale.
_JUNCTION_COINCIDENCE_FLOOR = 1e-5


def seg_radius(radius_per_wire, segs_per_wire):
    """`(n_segs,)` per-segment radius: each segment inherits its wire's
    (stevenmburns/momwire#147). `segs_per_wire` is each wire's segment count
    in segment order — the solver reads it off its own geometry, which is the
    only part that differs between them. The kernel helpers collapse a
    uniform array back to the scalar fast path, so passing this everywhere
    keeps scalar-radius solves bit-identical."""
    return np.repeat(radius_per_wire, segs_per_wire)


def check_polylines(wires_polylines):
    """Refuse a wire that is not an ``(M, 3)`` polyline with ``M >= 2``.
    `wires_polylines` are arrays already."""
    for i, pl in enumerate(wires_polylines):
        if pl.ndim != 2 or pl.shape[0] < 2 or pl.shape[1] != 3:
            raise ValueError(f"wire {i}: polyline must be (M, 3) with M >= 2")


def normalize_mesh(
    wires_polylines, n_per_edge_per_wire, nsegs, *, int_counts, every_edge, terse
):
    """`n_per_edge_per_wire` → one list of per-edge segment counts per wire.

    A wire's entry is None (every edge `nsegs`), a scalar (every edge that
    count, as ``int``) or one count per edge. The families differ, and each
    keeps its own behaviour (sharing audit FE-1, held by
    tests/test_constructor_spec_fe1.py):

    - `int_counts`: a per-edge sequence is cast entry by entry to ``int``;
      False keeps its entries as given (``list(npe)``).
    - `every_edge`: refuse a count below 1, after the length check.
    - `terse`: the length messages say ``n_wires`` / ``n_edges`` and not
      ``number of wires`` / ``number of edges``.
    """
    n_w = len(wires_polylines)
    if n_per_edge_per_wire is None:
        n_per_edge_per_wire = [None] * n_w
    if len(n_per_edge_per_wire) != n_w:
        wires_word = "n_wires" if terse else "number of wires"
        raise ValueError(
            f"n_per_edge_per_wire length {len(n_per_edge_per_wire)} "
            f"!= {wires_word} {n_w}"
        )
    edges_word = "n_edges" if terse else "number of edges"
    out = []
    for i, (pl, npe) in enumerate(zip(wires_polylines, n_per_edge_per_wire)):
        n_edges_w = pl.shape[0] - 1
        if npe is None:
            npe = nsegs
        if np.isscalar(npe):
            npe = [int(npe)] * n_edges_w
        npe = [int(v) for v in npe] if int_counts else list(npe)
        if len(npe) != n_edges_w:
            raise ValueError(
                f"wire {i}: n_per_edge length {len(npe)} != {edges_word} {n_edges_w}"
            )
        if every_edge and any(v < 1 for v in npe):
            raise ValueError(f"wire {i}: every edge needs >= 1 segment")
        out.append(npe)
    return out


FEEDS_EMPTY_REFUSAL = "feeds must contain at least one entry"


def normalize_feeds(
    feeds,
    feed_wire_index,
    feed_arclength,
    n_wires,
    *,
    other_ports=(),
    empty_refusal=FEEDS_EMPTY_REFUSAL,
    empty_after_entries=False,
):
    """`feeds` → ``[(wire_index, arclength or None, complex voltage), ...]``.

    ``feeds=None`` is one 1 V feed on `feed_wire_index` at `feed_arclength`.
    An empty list is refused with `empty_refusal` unless one of
    `other_ports` (the family's other drive specs) is truthy; their
    truthiness is read only for an empty list, in order, stopping at the
    first truthy one. Emptiness is tested with ``len(feeds)`` before the
    entries are read, or, with `empty_after_entries`, on the normalised list
    after them, which is razor2p's order.
    """
    if feeds is None:
        if not (0 <= feed_wire_index < n_wires):
            raise ValueError(f"feed_wire_index {feed_wire_index} out of range")
        return [(int(feed_wire_index), feed_arclength, 1.0 + 0.0j)]
    if not empty_after_entries and len(feeds) == 0 and _no_port(other_ports):
        raise ValueError(empty_refusal)
    norm = []
    for i, f in enumerate(feeds):
        if len(f) != 3:
            raise ValueError(
                f"feeds[{i}]: expected (wire_index, arclength, voltage), got {f!r}"
            )
        w_i, arc_i, v_i = f
        if not (0 <= w_i < n_wires):
            raise ValueError(
                f"feeds[{i}]: wire_index {w_i} out of range [0, {n_wires})"
            )
        norm.append((int(w_i), None if arc_i is None else float(arc_i), complex(v_i)))
    if empty_after_entries and not norm and _no_port(other_ports):
        raise ValueError(empty_refusal)
    return norm


def _no_port(ports):
    return all(not p for p in ports)


def check_feed_model(feed_model, allowed):
    """Refuse a `feed_model` outside the two-entry `allowed`, which the
    message names in the family's own order."""
    if feed_model not in allowed:
        raise ValueError(
            f"feed_model must be {allowed[0]!r} or {allowed[1]!r}, got {feed_model!r}"
        )


def check_junction_coincidence(wires_polylines, n_per_edge_per_wire, junctions):
    """Refuse junction groups whose member wire-ends do not coincide.

    momwire#522, the #518 postmortem's guardrail: an explicit ``junctions=``
    spec with a wrong wire index welds ends that sit nowhere near each other
    (KCL between non-coincident points), and the member whose entry was lost
    is silently zeroed instead — both produce a well-posed WRONG model that
    converges cleanly, which is why the mistake must refuse at construction
    rather than surface as physics.

    ``junctions`` is the solver's already-normalized list of
    ``[(wire_idx, "start"|"end"), ...]`` groups. Each group's first member is
    the reference; every other member must lie within tolerance of it. The
    tolerance is scale-aware — 1e-3 of the shortest terminal segment among
    the group's members — floored at ``_JUNCTION_COINCIDENCE_FLOOR`` so the
    deck front's node-grid quantization can never fire it. Raises
    ``ValueError`` naming the group, both ends, the distance and the
    tolerance; returns None on success.
    """
    pls = frozen_tuple(wires_polylines)
    if pls is not None:
        try:
            extra = (
                _counts_key(n_per_edge_per_wire),
                tuple(tuple((int(w), end) for w, end in g) for g in junctions),
            )
        except (TypeError, ValueError):
            pls = None
    if _COINCIDENCE_MEMO.get(
        pls,
        extra if pls is not None else None,
        lambda: _junctions_coincide(wires_polylines, n_per_edge_per_wire, junctions),
    ):
        return
    for j, group in enumerate(junctions):
        anchors = []
        seg_lens = []
        for w, end in group:
            pl = np.asarray(wires_polylines[w], dtype=float)
            npe = n_per_edge_per_wire[w]
            if end == "start":
                anchor, edge, count = pl[0], pl[1] - pl[0], npe[0]
            else:
                anchor, edge, count = pl[-1], pl[-1] - pl[-2], npe[-1]
            anchors.append(anchor)
            seg_lens.append(float(norm3(edge)) / max(int(count), 1))
        tol = max(_JUNCTION_COINCIDENCE_FLOOR, 1e-3 * min(seg_lens))
        w0, end0 = group[0]
        for (w, end), anchor in zip(group[1:], anchors[1:]):
            dist = float(norm3(anchor - anchors[0]))
            if dist > tol:
                raise ValueError(
                    f"junction {j}: members do not coincide - wire {w} {end} at "
                    f"{tuple(anchor)} is {dist:.6g} m from wire {w0} {end0} at "
                    f"{tuple(anchors[0])} (tolerance {tol:.3g} m, 1e-3 of the "
                    f"shortest terminal segment; a junction group must name "
                    f"ONE point - momwire#522)"
                )


def _junctions_coincide(wires_polylines, n_per_edge_per_wire, junctions):
    """True when every group passes `check_junction_coincidence`, decided
    over every member at once (momwire#1916 part D: the ELT whip's ~7,000
    members cost ~0.03 s a solver as a loop); False means "ask the loop",
    which then names the failing group or fails as it always did.

    The same arithmetic per member: `norm3`'s length of the terminal edge
    over its count (at least 1), the group's tolerance from the smallest,
    and `norm3` of each member's offset from the group's first."""
    if any(len(group) == 0 for group in junctions):
        return False
    members = [m for group in junctions for m in group]
    if not members:
        return True
    try:
        pls = [wires_polylines[w] for w, _end in members]
        if any(
            not isinstance(pl, np.ndarray)
            or pl.dtype != np.float64
            or pl.ndim != 2
            or pl.shape[0] < 2
            or pl.shape[1] != 3
            for pl in pls
        ):
            return False
        start = [end == "start" for _w, end in members]
        anchor = np.array([pl[0] if s else pl[-1] for pl, s in zip(pls, start)])
        edge = np.array(
            [pl[1] - pl[0] if s else pl[-1] - pl[-2] for pl, s in zip(pls, start)]
        )
        count = np.array(
            [
                max(int(n_per_edge_per_wire[w][0 if s else -1]), 1)
                for (w, _end), s in zip(members, start)
            ],
            dtype=np.float64,
        )
    except (IndexError, TypeError, ValueError):
        return False
    seg_len = norm3(edge) / count
    sizes = np.array([len(group) for group in junctions], dtype=np.int64)
    first = np.zeros(sizes.size, dtype=np.int64)
    np.cumsum(sizes[:-1], out=first[1:])
    tol = np.maximum(
        _JUNCTION_COINCIDENCE_FLOOR, 1e-3 * np.minimum.reduceat(seg_len, first)
    )
    group_of = np.repeat(np.arange(sizes.size), sizes)
    dist = norm3(anchor - anchor[first][group_of])
    return bool(np.all(dist <= tol[group_of]))


def normalize_junctions(junctions, wires_polylines, n_per_edge_per_wire):
    """The `junctions=` spec → a validated list of `(wire, "start"|"end")`.

    momwire#429 rank 8, and the audit's own note on why it is ranked where
    it is: *"prerequisite for razor node gaps"*.  A node-gap port names a
    MEMBER of a junction group, so a family that wants one first has to
    agree with every other family about what a group is and which members
    are in it.  Two constructors carried this and 16 of their 18 lines were
    identical; the two that were not are a comment and one error string
    that said ``got 0`` where the other did not.

    ``None`` means INFER from the geometry (momwire#590 step 3): coincident
    wire ends ARE a junction unless the caller says otherwise, because that
    is what the geometry means, what NEC does, and what ``RazorSolver`` and
    ``HarringtonSolver`` already did — solving the same wires apart silently
    is a wrong answer rather than a coarse one.  An EMPTY list is the
    escape, and a different statement: these wires really are disconnected.

    Wire-to-wire connectivity only.  A lone end resting in the ground plane
    is NOT inferred into a one-member grounded junction, because ground
    contact is a separate question (momwire#151) with its own tolerance and
    inferring it here would change grounded decks that read correctly today.
    Razor DOES infer it, and that asymmetry survives step 3 deliberately —
    which is also why a caller must never hand a detected-junction list back
    to a family that infers its own (``momwire.deck._solver.port_kwargs``).

    A one-member group is legal (momwire#172).  As a plain junction its KCL
    row pins ``I_end = 0``, which is numerically a free end; as a junction
    PORT it is the natural form of a lone-conductor-end attachment.
    """
    pls = frozen_tuple(wires_polylines)
    if pls is not None and not (
        junctions is None
        or (
            isinstance(junctions, (list, tuple))
            and all(isinstance(group, (list, tuple)) for group in junctions)
        )
    ):
        pls = None  # an iterator can be read once: building the key would eat it
    if pls is not None:
        # A solver per FR step re-validated the same groups
        # (a hub of a few thousand wire ends is ~10 ms of Python a step).
        # The answer is a function of the frozen polylines, the counts and
        # the groups as given; it is handed back as fresh lists, because the
        # caller owns what it gets. A refusal raises out of the compute and
        # is never stored.
        try:
            extra = (
                None
                if junctions is None
                else tuple(tuple(map(tuple, group)) for group in junctions),
                _counts_key(n_per_edge_per_wire),
            )
            hash(extra)
        except (TypeError, ValueError):
            pls = None
    if pls is None:
        return _normalize_junctions(junctions, wires_polylines, n_per_edge_per_wire)
    held = _JUNCTIONS_MEMO.get(
        pls,
        extra,
        lambda: tuple(
            tuple(group)
            for group in _normalize_junctions(
                junctions, wires_polylines, n_per_edge_per_wire
            )
        ),
    )
    return [list(group) for group in held]


def _normalize_junctions(junctions, wires_polylines, n_per_edge_per_wire):
    """`normalize_junctions`' work, every call (see there)."""
    n_w = len(wires_polylines)
    if junctions is None:
        junctions = coincident_end_groups(wires_polylines)
    out = []
    for j, group in enumerate(junctions):
        if len(group) < 1:
            raise ValueError(f"junction {j}: need >= 1 wire-end")
        members = []
        for wire, end in group:
            if not (0 <= wire < n_w):
                raise ValueError(
                    f"junction {j}: wire_idx {wire} out of range [0, {n_w})"
                )
            if end not in ("start", "end"):
                raise ValueError(
                    f"junction {j}: end must be 'start' or 'end', got {end!r}"
                )
            members.append((int(wire), end))
        out.append(members)
    check_junction_coincidence(wires_polylines, n_per_edge_per_wire, out)
    return out


def normalize_node_gaps(
    node_gaps, junctions, n_wires, *, junction_ports=(), wire_labels=None
):
    """The `node_gaps=` spec → a validated `[(wire, "start"|"end", volts)]`.

    A series EMF at a node, addressed by ONE member of the junction group it
    sits at: the gap is between that member and every other member of the
    group, which is the shape NEC's ``EX`` card writes and the only shape it
    can write (momwire#315 proposes a two-set partition for the fan-dipole
    feed that ``EX`` cannot express; this is the degenerate case of it).

    Every rule below is formulation-independent — it is about the SPEC and
    the topology, not about any basis — which is why it is here rather than
    in a solver (momwire#603 U4, on momwire#429 rank 8's normalised
    ``junctions``).  What a family cannot share is the port's COLUMN: the
    named member's current expressed in that family's own junction unknowns.
    Give that a method on the solver and everything else is this function.

    ``junction_ports`` is the junction indices already carrying a shunt port
    (momwire#172); a family with no such port passes nothing.

    How many gaps one junction takes depends on how many members it has
    (momwire#1300).  At K = 2 a gap named through either member is the SAME
    cut — one through-current, the two EMFs in series — so a second gap there
    is not a second port and is refused; a caller folds the two into one
    (the EZNEC seam's ``_assign_columns`` does exactly that).  At K >= 3 a gap
    named through member m sits in m's own branch, and gaps named through
    DIFFERENT members are different cuts with different currents: licensed
    NEC-5 serves an object on each named wire at one such node, each in its
    own wire's branch.  So K >= 3 takes one gap per member, up to all K of
    them.  With all K gapped the K port currents still sum to zero (KCL at
    the node), so the K-port admittance has rank K - 1 — adding one EMF to
    every branch only shifts the node's potential, which is physics rather
    than a defect for a caller to guard.
    """
    out = []
    if node_gaps is None:
        return out
    end_to_junction = {}
    for j, group in enumerate(junctions):
        for member in group:
            end_to_junction[member] = j
    seen_members, seen_junctions = set(), set()
    ported = set(junction_ports)
    for i, entry in enumerate(node_gaps):
        if len(entry) != 3:
            raise ValueError(
                f"node_gaps[{i}]: expected (wire_index, 'start'|'end',"
                f" voltage), got {entry!r}"
            )
        wire, end, volts = entry
        if not (0 <= wire < n_wires):
            raise ValueError(
                f"node_gaps[{i}]: wire_index {wire} out of range [0, {n_wires})"
            )
        if end not in ("start", "end"):
            raise ValueError(
                f"node_gaps[{i}]: end must be 'start' or 'end', got {end!r}"
            )
        member = (int(wire), end)
        j_idx = end_to_junction.get(member)
        if j_idx is None:
            raise ValueError(
                f"node_gaps[{i}]: the {end} of "
                f"{wire_name(wire_labels, wire, bare=True)} is not a member "
                "of any junction group — a series node gap lives at a "
                "junction; for a feed inside a wire use feeds="
            )
        if len(junctions[j_idx]) < 2:
            raise ValueError(
                f"node_gaps[{i}]: junction {j_idx} has a single member "
                "— there is no through-current path to be in series "
                "with (a lone-end attachment is junction_ports=; a lone end "
                "standing in the ground plane is fed by feeds=(wire, "
                "arclength of that end, V), the ground-contact feed, "
                "momwire#1120)"
            )
        if member in seen_members:
            raise ValueError(
                f"node_gaps[{i}]: the {end} of "
                f"{wire_name(wire_labels, wire, bare=True)} is listed twice"
            )
        if j_idx in seen_junctions and len(junctions[j_idx]) == 2:
            raise ValueError(
                f"node_gaps[{i}]: junction {j_idx} already carries a "
                "node gap and joins only two wire ends, so a gap through "
                "the other member is the far side of the same cut — one "
                "series gap per two-wire junction (sum the EMFs into one)"
            )
        if j_idx in ported:
            raise ValueError(
                f"node_gaps[{i}]: junction {j_idx} is also a junction "
                "port — the shunt (#172) and series (#305) ports of "
                "one node cannot be driven together yet"
            )
        seen_members.add(member)
        seen_junctions.add(j_idx)
        out.append((int(wire), end, complex(volts)))
    return out


# --------------------------------------------------------------------------
# A wire listed twice (momwire#1042)
# --------------------------------------------------------------------------


def wire_name(labels, w, *, bare=False):
    """How a message names solver wire `w` (momwire#2111): the deck's own
    tag(s) when `labels` (one tuple of GW tags per solver wire, or None for
    a caller with none) carries them -- one tag, or every tag of a chain the
    importer merged into one solver wire -- else the zero-based index a
    Python caller built, called that.

    `bare`: a message the C++ front cores say too, which have no labels to
    read, keeps its old words for a caller with none (``wire 1``, no
    "index"), so the two stay one sentence."""
    if labels is not None and labels[w] is not None and len(labels[w]) > 0:
        tags = [int(t) for t in labels[w]]
        if len(tags) == 1:
            return f"wire {tags[0]}"
        return (
            "wires "
            + " and ".join([", ".join(str(t) for t in tags[:-1]), str(tags[-1])])
            + " (chained into one)"
        )
    return f"wire {int(w)}" if bare else f"wire index {int(w)}"


def wires_phrase(labels, ws):
    """``(noun, names)`` for the wires `ws`, in the order given: the deck's
    own tags (each once) when every wire has them, else the solver's wire
    indices, called that (momwire#2111).  `labels` is as for `wire_name`."""
    if labels is not None and all(labels[w] for w in ws):
        names: list[int] = []
        for w in ws:
            for t in labels[w]:
                if int(t) not in names:
                    names.append(int(t))
        return ("wire" if len(names) == 1 else "wires"), names
    return ("wire index" if len(ws) == 1 else "wire indices"), [int(w) for w in ws]


def _and_list(names):
    """``3``, ``3 and 12``, ``3, 7 and 12``."""
    shown = [str(n) for n in names]
    if len(shown) == 1:
        return shown[0]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


class DuplicateWire(UserWarning):
    """A deck lists the same wire twice; it was solved ONCE (momwire#1042).

    Advisory: the answer is the antenna with the conductor present once,
    which is what NEC-2 returns for such a deck to within its own rounding
    (qantenna/airplane.nec: 68.5-91.06j as written, 68.457-91.179j with GW
    117 deleted). Two copies cannot be solved as two: every basis on one has
    an identical twin on the other, so the operator is singular and the
    split of the current between them is undefined (NEC-5 reports `Singular
    matrix`; row-order fills answer from rounding residue)."""


class DuplicateWireRefusal(NamedTuple):
    """What `drop_duplicated_wires` refused, on its ValueError's
    ``duplicate`` attribute: the two wires (``copy``, ``twin``: the solver's
    wire indices) and ``why``, so a front end that knows the deck's own wire
    names can say the same in them (momwire#2107: the NEC-5 seam names the GW
    tags, as a refusal rather than an INTERNAL ERROR frame). The exception
    stays a plain ValueError with the constructor's sentence, which every
    caller and every printout has always read."""

    copy: int
    twin: int
    why: str


class WireDedup(NamedTuple):
    """How a constructor's INPUT wires map onto the wires it solves.

    ``kept[i]`` is the input index of solved wire ``i``. ``removed`` holds
    one ``(input index, twin input index, reversed)`` per dropped copy.
    """

    n_input: int
    kept: tuple
    removed: tuple

    def solver_index(self, w):
        """The solved index of input wire `w` (its twin's, for a copy)."""
        for r, twin, _rev in self.removed:
            if w == r:
                w = twin
                break
        return self.kept.index(w)

    def to_input(self, per_solved, fill):
        """A per-solved-wire list re-expanded to input order; each dropped
        copy gets ``fill(copy index, twin_value, reversed)``."""
        out = [None] * self.n_input
        for i, w in enumerate(self.kept):
            out[w] = per_solved[i]
        for r, twin, rev in self.removed:
            out[r] = fill(r, out[twin], rev)
        return out

    def to_solved(self, per_input):
        """A per-input-wire list restricted to the solved wires."""
        return [per_input[w] for w in self.kept]


def _vertex_key(pl):
    return tuple(tuple(v) for v in np.round(np.asarray(pl, dtype=float), 9))


def _vertex_keys(pls):
    """Every polyline's `_vertex_key` at once when they all share one shape,
    else ``None`` (momwire#1420). One `np.round` over the stack rounds each
    coordinate exactly as the per-wire call does; the keys hold Python
    floats where `_vertex_key`'s hold numpy scalars of the same values, which
    hash and compare identically, so the buckets are the same buckets."""
    if not pls or any(pl.ndim != 2 for pl in pls):
        return None
    # One stack per shape (a deck mixes straight wires and polylines).
    keys = [None] * len(pls)
    by_shape: dict = {}
    for i, pl in enumerate(pls):
        by_shape.setdefault(pl.shape, []).append(i)
    for idx in by_shape.values():
        rounded = np.round(np.array([pls[i] for i in idx]), 9).tolist()
        for i, verts in zip(idx, rounded):
            keys[i] = tuple(tuple(v) for v in verts)
    return keys


def find_duplicated_wires(wires_polylines):
    """``[(input index, twin input index, reversed)]`` for every wire whose
    polyline repeats an earlier one's, vertex for vertex, in either
    direction.

    EQUAL, not close: every vertex within 1e-12 of the deck's coordinate
    scale of its twin's, i.e. the same numbers up to the rounding of a
    transform that produced them (GM copies). A duplicate is authored, not
    arrived at by drift, and a looser test would start merging merely CLOSE
    conductors, which are served — or which another rule refuses: wires
    0.6 nm apart sit in Harrington's near-coincident window and must reach
    that refusal (`test_a_chained_tolerance_is_refused...`). Candidates are
    bucketed on nanometre-rounded vertices and then compared at that
    tolerance; a pair straddling a rounding boundary is not merged, which is
    the old behaviour. It keys on WHOLE wires, so a bundle that shares a
    segment or two with other wires (a radial screen's coincident rises,
    momwire#524) is untouched. Coinciding is necessary, not sufficient:
    `drop_duplicated_wires` merges a copy only when it is also joined like
    its twin (momwire#1333).
    """
    held = frozen_tuple(wires_polylines)
    return list(
        _DUPLICATES_MEMO.get(
            held, None, lambda: tuple(_find_duplicated_wires(wires_polylines))
        )
    )


def _find_duplicated_wires(wires_polylines):
    """`find_duplicated_wires`' search, every call (see there)."""
    pls = [np.asarray(pl, dtype=float) for pl in wires_polylines]
    good = [pl for pl in pls if pl.ndim == 2 and pl.size]
    if not good:
        return []
    # The largest |coordinate| of any wire: one max over all of them.
    tol = 1e-12 * max(
        1.0, float(np.max(np.abs(np.concatenate([pl.ravel() for pl in good]))))
    )
    seen, out = {}, []
    keys = _vertex_keys(pls)
    for i, pl in enumerate(pls):
        if pl.ndim != 2:
            continue  # malformed; the caller's own shape check names it
        verts = keys[i] if keys is not None else _vertex_key(pl)
        key = min(verts, verts[::-1])
        if key in seen:
            first = seen[key]
            twin = pls[first]
            if twin.shape == pl.shape and np.max(np.abs(twin - pl)) <= tol:
                out.append((i, first, False))
                continue
            if twin.shape == pl.shape and np.max(np.abs(twin - pl[::-1])) <= tol:
                out.append((i, first, True))
                continue
        else:
            seen[key] = i
    return out


def _same(a, b):
    if a is None or b is None:
        return a is b
    try:
        if np.isnan(a) and np.isnan(b):
            return True
    except TypeError:
        pass
    return a == b


def _same_counts(a, b, rev):
    """Whether two raw `n_per_edge_per_wire` entries mesh one polyline alike
    (`b` read backwards when its copy runs the other way)."""
    if a is None or b is None:
        return a is b
    la = [int(x) for x in np.atleast_1d(a)]
    lb = [int(x) for x in np.atleast_1d(b)]
    return la == (lb[::-1] if rev else lb)


def _per_wire_entries(value, n):
    """`value` as a per-wire list, or None when it is not one (None, a
    scalar, or one spec meaning every wire)."""
    if value is None or np.ndim(value) == 0:
        return None
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    entries = list(value)
    return entries if len(entries) == n else None


def _flip(end):
    return "end" if end == "start" else "start"


def _merge_connected_alike(wires, dups, junctions):
    """Which coincident copies are DUPLICATES (momwire#1333).

    ``dups`` is `find_duplicated_wires`'s list, every copy paired with the
    first wire on its path. A copy merges into the first earlier wire on
    that path that is joined exactly as it is: at each end, the same
    junction as that wire's coincident end, or no junction at both. Returns
    ``({copy: (kept twin, reversed)}, [(copy, nearest unmerged twin)])``;
    the second list holds the coincident wires left in place because their
    connectivity differs.

    Keyed on the junction, not on the set of other wires in it: two
    coincident ends in one junction reach the same wires by construction,
    and two in different junctions do not, even when each junction holds
    nothing but other coincident copies.
    """
    if junctions is not None:
        groups = [[(int(w), end) for w, end in g] for g in junctions]
    else:
        groups = coincident_end_groups(wires)
    node = {}
    for j, group in enumerate(groups):
        for member in group:
            node[member] = j

    def joined(w, rev):
        # Ends named in the class's FIRST wire's direction.
        return tuple(node.get((w, _flip(e) if rev else e)) for e in ("start", "end"))

    classes = {}
    for r, first, rev in dups:
        classes.setdefault(first, [(first, False)]).append((r, rev))
    removed, kept_coincident = {}, []
    for members in classes.values():
        reps = []
        for w, rev in members:
            key = joined(w, rev)
            match = next(((p, prev) for p, prev, pkey in reps if pkey == key), None)
            if match is None:
                if reps:
                    kept_coincident.append((w, reps[-1][0]))
                reps.append((w, rev, key))
            else:
                p, prev = match
                removed[w] = (p, rev != prev)
    return removed, kept_coincident


def pair_subject(labels, twin, r, verb="are"):
    """``wires 3 and 12 are`` (or `verb`) for a twin and its copy, in the
    deck's tags when `labels` has them (momwire#2111); two cards of one tag
    read ``wire 2 and its copy``."""
    if labels is None:
        return f"wires {twin} and {r} {verb}"
    noun, names = wires_phrase(labels, [twin, r])
    if len(names) == 1 and noun == "wire":
        return f"wire {names[0]} and its copy {verb}"
    return f"{noun} {_and_list(names)} {verb}"


def copy_name(labels, twin, r):
    """What a refusal tells the caller to delete: the copy, by tag."""
    noun, names = wires_phrase(labels, [twin, r])
    if len(names) == 1 and noun == "wire":
        return f"the second copy of wire {names[0]}"
    return wire_name(labels, r, bare=True)


def drop_duplicated_wires(
    family,
    wires,
    n_per_edge_per_wire,
    *,
    per_wire=None,
    sites=None,
    junctions=None,
    junction_refs=(),
    refuse_reason=None,
    coincident_refusal=None,
    wire_labels=None,
    tag_refusals=True,
):
    """Solve a wire listed twice ONCE (momwire#1042), or refuse by name.

    The duplicate is DROPPED before anything is built and every
    wire-indexed argument is remapped onto the shorter list, so the solve
    never sees it; the solver re-expands its per-wire READOUTS to the
    caller's numbering (`WireDedup.to_input`), reporting the dropped copy as
    carrying no current — the kept twin carries the conductor's whole
    current, since the split between two coincident copies is exactly the
    undetermined part.

    A copy is a duplicate only when it is also CONNECTED like its twin
    (momwire#1333): each of its ends sits in the same junction as the twin's
    coincident end, or both ends are free. A coincident wire joined to
    different wires than its twin (rise k to radial k alone, under explicit
    `junctions`) is a structure the caller wrote, not a repeat: it is left in
    place and solved as written, as before #1042, and a family that cannot
    solve coincident wires refuses it by name (`coincident_refusal`, or the
    family's own refusal later). Inferred junctions group every coincident
    end, so without `junctions` every copy is connected like its twin.

    Merged only when the two copies are the same conductor in every respect
    the physics reads. Refused, naming both, when they differ in segment
    count or in any `per_wire` argument (radius, conductivity, insulation,
    distributed RLC), when a feed, load or node gap in `sites` sits on the
    copy, when dropping it would empty a junction that a junction-indexed
    argument (`junction_refs`) may address, or when the family says so
    (`refuse_reason`).

    `per_wire` maps argument name to value; `sites` maps argument name to a
    list of tuples whose first entry is a wire index. Returns
    ``(wires, n_per_edge_per_wire, per_wire, sites, junctions, dedup)`` with
    ``dedup`` None and everything returned unchanged when there is no copy.

    `wire_labels` (momwire#2111): per INPUT wire, the deck's own GW tags (a
    sequence of ints, or None for a wire with none). With them the messages
    here name the deck's wires, which is what a reader can find; without,
    they name the caller's zero-based wire indices and say so.

    `tag_refusals=False` keeps the REFUSALS in indices even with labels: a
    family whose C++ front core says the same sentence (it has no labels to
    read) passes it, so an executable and Python print one sentence on a deck.
    The advisory, which only Python prints, names tags either way.
    """
    per_wire = dict(per_wire or {})
    sites = dict(sites or {})
    dups = find_duplicated_wires(wires)
    if not dups:
        return wires, n_per_edge_per_wire, per_wire, sites, junctions, None
    n = len(wires)
    refusal_labels = wire_labels if tag_refusals else None

    def refuse(r, twin, why):
        exc = ValueError(
            f"{family}: {pair_subject(refusal_labels, twin, r)} the same wire "
            f"listed twice, and {why}, so they cannot be merged into one "
            f"conductor. Delete {copy_name(refusal_labels, twin, r)}, or make "
            f"the two copies identical - momwire#1042"
        )
        exc.duplicate = DuplicateWireRefusal(r, twin, why)
        raise exc

    removed, kept_coincident = _merge_connected_alike(wires, dups, junctions)
    if kept_coincident and coincident_refusal:
        r, twin = kept_coincident[0]
        raise ValueError(
            f"{family}: {pair_subject(refusal_labels, twin, r, 'coincide')}, "
            f"vertex for vertex, but are joined to different wires, so they are two conductors "
            f"written on one path rather than a wire listed twice, and "
            f"{coincident_refusal} - momwire#1333"
        )
    if not removed:
        return wires, n_per_edge_per_wire, per_wire, sites, junctions, None
    for r, (twin, rev) in removed.items():
        if refuse_reason:
            refuse(r, twin, refuse_reason)
        if n_per_edge_per_wire is not None and not _same_counts(
            n_per_edge_per_wire[twin], n_per_edge_per_wire[r], rev
        ):
            refuse(r, twin, "their segment counts differ")
        for name, value in per_wire.items():
            entries = _per_wire_entries(value, n)
            if entries is not None and not _same(entries[r], entries[twin]):
                refuse(r, twin, f"their {name} entries differ")
        for name, entries in sites.items():
            for entry in entries or ():
                # On the twin as much as on the copy: a gap or load on one
                # of two coincident conductors is bridged by the other.
                if int(entry[0]) in (r, twin):
                    refuse(
                        r,
                        twin,
                        f"{name} places a site on "
                        f"{wire_name(refusal_labels, int(entry[0]), bare=True)}",
                    )

    # Explicit junctions: a merged copy's end stands beside its twin's
    # coincident end (`_merge_connected_alike` merges nothing else), so
    # dropping the member changes no connectivity.
    if junctions is not None:
        new_junctions = []
        for j, group in enumerate(junctions):
            members = [(int(w), end) for w, end in group]
            kept_members = [(w, end) for w, end in members if w not in removed]
            if not kept_members:
                continue
            if (
                len(kept_members) < len(members)
                and len(kept_members) < 2
                and junction_refs
            ):
                w = next(w for w, _e in members if w in removed)
                refuse(
                    w,
                    removed[w][0],
                    f"junction {j} would be left with "
                    "one member while junction-indexed ports are declared",
                )
            new_junctions.append(kept_members)
        if len(new_junctions) != len(junctions) and junction_refs:
            w = next(iter(removed))
            refuse(
                w,
                removed[w][0],
                "dropping it would renumber the junctions "
                "that the junction-indexed ports address",
            )
        junctions = new_junctions
    elif junction_refs:
        # Inferred junctions: a group of only the copy and its twin vanishes
        # from the reduced geometry, renumbering every later group.
        reduced = [wires[w] for w in range(n) if w not in removed]
        if len(coincident_end_groups(reduced)) != len(coincident_end_groups(wires)):
            w = next(iter(removed))
            refuse(
                w,
                removed[w][0],
                "dropping it would renumber the junctions "
                "that the junction-indexed ports address",
            )

    kept = tuple(i for i in range(n) if i not in removed)
    new_index = {w: i for i, w in enumerate(kept)}
    dedup = WireDedup(
        n, kept, tuple((r, t, v) for r, (t, v) in sorted(removed.items()))
    )

    wires = [wires[w] for w in kept]
    if n_per_edge_per_wire is not None:
        n_per_edge_per_wire = [n_per_edge_per_wire[w] for w in kept]
    for name, value in per_wire.items():
        entries = _per_wire_entries(value, n)
        if entries is not None:
            per_wire[name] = [entries[w] for w in kept]
    for name, entries in sites.items():
        if entries:
            sites[name] = [(new_index[int(e[0])],) + tuple(e[1:]) for e in entries]
    if junctions is not None:
        junctions = [[(new_index[w], end) for w, end in g] for g in junctions]

    # ONE advisory per construction, however many copies: a GM-built wire
    # grid can repeat hundreds (cebik 6-6-nec4.nec: 1372).
    # momwire#2111: the deck's own tags when the caller has them (a card the
    # importer cut into pieces repeats one pair of tags once per piece, so a
    # repeat is said once), else the solver's wire indices, called that.
    pairs = []
    for r, twin, _rev in dedup.removed:
        _noun, names = wires_phrase(wire_labels, [twin, r])
        text = _and_list(names) if len(names) > 1 else f"{names[0]} (twice)"
        if text not in pairs:
            pairs.append(text)
    noun = (
        "wires"
        if wire_labels is not None and all(wire_labels[w] for w in range(n))
        else "wire indices"
    )
    named = "; ".join(pairs[:6]) + (
        f"; and {len(pairs) - 6} more pairs" if len(pairs) > 6 else ""
    )
    warnings.warn(
        f"{family}: {len(pairs)} wire(s) listed twice (their vertices "
        f"coincide), each solved ONCE as the first of its pair: {noun} "
        f"{named}. Two coincident copies have no answer of their own - the "
        f"split of current between them is undetermined - and the conductor "
        f"present once is what NEC-2 returns for such a deck. Each later "
        f"copy's current reads as 0; the first carries it all. Delete the "
        f"copies to silence this - momwire#1042",
        DuplicateWire,
        stacklevel=3,
    )
    return wires, n_per_edge_per_wire, per_wire, sites, junctions, dedup


def reads_input_wires(kind):
    """Decorate a per-wire READOUT so it speaks the caller's wire numbering
    when a duplicate was dropped (momwire#1042); a no-op otherwise.

    ``kind`` is how the readout is shaped:

    * ``"per_wire"`` — ``(coeffs, s_array=None) -> [per-wire array]``
      (`currents_at_knots`, `current_slopes`). `s_array` arrives in input
      numbering and is restricted to the solved wires; the result is
      re-expanded with ZEROS at each dropped copy, sized like its own
      `s_array` entry, else like its twin's.
    * ``"loss"`` — ``-> (total, per_wire ndarray)`` (`wire_loss_power`); the
      copy dissipates 0 W.
    * ``"placements"`` — ``-> [FeedPlacement]``; each `wire` is mapped back.

    Internal callers that index the result by SOLVED wire pass
    ``_solved=True``.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, _solved=False, **kwargs):
            dedup = getattr(self, "_wire_dedup", None)
            if dedup is None or _solved:
                return fn(self, *args, **kwargs)
            if kind == "placements":
                return [p._replace(wire=dedup.kept[p.wire]) for p in fn(self)]
            if kind == "loss":
                total, per_wire = fn(self, *args, **kwargs)
                full = dedup.to_input(list(per_wire), lambda r, v, rev: 0.0)
                return total, np.asarray(full, dtype=np.asarray(per_wire).dtype)
            args = list(args)
            s_in = kwargs.pop("s_array", args.pop(1) if len(args) > 1 else None)
            s_solved = None if s_in is None else dedup.to_solved(list(s_in))
            out = fn(self, *args, s_array=s_solved, **kwargs)

            def zeros(r, twin_value, _rev):
                n = len(twin_value) if s_in is None else len(s_in[r])
                return np.zeros(n, dtype=np.asarray(twin_value).dtype)

            return dedup.to_input(list(out), zeros)

        wrapper.reads_input_wires = kind
        return wrapper

    return decorate


# --------------------------------------------------------------------------
# The mesh floor at a gap (momwire#959) — a STOPGAP advisory
# --------------------------------------------------------------------------


class GapMeshFloor(UserWarning):
    """Segments shorter than the wire's radius at a gap (momwire#959).

    The thin-wire model (a reduced or extended kernel with a delta-gap
    source) is unreliable where the segments at a gap are shorter than the
    wire radius: the answer drifts toward 0 ohm as they shrink instead of
    converging. Advisory only: nothing is remeshed or refused. The text
    depends on the kernel that ran (`advise_gap_mesh_floor`'s
    `exact_kernel`):

    * A family with no exact kernel points at momwire#1330, still open for
      it.
    * A bspline solve that COULD take the exact ring kernel (momwire#1408)
      but did not names it: `exact_kernel=True` with an end-port feed (two
      facing wire ends driven through `junction_ports`) converges at such a
      mesh.
    * A bspline solve that RAN the exact kernel (momwire#1412) does not
      collapse; instead a zero-width gap has no limiting reactance there --
      each halving of the segments at it adds about 4 ln2 w eps0 a of
      susceptance (0.18 mS of the 0.197 mS asymptote by delta/a 0.18 at
      d/lambda 0.0085; X falls ~1 ohm per halving), so the reactance keeps
      drifting. The advisory says that and names the end-port feed, and the
      end-port junction ports themselves are not gaps under it: their gap
      is the geometric distance between the two ends, fixed under
      refinement, and that ladder converges first order down to delta/a
      0.28 (momwire#1408's study). Its floor is `GAP_FLOOR_EXACT` = 1,
      higher than the extended kernel's 0.6: under the exact kernel nothing
      collapses, and what the advisory marks is where the drift starts
      (momwire#1675, a = 38 mm monopole over PEC at 14 MHz, bspline, X at
      delta/a 2.8 / 1.4 / 0.70 / 0.35 / 0.18: -0.00 / +0.01 / -0.05 /
      -0.25 / -0.31 ohm, where NEC-5's own point gap holds to delta/a
      ~0.35 and razor2p's to ~0.7). A deck refined past it moves by tenths
      of an ohm per halving, which reads as non-convergence on a chart.

    Measured on a free-space 600 MHz dipole (L = 0.24 m, a = 3.175 mm, a 2 a
    mesh elsewhere), relative to the same deck with a 2 a gap segment:

    * The floor is the mesh AT A GAP. A run of 0.2 a segments ten radii long
      away from every gap moves Z by <= 1e-4, and so does one at a two-wire
      junction node.
    * FLOORS, from a uniform ladder against the delta/a ~ 2 mesh: the reduced
      kernel is 16 % off at delta/a = 0.85 (`GAP_FLOOR_REDUCED`), the
      extended kernel 9 % off at 0.6 (`GAP_FLOOR_EXTENDED`); both collapse
      below (reduced ~0 ohm by 0.35, extended by 0.3).
    * The SPAN in radii is not the variable; the number of sub-floor
      segments around the gap is, and it depends on the gap model
      (`GAP_DEPTH`): three 0.1 a segments (a 0.3 a span) collapse bspline's
      point gap, two 0.6 a ones (1.2 a) move it 2.7 %.

      - A point gap (bspline, Sin-Galerkin, either feed model) survives a
        short gap segment alone (13 % at 0.1 a, bounded as it shrinks) and a
        knot between two short ones (12 %), and fails once a sub-floor
        segment lies BEYOND those on both sides: 0.91 (0.3 a), 0.27 (0.6 a)
        with three; 1.0 / 0.49 / 0.095 with four at a knot.
      - Razor's knot gap fails with the two segments that meet at it:
        1.0 (0.1 a), 0.87 (0.3 a), 0.23 (0.6 a).
      - A point-matched segment gap fails with its own segment: 0.83
        (0.1 a), 0.61 (0.3 a), 0.40 (0.6 a). Pulse and Harrington rows are
        segment gaps too, and are treated so (not separately measured).
    * LOADS fail like feeds: a 50 ohm port with five 0.2 a segments around it
      vanishes from the answer (28 % on every family, razor's lumped loads
      included), so loads, node gaps and ports are gaps here.
    * JUNCTIONS: a fine span at a two-wire node is harmless (<= 2e-5), and
      at a T node on the reduced kernel (<= 9e-3); under the EXTENDED kernel
      the sinusoidal families fail at a T (point-matched 0.52-0.69,
      Sin-Galerkin 0.27-0.31) while bspline and razor do not (<= 3e-4). So a
      junction of three or more members counts as a gap there only.
    """


GAP_FLOOR_REDUCED = 0.85
GAP_FLOOR_EXTENDED = 0.6
GAP_FLOOR_EXACT = 1.0  # momwire#1675: where the zero-width gap's drift starts
# Sub-floor segments needed BEYOND the gap's own on each side, per gap model.
GAP_DEPTH = {"point": 1, "knot": 0, "segment": 0}


def _segment_lengths(polyline, npe):
    pl = np.asarray(polyline, dtype=float)
    lengths = norm3(np.diff(pl, axis=0))
    return np.repeat(lengths / np.asarray(npe, dtype=float), np.asarray(npe))


def gap_past_floor(polyline, npe, a, where, floor, depth):
    """``(fires, delta/a, span/a)`` for a gap at `where` on one wire: an
    arclength from the first vertex (None: the midpoint), or "start"/"end"
    for a gap at a wire end.

    The gap's own segments are the one containing it, or both meeting at it
    when it sits on a knot (to the snaps' rounding). It fires when all of
    them are shorter than ``floor * a`` and the contiguous sub-floor run
    reaches `depth` more segments beyond them on each side the wire has.
    """
    h = _segment_lengths(polyline, npe)
    knots = np.concatenate([[0.0], np.cumsum(h)])
    if where == "start":
        own = [0]
    elif where == "end":
        own = [h.size - 1]
    else:
        t = knots[-1] / 2.0 if where is None else float(where)
        k = int(np.clip(np.searchsorted(knots, t, side="right") - 1, 0, h.size - 1))
        own = [k]
        tol = 1e-11 * knots[-1]
        if k > 0 and abs(t - knots[k]) <= tol:
            own = [k - 1, k]
        elif k + 1 < h.size and abs(t - knots[k + 1]) <= tol:
            own = [k, k + 1]
    short = h < floor * a
    ratio = float(min(h[i] for i in own) / a)
    if not all(short[i] for i in own):
        return False, ratio, 0.0
    i, j = min(own), max(own) + 1
    while i > 0 and short[i - 1]:
        i -= 1
    while j < h.size and short[j]:
        j += 1
    span = float((knots[j] - knots[i]) / a)
    left = min(own) - i if min(own) > 0 else None  # None: the wire ends here
    right = j - max(own) - 1 if max(own) < h.size - 1 else None
    sides = [n for n in (left, right) if n is not None]
    return all(n >= depth for n in sides), ratio, span


_END_PORT_FEED = (
    "A gap of fixed width is the end-port "
    "feed: two facing wire ends driven through junction_ports "
    "(momwire#1408)."
)


def advise_gap_mesh_floor(
    family,
    wires_polylines,
    n_per_edge_per_wire,
    radius_per_wire,
    extended_kernel,
    gaps,
    *,
    gap_model,
    exact_kernel=None,
    fixed_gap_feed=True,
):
    """Warn `GapMeshFloor` once, naming every gap past the floor
    (`gap_past_floor` with this family's `GAP_DEPTH[gap_model]`).

    `gaps` is ``[(label, [(wire, where), ...])]``: a feed, load, port or
    junction and the wire position(s) it sits at. Deduped per gap; the worst
    member speaks for it.

    `exact_kernel` picks the text (see `GapMeshFloor`): None for a solve
    that cannot take the exact ring kernel (another family, or a bspline
    route it does not serve), False for one that could and did not, True
    for one that ran it. It never changes which gaps fire; the caller
    leaves the end ports out of `gaps` under the exact kernel
    (`solver_gaps(end_ports_are_gaps=False)`).

    `fixed_gap_feed` (momwire#1433): whether the family can drive a gap of
    fixed width -- the end-port feed, two facing wire ends through
    `junction_ports` (`ExactKernelOption.EXACT_KERNEL_FIXED_GAP_FEED`). A
    family that cannot (razor's feeds are knots) is told where one is
    instead of being told to build it.
    """
    if exact_kernel:
        floor = GAP_FLOOR_EXACT
    else:
        floor = GAP_FLOOR_EXTENDED if extended_kernel else GAP_FLOOR_REDUCED
    depth = GAP_DEPTH[gap_model]
    found = []
    for label, sites in gaps:
        worst = None
        for w, where in sites:
            a = float(radius_per_wire[w])
            if a <= 0.0:
                continue
            fires, ratio, span = gap_past_floor(
                wires_polylines[w],
                n_per_edge_per_wire[w],
                a,
                where,
                floor,
                # A node's members each see it as a wire end, with one side
                # to reach along. Not separately measured: one sub-floor
                # segment beyond the end one, as a point gap needs.
                depth if where not in ("start", "end") else max(depth, 1),
            )
            if fires and (worst is None or ratio < worst[0]):
                worst = (ratio, span)
        if worst is not None:
            found.append((label, *worst))
    if not found:
        return
    parts = []
    for label, ratio, span in found[:6]:
        part = (
            f"{label}, where the segments are down to {ratio:.3g} of the "
            f"radius over {span:.3g} radii"
        )
        if not exact_kernel and not extended_kernel and ratio >= GAP_FLOOR_EXTENDED:
            part += (
                f" (extended_kernel=True holds to delta/a ~ "
                f"{GAP_FLOOR_EXTENDED:g}, which covers this)"
            )
        parts.append(part)
    more = f"; and {len(found) - 6} more" if len(found) > 6 else ""
    where = "; ".join(parts) + more
    if exact_kernel:
        text = (
            f"{family}: the reactance depends on the mesh at {where}. "
            "Under the exact ring kernel a zero-width gap has no limiting "
            "reactance: each halving of the segments at it adds about "
            "4 ln2 w eps0 a of susceptance, so the reactance keeps drifting "
            "as the mesh is refined. "
            + (
                _END_PORT_FEED
                if fixed_gap_feed
                else "This solver's feeds are zero-width knot gaps; a gap of "
                "fixed width is bspline's end-port feed (two facing wire ends "
                "driven through junction_ports, momwire#1408)."
            )
            + " Advisory: nothing is remeshed. See stevenmburns/momwire#959."
        )
    else:
        if exact_kernel is None:
            fix = (
                "An exact kernel with a fixed-width feed is momwire#1330, "
                "open for this solver."
            )
        elif fixed_gap_feed:
            fix = (
                "exact_kernel=True with an end-port feed (two facing wire "
                "ends driven through junction_ports) converges at this "
                "mesh (momwire#1408)."
            )
        else:
            fix = (
                "exact_kernel=True removes the collapse, but this solver's "
                "knot gap has zero width, so its reactance still drifts "
                "(about 4 ln2 w eps0 a of susceptance per halving); a gap of "
                "fixed width is bspline's end-port feed (momwire#1408)."
            )
        text = (
            f"{family}: the impedance is unreliable at {where}. This "
            "solver's thin-wire model with a delta-gap source does not "
            "converge where the segments at a gap are shorter than the wire "
            f"radius: the answer drifts toward 0 ohm as they shrink. {fix} "
            "Advisory: nothing is remeshed. See stevenmburns/momwire#959."
        )
    warnings.warn(text, GapMeshFloor, stacklevel=3)


# --------------------------------------------------------------------------
# The two-radius floor on segment length (momwire#1378) — an ADVISORY
# --------------------------------------------------------------------------


class ShortSegments(UserWarning):
    """A solve's mesh has a segment shorter than two wire radii (momwire#1378).

    Below delta/a = 2 no thin-wire kernel here is inside its validity (NEC's
    own limit for its extended kernel), and the answer stops converging as the
    mesh is refined: razor2p leaves NEC-5's ladder below delta ~ a, and the
    reduced-kernel lanes rise with no limit. Advisory only: nothing is
    remeshed or refused. Independent of `GapMeshFloor`, which is the stricter,
    gap-local floor for the delta-gap source; a deck can raise both.

    SILENT where the exact ring kernel ran (any family serving it --
    `_exact_kernel_seam.ExactKernelOption` -- with `exact_kernel` True after
    resolution; momwire#1412, measured on bspline). Every segment lies in a coaxial group
    (its own straight run at least), so its self and same-line pairs take
    the exact kernel, and those are the pairs the floor is about. The pairs
    it does not cover keep the thin-wire kernel, and short segments next to
    them were measured too (end-port-fed fat dipole, a = 12.5 mm at
    lambda = 1 m, ladder delta/a 2 -> 0.25): a 45 degree bend, a 135 degree
    turn, a T junction, a radius step (0.6 a beyond it), a parallel wire 4 a
    and 10 a away, and a vertical dipole 2 a above a PEC ground all
    converge first order under the exact kernel (each step about half the
    last), where the extended kernel's steps grow. So bends, junctions,
    offset wires and images do not re-arm it. The bend's own ~1e-4 step is
    a fixed offset, not a convergence failure (momwire#1413).
    """


class ExactKernelNotApplied(ShortSegments):
    """The exact ring kernel does not reach some pairs of a mesh with
    segments under `SHORT_SEGMENT_FLOOR` radii (momwire#2498): `ShortSegments`'
    floor, re-armed where it was silenced. Two cases: "auto" engaged the
    kernel at construction and a fill route it does not serve dropped it
    (`ExactKernelOption._exact_kernel_fill_gate`), or the coaxial pair that
    spans the interface at a crossing node keeps the fill's kernel while its
    segments are that short (`RazorSolver`). A subclass, so a filter on
    `ShortSegments` keeps catching it. Advisory only."""


# Segment length over wire radius, below which the advisory fires. The floor
# the `.maa` importer already applies. Strict: exactly 2 is silent.
SHORT_SEGMENT_FLOOR = 2.0
# Relative slack so a mesh built to land ON the floor (length / n / a == 2 up
# to rounding) is not flagged by the last bit.
_SHORT_SEGMENT_SLACK = 1e-9
_SHORT_SEGMENT_NAMED = 4


def _short_segment_wires_at_once(wires_polylines, n_per_edge_per_wire, radius_per_wire):
    """`short_segment_wires` over every edge at once, or None (the loop then
    answers) for a spec that is not one (E+1, 3) float polyline and E counts
    per wire (momwire#1420 for single-edge wires, momwire#1916 part D for
    polylines: the ELT whip mixes the two).

    A wire's segments are its edges' `norm3` lengths over their counts, each
    repeated count times, so its short count is the sum of the counts of its
    short edges and its shortest segment its shortest edge with a count: the
    loop's numbers from the same divisions, without materialising them."""
    n = min(len(wires_polylines), len(n_per_edge_per_wire))
    pls = [wires_polylines[w] for w in range(n)]
    try:
        counts = [np.asarray(n_per_edge_per_wire[w]) for w in range(n)]
        if any(
            not isinstance(pl, np.ndarray)
            or pl.dtype != np.float64
            or pl.ndim != 2
            or pl.shape[1] != 3
            or pl.shape[0] < 2
            or c.shape != (pl.shape[0] - 1,)
            or c.dtype.kind not in "iu"
            for pl, c in zip(pls, counts)
        ):
            return None
        a = np.array([float(radius_per_wire[w]) for w in range(n)], dtype=np.float64)
    except (IndexError, TypeError, ValueError):
        return None
    if n == 0:
        return []
    edges = np.array([pl.shape[0] - 1 for pl in pls], dtype=np.int64)
    p0 = np.concatenate([pl[:-1] for pl in pls], axis=0)
    p1 = np.concatenate([pl[1:] for pl in pls], axis=0)
    npe = np.concatenate(counts).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = norm3(p1 - p0) / npe.astype(float)
    wire_of = np.repeat(np.arange(n), edges)
    limit = SHORT_SEGMENT_FLOOR * a * (1.0 - _SHORT_SEGMENT_SLACK)
    n_short = np.zeros(n, dtype=np.int64)
    np.add.at(n_short, wire_of, np.where(h < limit[wire_of], npe, 0))
    shortest = np.full(n, np.inf)
    np.minimum.at(shortest, wire_of[npe > 0], h[npe > 0])
    found = [
        (w, float(shortest[w] / a[w]), int(n_short[w]))
        for w in np.flatnonzero((a > 0.0) & (n_short > 0)).tolist()
    ]
    found.sort(key=lambda t: (t[1], t[0]))
    return found


def short_segment_wires(wires_polylines, n_per_edge_per_wire, radius_per_wire):
    """``[(wire, shortest delta/a, n_short_segments)]`` for every wire with a
    segment under `SHORT_SEGMENT_FLOOR` radii, worst first. Reads the mesh the
    solver will solve: each edge split into its own segment count."""
    pls = frozen_tuple(wires_polylines)
    if pls is not None:
        try:
            extra = (
                _counts_key(n_per_edge_per_wire),
                np.asarray(
                    [float(radius_per_wire[w]) for w in range(len(pls))],
                    dtype=np.float64,
                ).tobytes(),
            )
        except (IndexError, TypeError, ValueError):
            pls = None
    return list(
        _SHORT_SEGMENTS_MEMO.get(
            pls,
            extra if pls is not None else None,
            lambda: tuple(
                _short_segment_wires(
                    wires_polylines, n_per_edge_per_wire, radius_per_wire
                )
            ),
        )
    )


def _short_segment_wires(wires_polylines, n_per_edge_per_wire, radius_per_wire):
    """`short_segment_wires`' census, every call (see there)."""
    found = _short_segment_wires_at_once(
        wires_polylines, n_per_edge_per_wire, radius_per_wire
    )
    if found is not None:
        return found
    found = []
    for w, (pl, npe) in enumerate(zip(wires_polylines, n_per_edge_per_wire)):
        a = float(radius_per_wire[w])
        if a <= 0.0:
            continue
        h = _segment_lengths(pl, npe)
        limit = SHORT_SEGMENT_FLOOR * a * (1.0 - _SHORT_SEGMENT_SLACK)
        n_short = int(np.count_nonzero(h < limit))
        if n_short:
            found.append((w, float(h.min() / a), n_short))
    found.sort(key=lambda t: (t[1], t[0]))
    return found


def short_segment_message(family, found, wire_labels=None):
    """The advisory sentence for `short_segment_wires`' result, naming each
    wire by the deck's own tags when `wire_labels` carries them, else by its
    index, called that (momwire#2111, `wire_name`)."""
    w0, worst, _ = found[0]
    first = wire_name(wire_labels, w0)
    if len(found) == 1:
        who = f"{first} has segments {worst:.3g} radii long (shortest)"
    else:
        named = [
            f"{wire_name(wire_labels, w)} ({ratio:.3g} radii)"
            for w, ratio, _n in found[:_SHORT_SEGMENT_NAMED]
        ]
        more = len(found) - _SHORT_SEGMENT_NAMED
        if more > 0:
            named.append(f"and {more} more")
        who = (
            f"{', '.join(named)} have segments shorter than "
            f"{SHORT_SEGMENT_FLOOR:g} radii, worst {worst:.3g} on {first}"
        )
    return (
        f"{family}: {who}; below {SHORT_SEGMENT_FLOOR:g} radii the thin-wire "
        f"kernels are outside their validity and results stop converging "
        f"(momwire#1378)."
    )


def advise_short_segments(
    family,
    wires_polylines,
    n_per_edge_per_wire,
    radius_per_wire,
    *,
    exact_kernel=False,
    wire_labels=None,
):
    """Warn `ShortSegments` once, naming the wires and the worst delta/a.
    Called from every solver's constructor once the mesh is final.
    `exact_kernel`: the exact ring kernel runs in this solve (resolved, not
    requested), which silences it (see `ShortSegments`) -- or, per wire, a
    tuple of bools (`exact_kernel_wires()`, momwire#1619): only the wires it
    reaches are silent. `wire_labels`: per wire, the deck's own tags, which
    the advisory names (momwire#2111)."""
    per_wire = isinstance(exact_kernel, (tuple, list))
    if exact_kernel and not per_wire:
        return
    found = short_segment_wires(wires_polylines, n_per_edge_per_wire, radius_per_wire)
    if per_wire:
        found = [f for f in found if not exact_kernel[f[0]]]
    if found:
        warnings.warn(
            short_segment_message(family, found, wire_labels),
            ShortSegments,
            stacklevel=3,
        )


def solver_gaps(solver, *, junctions_are_gaps=False, end_ports_are_gaps=True):
    """Every gap a constructed solver carries, as `advise_gap_mesh_floor`
    takes them: feeds, lumped loads, node gaps, junction ports and node
    ports — and, when `junctions_are_gaps`, every junction of three or more
    members — each labelled with its wire and position.

    `end_ports_are_gaps=False` leaves out the ports on a ONE-member junction
    (a lone wire end: the end-port feed), whose gap is geometric rather than
    the mesh's -- under the exact ring kernel it converges (momwire#1412).

    Each wire is named by the deck's own tags when the solver carries them
    (`_wire_labels`, momwire#2111), else by its index, called that."""
    labels = getattr(solver, "_wire_labels", None)
    gaps = []
    for i, (w, arc, _v) in enumerate(getattr(solver, "feeds", None) or []):
        pos = "its midpoint" if arc is None else f"{float(arc):.4g} m"
        gaps.append(
            (f"source {i} ({wire_name(labels, int(w))} at {pos})", [(int(w), arc)])
        )
    for i, (w, arc, _z) in enumerate(getattr(solver, "lumped_loads", None) or []):
        pos = "its midpoint" if arc is None else f"{float(arc):.4g} m"
        gaps.append(
            (f"load {i} ({wire_name(labels, int(w))} at {pos})", [(int(w), arc)])
        )
    for i, (w, end, _v) in enumerate(getattr(solver, "node_gaps", None) or []):
        gaps.append(
            (f"node gap {i} ({wire_name(labels, int(w))} {end})", [(int(w), end)])
        )
    junctions = getattr(solver, "junctions", None) or []
    ported = set()
    for kind, ports in (
        ("junction port", getattr(solver, "junction_ports", None) or []),
        ("node port", getattr(solver, "node_ports", None) or []),
    ):
        for i, entry in enumerate(ports):
            j = int(entry[0])
            if 0 <= j < len(junctions):
                ported.add(j)
                members = [(int(w), end) for w, end in junctions[j]]
                if not end_ports_are_gaps and len(members) == 1:
                    continue
                gaps.append((f"{kind} {i} (junction {j})", members))
    if junctions_are_gaps:
        for j, group in enumerate(junctions):
            if j not in ported and len(group) >= 3:
                members = [(int(w), end) for w, end in group]
                gaps.append((f"junction {j} ({len(group)} wires)", members))
    return gaps
