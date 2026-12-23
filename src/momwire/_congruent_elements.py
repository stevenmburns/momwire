"""Array elements and which of them are translates of one another: the one
notion `ArrayBlockSolver`'s shape classes and `feed_break`'s sibling breaks
(momwire#2407) share.

An ELEMENT is a connected component of wires sharing anchor points
(`wire_to_element`). Two elements are CONGRUENT SIBLINGS when the GEOMETRIC
part of `array_block._shape_classes`' signature agrees: the segment midpoints
recentred on the element's centroid, sorted lexicographically and rounded to
`tol`, and the per-segment radius in that order (`element_signature`). That
is exactly the signature `ArrayBlockSolver` groups by, less the basis-support
term, which is read after the basis is built: a sibling is decided on the
CALLER's mesh, before `feed_break` halves anything, so it can be broken alike.
Two geometric translates that differ only in where a node gap or a junction
port falls are siblings here and still two ArrayBlock shapes there; breaking
one alike then costs its unknown and buys no reuse, and cannot cost an answer
(Steve, 12-18: "Dropping C1 never excludes the right answer; it only adds one
unknown"). Translates only, as ArrayBlock: a rotated copy is not a sibling
here; it is an IMAGE.

`image_sites` adds the images (momwire#2407, after the translates): every
break is broken alike on each image of its wire under the deck's largest
group of rotations about a vertical axis and reflections in vertical planes
through it, read off the geometry alone (`_mirror_symmetry.find_group` at
the sector route's bar, `_rotational_symmetry.TOL_REL` of the deck's
extent, and kept only where every wire's image carries its mesh and
radius: `symmetry_actions`), when its rotations carry some wire onto
another: a lone dipole's own mirror image is not an image here. That is the largest group any reading of the
sector route can use, so the route, reading it or a subgroup of it, finds
every break's image a break, and the dense solve breaks the same sites: the
route is a solve of the same basis (its `drift`, against the dense solve of
the same deck). All or nothing: when one image cannot take the break, by
the sibling rule below, no image is broken, and the sector route steps
aside as before.

`sibling_sites` places, on every sibling of a broken element, the same break
at the corresponding site (the same segment centre, or the knot between the
same two segments, matched rank by rank in the canonical order), with no
source there. The executables' C++ mirrors it
(`bspline::feed_sibling_sites`, `_bspline_front_core.cpp`).
"""

from __future__ import annotations

import hashlib
import pickle
from collections import OrderedDict

import numpy as np

from ._vec3 import norm3


def wire_to_element(wires_polylines, tol=1e-6):
    """Group polylines into electrically connected elements by shared anchors.

    Two polylines belong to the same element when any of their anchor points
    coincide (within `tol`): wires inside one array element meet end-to-end at
    junction nodes, while distinct elements are spatially separated. Pure
    geometry — no junction list or builder metadata needed.

    Returns (wire_elem, n_elem) where `wire_elem[w]` is the element id of wire
    `w`, with element ids assigned in order of first appearance (so wire 0 is
    always in element 0).

    Public (#932, as `momwire.array_block.wire_to_element`) because callers
    outside momwire ask the same question this solver does — "is this
    geometry an array, and of how many elements?" — and a second spelling of
    the rule would drift from the one the partition actually uses. Takes bare
    polylines, so it answers without a solver.
    """
    n_w = len(wires_polylines)
    parent = list(range(n_w))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Map each rounded anchor coordinate to the wires that touch it, unioning
    # every wire that shares a node. Rounding to a `tol` grid merges anchors
    # that are coincident to ~1e-12 (consecutive segments / junctions) while
    # keeping distinct elements (separated by >> tol) apart.
    coord_to_wire = {}
    for w, pl in enumerate(wires_polylines):
        for pt in np.asarray(pl, dtype=float):
            key = tuple(np.round(pt / tol).astype(np.int64))
            prev = coord_to_wire.get(key)
            if prev is None:
                coord_to_wire[key] = w
            else:
                union(prev, w)

    # Relabel component roots to dense element ids in order of first appearance.
    roots = [find(w) for w in range(n_w)]
    label_of_root = {}
    wire_elem = np.empty(n_w, dtype=np.int64)
    for w, r in enumerate(roots):
        if r not in label_of_root:
            label_of_root[r] = len(label_of_root)
        wire_elem[w] = label_of_root[r]
    return wire_elem, len(label_of_root)


def element_signature(seg_l, seg_r, seg_a, segs, tol=1e-6):
    """``(signature, order)`` of the element owning segments `segs` (global
    indices): its midpoints recentred on their mean, rounded to `tol` and
    sorted lexicographically (`order`, indices into `segs`), with the radii
    in that order. Two elements are translates iff their signatures match,
    and then `segs[order]` of one corresponds to `segs[order]` of the other
    segment for segment."""
    segs = np.asarray(segs)
    mids = 0.5 * (seg_l[segs] + seg_r[segs])
    mids = mids - mids.mean(axis=0)
    key = np.round(mids / tol).astype(np.int64)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    sig = (
        key[order].tobytes()
        + bytes(str(key.shape), "ascii")
        + np.asarray(seg_a[segs], dtype=np.float64)[order].tobytes()
    )
    return sig, order


def caller_mesh(polylines, n_per_edge):
    """``(seg_l, seg_r, seg_offsets)`` of the CALLER's uniform mesh, built as
    `BSplineSolver._build_geometry` builds a wire `feed_break` does not
    halve."""
    seg_l, seg_r, offsets = [], [], [0]
    for pl, npe in zip(polylines, n_per_edge):
        pl = np.asarray(pl, dtype=float)
        for e_idx in range(pl.shape[0] - 1):
            p0, p1 = pl[e_idx], pl[e_idx + 1]
            n_e = int(npe[e_idx])
            t = np.linspace(0.0, 1.0, n_e + 1)
            pts = (1 - t[:, None]) * p0[None, :] + t[:, None] * p1[None, :]
            seg_l.append(pts[:-1])
            seg_r.append(pts[1:])
        offsets.append(offsets[-1] + int(sum(int(n) for n in npe)))
    return np.vstack(seg_l), np.vstack(seg_r), offsets


def _wire_arc(pl, npe):
    """The caller's knot arclengths of one wire (`_feed_half_position`'s)."""
    h = []
    for e_idx, n_e in enumerate(npe):
        edge_len = float(norm3(pl[e_idx + 1] - pl[e_idx]))
        h.append(np.full(int(n_e), edge_len / int(n_e)))
    h = np.concatenate(h)
    return np.concatenate([[0.0], np.cumsum(h)])


def sibling_sites(polylines, n_per_edge, radius_per_wire, kept, placed, tol=1e-6):
    """The breaks `feed_break` adds on the congruent siblings of each broken
    element (module docstring), as ``((wire, u, arc), ...)`` sorted: `u` the
    position in half segments on the caller's mesh (2k on knot k, 2s + 1 on
    segment s's centre) and `arc` its arclength along the wire.

    `kept` is the kept ports' ``(wire, u)``; `placed` every feed's
    ``(wire, u)`` with u None when it sits on no site. A corresponding site
    is NOT added on a wire where some feed lies within one segment of it
    (half positions at most 2 apart, the run rule's reach) or where a feed
    sits on no site: that feed is the wire's own, kept, part of a run or
    declined, and breaking beside it is what the run rule declines. Nor where
    the two segments of a knot break do not land adjacent on one wire of the
    sibling. Either leaves that sibling a shape of its own, as before."""
    if not kept:
        return ()
    wire_elem, n_elem = wire_to_element(polylines, tol=tol)
    seg_l, seg_r, off = caller_mesh(polylines, n_per_edge)
    n_seg = np.diff(off)
    seg_a = np.repeat(np.asarray(radius_per_wire, dtype=np.float64), n_seg)
    wire_of_seg = np.repeat(np.arange(len(polylines)), n_seg)
    members = [np.nonzero(wire_elem == e)[0] for e in range(n_elem)]
    canon = []  # per element: (signature, rank -> global segment, global -> rank)
    for e in range(n_elem):
        segs = np.concatenate(
            [np.arange(off[w], off[w + 1], dtype=np.int64) for w in members[e]]
        )
        sig, order = element_signature(seg_l, seg_r, seg_a, segs, tol)
        by_rank = segs[order]
        canon.append((sig, by_rank, {int(g): r for r, g in enumerate(by_rank)}))
    classes: dict[bytes, list] = {}
    for e in range(n_elem):
        classes.setdefault(canon[e][0], []).append(e)
    # Each kept site in its element's canonical terms: ("c", rank) for a
    # segment centre, ("k", (rank, rank)) for the knot between two segments.
    wanted: dict[bytes, set] = {}
    for w, u in kept:
        e = int(wire_elem[w])
        rank = canon[e][2]
        if u % 2:
            site = ("c", rank[int(off[w]) + (u - 1) // 2])
        else:
            k = u // 2
            site = (
                "k",
                tuple(sorted((rank[int(off[w]) + k - 1], rank[int(off[w]) + k]))),
            )
        wanted.setdefault(canon[e][0], set()).add(site)
    near = {}
    for w, u in placed:
        near.setdefault(int(w), []).append(u)
    have = {(int(w), int(u)) for w, u in kept}
    out = set()
    for sig, sites in wanted.items():
        group = classes[sig]
        if len(group) < 2:
            continue
        for e in group:
            by_rank = canon[e][1]
            for kind, r in sorted(sites):
                if kind == "c":
                    g = int(by_rank[r])
                    w = int(wire_of_seg[g])
                    u = 2 * (g - int(off[w])) + 1
                else:
                    g1, g2 = sorted(int(by_rank[x]) for x in r)
                    w = int(wire_of_seg[g1])
                    if int(wire_of_seg[g2]) != w or g2 != g1 + 1:
                        continue
                    u = 2 * (g2 - int(off[w]))
                if (w, u) in have:
                    continue
                if any(q is None or abs(q - u) <= 2 for q in near.get(w, ())):
                    continue
                out.add((w, u))
    result = []
    for w, u in sorted(out):
        arc = _wire_arc(np.asarray(polylines[w], dtype=float), n_per_edge[w])
        s = (
            float(arc[u // 2])
            if u % 2 == 0
            else 0.5 * float(arc[u // 2] + arc[u // 2 + 1])
        )
        result.append((w, u, s))
    return tuple(result)


# `symmetry_actions` by the digest of the polylines, mesh and radii: the
# group search is geometry only and a solver per frequency of one structure
# would repeat it.
_ACTIONS_CACHE: OrderedDict = OrderedDict()
_ACTIONS_CACHE_SIZE = 8


def symmetry_actions(polylines, n_per_edge, radius_per_wire):
    """``((perm, flip), ...)``: every element but the identity of the deck's
    largest group of rotations about a vertical axis and reflections in
    vertical planes through it (`_mirror_symmetry.find_group`, read at
    `_rotational_symmetry.TOL_REL` of the deck's extent, the bar the sector
    route reads a deck at), as the wire each wire is carried onto and
    whether that image runs the other way (integer and boolean arrays over
    the wires). () unless some rotation of the group carries a wire onto
    another wire. An element is kept only where
    every wire's image carries the same per-edge counts (reversed for a
    reversed image) and the same radius, so that a site maps onto a site;
    those elements are a subgroup. () when there is none. Geometry only,
    and memoised on it."""
    pls = [np.ascontiguousarray(p, dtype=np.float64) for p in polylines]
    npe = [tuple(int(n) for n in e) for e in n_per_edge]
    rad = np.asarray(radius_per_wire, dtype=np.float64)
    h = hashlib.blake2b(digest_size=20)
    h.update(pickle.dumps((pls, npe, rad), protocol=pickle.HIGHEST_PROTOCOL))
    key = h.digest()
    hit = _ACTIONS_CACHE.get(key)
    if hit is not None:
        _ACTIONS_CACHE.move_to_end(key)
        return hit
    from . import _mirror_symmetry, _rotational_symmetry

    extent = max(float(np.max(np.abs(p))) for p in pls)
    group = _mirror_symmetry.find_group(pls, _rotational_symmetry.TOL_REL * extent)
    out = []
    # Only a group whose rotations carry some wire onto ANOTHER wire: that
    # is a deck a sector reading has rotated copies to pair (a radial
    # screen, a T-top's two head wires, a row of identical elements). A
    # lone straight wire is C2v too (the half turn about the vertical
    # through its middle reverses it), but its only images are itself, so
    # an off-centre feed or trap on an ordinary dipole is not given an
    # unfed phantom break at its mirror site.
    if group is not None and not any(
        f == 0 and any(int(p[w]) != w for w in range(len(pls)))
        for (_k, f), p in zip(group.elements, group.wire_perm)
    ):
        group = None
    if group is not None:
        # an id per (counts, radius) a wire carries, read forward and back:
        # wire w's image perm[w] must carry w's, reversed when flipped
        ids: dict = {}
        fwd = np.array(
            [ids.setdefault((e, float(r)), len(ids)) for e, r in zip(npe, rad)]
        )
        rev = np.array(
            [ids.setdefault((e[::-1], float(r)), len(ids)) for e, r in zip(npe, rad)]
        )
        own = np.arange(len(pls))
        for perm, flip in zip(group.wire_perm, group.wire_flip):
            p = np.asarray(perm, dtype=np.int64)
            f = np.asarray(flip, dtype=bool)
            if not (np.any(p != own) or np.any(f)):
                continue
            if np.array_equal(fwd[p], np.where(f, rev, fwd)):
                out.append((p, f))
    out = tuple(out)
    _ACTIONS_CACHE[key] = out
    while len(_ACTIONS_CACHE) > _ACTIONS_CACHE_SIZE:
        _ACTIONS_CACHE.popitem(last=False)
    return out


def image_sites(polylines, n_per_edge, radius_per_wire, breaks, placed):
    """The breaks `feed_break` adds on the images of every break in
    `breaks` (``(wire, u)``: the kept ports' and their translates') under
    `symmetry_actions` (module docstring), as ``((wire, u, arc), ...)``
    sorted, u and arc as `sibling_sites`'. A wire w carried onto w' reads
    position u as u on w', or as 2 n - u where the image runs the other way.
    The actions are a group, so one pass reaches every image.

    `placed` is as for `sibling_sites`, and so is the rule: an image site
    on a wire with a feed of its own within one segment of it, or a feed on
    no site, cannot take the break. Then NO image is broken (an empty
    result): breaking some images and not others would leave the breaks
    unlike under the symmetry, which is what the images are for."""
    if not breaks:
        return ()
    actions = symmetry_actions(polylines, n_per_edge, radius_per_wire)
    if not actions:
        return ()
    n_seg = [int(sum(int(n) for n in e)) for e in n_per_edge]
    have = {(int(w), int(u)) for w, u in breaks}
    new = set()
    for perm, flip in actions:
        for w, u in have:
            img = int(perm[w])
            v = 2 * n_seg[w] - u if bool(flip[w]) else u
            if (img, v) not in have:
                new.add((img, v))
    near: dict[int, list] = {}
    for w, u in placed:
        near.setdefault(int(w), []).append(u)
    result = []
    for w, u in sorted(new):
        if not 0 < u < 2 * n_seg[w]:
            return ()
        if any(q is None or abs(q - u) <= 2 for q in near.get(w, ())):
            return ()
        arc = _wire_arc(np.asarray(polylines[w], dtype=float), n_per_edge[w])
        s = (
            float(arc[u // 2])
            if u % 2 == 0
            else 0.5 * float(arc[u // 2] + arc[u // 2 + 1])
        )
        result.append((w, u, s))
    return tuple(result)
