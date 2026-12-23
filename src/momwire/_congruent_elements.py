"""Array elements and which of them are translates of one another: the
notion `ArrayBlockSolver`'s shape classes are built on, kept apart from
`array_block` so that another reader of it (`feed_break`'s sibling breaks,
momwire#2407) shares it rather than spelling a second one.

An ELEMENT is a connected component of wires sharing anchor points
(`wire_to_element`). Two elements are translates when the GEOMETRIC part of
`array_block._shape_classes`' signature agrees: the segment midpoints
recentred on the element's centroid, sorted lexicographically and rounded to
`tol`, and the per-segment radius in that order (`element_signature`).
"""

from __future__ import annotations

import numpy as np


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
