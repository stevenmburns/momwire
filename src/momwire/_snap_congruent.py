"""Snap wires that are rotated copies of one another, to within a deck's
print precision, onto exact copies (momwire#2237, the opt-in
`snap_congruent`).

A deck printed by EZNEC carries about seven significant figures a
coordinate, so the radials of a radial field are rotated copies only to
that rounding, about 5e-7 of a coordinate. Every engine solves such a deck
as written. The bs2 buried fill's keyed cross triples (`cross_triple_reuse`)
then merge nothing, because its 2^-40 key sees every radial as different
(scratch/2237-triple-memo, step 7). This pre-pass makes the copies exact
BEFORE anything reads the geometry, so the key merges as on a deck written
to full precision. It changes the answer by the print rounding, towards the
structure the deck describes.

WHAT IS SNAPPED. About each vertical axis (a vertical line a wire of the
deck stands on, `_rotational_symmetry`'s reading of an axis), the other
wires fall into candidate sets of one PROFILE: the same vertex count and,
vertex for vertex, the same distance from the axis and the same height,
within `tol` (either vertex order). A set is snapped when a rotation by
2*pi/N about the axis maps it onto itself within `tol`
(`_rotational_symmetry._try_partition`, the sector route's own matcher):
its orbits of N copies. Each orbit becomes N exact copies at exactly
2*pi*s/N: its profile is the MEAN of the N members rotated back into
sector 0, each member that mean rotated forward (`_SNAP_PROFILE`); where
one vertical plane through the axis also maps every orbit onto itself (a
radial field's radials each lie in one), the profile is made symmetric in
that plane too (`_mirror`), which the keyed fill needs. The mean
rather than one member, for the reason `_rotational_symmetry._idealised`
gives: a junction rotates with its wires, so ends that coincide in each
copy average to ends that coincide, and the mean averages the copies'
print rounding instead of copying one copy's. A rotation by a multiple of
pi/2 is exact (no cos(pi/2) = 6e-17).

WHAT IS LEFT ALONE, byte for byte: a set no rotation maps onto itself
within `tol` (one copy 10x `tol` out of place leaves its whole set as
written), the axis wires, every wire of a deck with no vertical wire, and
an axis whose copies already agree to `EXACT_REL` (a deck written to full
precision is solved as given). An axis's snap is also refused, and the
axis left as written, when it would move a vertex by more than `tol`,
change which wire ends momwire's junction rule joins (1e-9 m), or carry a
vertex across the ground plane's contact band: the snap never changes the
deck's connectivity or its ground contact.

THE TOLERANCE. `TOL_REL` of the deck's extent (its largest coordinate
magnitude, as the sector route reads it). A coordinate printed to seven
significant figures is off by at most 5e-7 of its own magnitude, so by at
most 5e-7 of the extent; a vertex's x and y together by 7.1e-7, and two
copies' rotated vertices by at most 1.41e-6 of the extent. 2e-6 holds that
worst case with 1.4x margin (the sector route's 1e-6 is under it). Six
decimals are off by 5e-7 m a coordinate, inside 2e-6 of any extent past
0.71 m. A deliberate difference of 1 % (the asymmetric control) is 5,000
times the bar.

Engine-agnostic: a function of polylines only. BSplineSolver calls it
(the bs2 family, where the keyed cross triples pay); another family would
take a keyword and this call.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import _rotational_symmetry as _rs
from ._vec3 import norm3

TOL_REL = 2e-6

# An axis whose copies already agree to this fraction of the extent is left
# as written (the sector route's line between "as given" and "idealised").
EXACT_REL = _rs.EXACT_REL

# MEASURE-ONLY: "reference" makes each orbit sector 0's profile rotated,
# instead of the mean of its members; False for `_SNAP_ANGLES` rotates each
# member's profile by its own measured angle instead of exactly 2*pi*s/N.
# False for `_SNAP_MIRROR` keeps the rotation mean where the set is also
# its own mirror image (`_mirror`). The step-8 study (scratch/2237-triple-
# memo, 2026-12-05) measured each against the shipped choice: own angles
# refuse themselves at 16 and 32 radials (a radial's two legs read different
# angles, so their shared end would part); sector 0's profile moves Zin 5-6x
# the print rounding once no radial prints exactly; without the mirror step a
# turned field keys to 1.7-1.8x the full-precision deck's classes.
_SNAP_PROFILE = "mean"
_SNAP_ANGLES = True
_SNAP_MIRROR = True

# What the snaps did since the counters were last reset (a test or a study
# resets them): decks read, decks snapped, the orbits read about a snapped
# axis (an exact one, left as written, included), wires snapped (a wire
# counts when a byte of it moved), axes refused, and the largest distance a
# vertex moved (m).
SNAP_STATS = dict.fromkeys(
    ("decks", "snapped_decks", "orbits", "wires", "refused", "max_move"), 0
)


class Snap(NamedTuple):
    """One deck's snap: the polylines (the deck's own arrays where nothing
    moved), the wires moved, the orbits snapped as `(axis, n, wires)`, the
    largest distance a vertex moved (m), and why an axis was left as written
    (None when none was)."""

    polylines: list
    wires: int
    orbits: tuple
    max_move: float
    refused: str | None


def _cs(s, n):
    """(cos, sin) of 2*pi*s/n, exact at multiples of pi/2."""
    if (4 * s) % n == 0:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[(4 * s // n) % 4]
    t = 2.0 * math.pi * s / n
    return math.cos(t), math.sin(t)


def _turn(p, cs):
    """Points `p` (relative to the axis) turned by `cs` about z, element by
    element, so a vertex's image depends on that vertex alone: two wires
    that share an end compute the same bits for it."""
    c, si = cs
    q = np.empty_like(p)
    q[:, 0] = c * p[:, 0] - si * p[:, 1]
    q[:, 1] = si * p[:, 0] + c * p[:, 1]
    q[:, 2] = p[:, 2]
    return q


def _profile(pl, axis):
    """(distance from the axis, height) per vertex."""
    return np.column_stack([np.hypot(pl[:, 0] - axis[0], pl[:, 1] - axis[1]), pl[:, 2]])


def _candidate_sets(polylines, wires, axis, tol):
    """`wires` grouped by profile within `tol`, in wire order."""
    prof = {w: _profile(polylines[w], axis) for w in wires}
    left = list(wires)
    sets = []
    while left:
        w0 = left.pop(0)
        p0 = prof[w0]
        group = [w0]
        rest = []
        for u in left:
            p = prof[u]
            same = p.shape == p0.shape and (
                float(np.max(np.abs(p - p0))) <= tol
                or float(np.max(np.abs(p[::-1] - p0))) <= tol
            )
            (group if same else rest).append(u)
        left = rest
        sets.append(group)
    return sets


def _angle_of(pl, axis):
    """Azimuth of a polyline's farthest vertex from the axis."""
    return _rs._far_azimuth(pl, axis)


def _profiles(polylines, axis, n, sectors, rev):
    """Each orbit's profile (relative to the axis) as `[n, sectors, rev, c,
    profile, (cos, sin) a sector]`, one entry an orbit `c` of the set."""
    centre = np.array([axis[0], axis[1], 0.0])
    items = []

    def member(s, c):
        pl = polylines[sectors[s][c]]
        return pl[::-1] if rev and rev[s][c] else pl

    for c in range(len(sectors[0])):
        if _SNAP_ANGLES:
            fwd = [_cs(s, n) for s in range(n)]
            back = [_cs((n - s) % n, n) for s in range(n)]
        else:
            a0 = _angle_of(member(0, c), axis)
            t = [_angle_of(member(s, c), axis) - a0 for s in range(n)]
            fwd = [(math.cos(x), math.sin(x)) for x in t]
            back = [(math.cos(-x), math.sin(-x)) for x in t]
        if _SNAP_PROFILE == "reference":
            prof = member(0, c) - centre
        else:
            acc = np.zeros_like(member(0, c))
            for s in range(n):
                acc += _turn(member(s, c) - centre, back[s])
            prof = acc / n
        items.append([n, sectors, rev, c, prof, fwd])
    return items


def _reflect(p, beta):
    """Points `p` (relative to the axis) reflected in the vertical plane
    through the axis at azimuth `beta`, element by element."""
    c2, s2 = math.cos(2.0 * beta), math.sin(2.0 * beta)
    q = np.empty_like(p)
    q[:, 0] = c2 * p[:, 0] + s2 * p[:, 1]
    q[:, 1] = s2 * p[:, 0] - c2 * p[:, 1]
    q[:, 2] = p[:, 2]
    return q


def _mirror_one(item, beta, tol):
    """`item`'s profile made symmetric in the plane at `beta`, or None when
    that plane does not map its orbit onto itself within `tol`."""
    n, _sectors, _rev, _c, prof, _fwd = item
    image = _reflect(prof, beta)
    for s in range(n):
        turned = _turn(prof, _cs(s, n))
        for flip in (False, True):
            img = image[::-1] if flip else image
            if float(np.max(norm3(img - turned))) <= tol:
                back = _turn(image, _cs((n - s) % n, n))
                if flip:
                    back = back[::-1]
                return (prof + back) / 2.0
    return None


def _components(items, deck, axis, tol):
    """The items (orbits) grouped by the wire ends they share off the axis
    (momwire's junction rule), as lists of item indices."""
    from ._junction_rule import coincident_end_groups

    owner = {}
    for i, (n, sectors, _rev, c, _prof, _fwd) in enumerate(items):
        for s in range(n):
            owner[sectors[s][c]] = i
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for g in coincident_end_groups(deck):
        w0, e0 = g[0]
        p = deck[int(w0)][0 if e0 == "start" else -1]
        if math.hypot(p[0] - axis[0], p[1] - axis[1]) <= tol:
            continue  # on the axis: every rotation and reflection fixes it
        mine = sorted({owner[int(w)] for w, _e in g if int(w) in owner})
        for i in mine[1:]:
            parent[find(i)] = find(mine[0])
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _mirror(items, deck, axis, tol):
    """The profiles made mirror-symmetric too, where one vertical plane
    through the axis maps their orbits onto themselves within `tol`.

    A radial field is not only N rotated copies: each radial lies in a
    vertical plane, so the field is also its own mirror image (the dihedral
    group, 2N elements). The keyed cross triples count a pair and its mirror
    image as one class, and a deck written to full precision keeps that to
    the last bits. The rotation mean alone does not: it averages each
    radial's print rounding into a profile that leans off its plane by
    ~1e-7 rad, so the mirror pairs of a snapped deck differ past bs2's
    2^-40 key (measured: a 16-radial field turned 7 deg, 158,257 classes
    against the full-precision deck's 94,226). So each profile P that a
    reflection T maps onto a rotation of itself (either vertex order)
    becomes the mean of P and its image rotated back, (P + T P) / 2.

    Orbits that share a wire end off the axis (a radial's air and buried
    legs) take ONE plane, so the end stays one point: of the planes through
    each such orbit's farthest vertex, the first that maps all of them. A
    group no plane maps keeps its rotation mean, and so does every orbit
    when `_SNAP_MIRROR` is False (the measurement of the rotation mean
    alone)."""
    out = list(items)
    for comp in _components(items, deck, axis, tol):
        for i in comp:
            prof = items[i][4]
            rho = np.hypot(prof[:, 0], prof[:, 1])
            if float(np.max(rho)) <= tol:
                continue
            k = int(np.argmax(rho))
            beta = math.atan2(prof[k, 1], prof[k, 0])
            got = [_mirror_one(items[j], beta, tol) for j in comp]
            if all(g is not None for g in got):
                for j, g in zip(comp, got):
                    out[j] = [*items[j][:4], g, items[j][5]]
                break
    return out


def _write(items, out, axis):
    """Each orbit's N exact copies into `out`."""
    centre = np.array([axis[0], axis[1], 0.0])
    for n, sectors, rev, c, prof, fwd in items:
        for s in range(n):
            q = _turn(prof, fwd[s]) + centre + 0.0
            if rev and rev[s][c]:
                q = q[::-1]
            out[sectors[s][c]] = np.ascontiguousarray(q)


def _partition(polylines):
    from ._junction_rule import coincident_end_groups

    rep = {}
    for g in coincident_end_groups(polylines):
        members = [(int(w), str(e)) for w, e in g]
        for m in members:
            rep[m] = min(members)
    return {
        (w, e): rep.get((w, e), (w, e))
        for w in range(len(polylines))
        for e in ("start", "end")
    }


def _ground_sides(polylines, gz):
    from ._ground_spec import ground_touch_tol

    sides = []
    for a in polylines:
        band = ground_touch_tol(a)
        sides.append(
            np.where(a[:, 2] > gz + band, 1, np.where(a[:, 2] < gz - band, -1, 0))
        )
    return sides


def snap(polylines, ground_z=None, tol_rel=TOL_REL) -> Snap:
    """The deck `polylines` with every congruent set snapped (module
    docstring), as a :class:`Snap`."""
    deck = [np.asarray(p, dtype=float) for p in polylines]
    SNAP_STATS["decks"] += 1
    if not deck:
        return Snap(list(polylines), 0, (), 0.0, None)
    extent = max(float(np.max(np.abs(p))) for p in deck)
    tol = tol_rel * extent
    try:
        seeds = _rs._vertical_seeds(deck, tol)
    except _rs.RotationalSymmetryRefused:
        return Snap(list(polylines), 0, (), 0.0, None)
    base_partition = _partition(deck)
    base_sides = None if ground_z is None else _ground_sides(deck, float(ground_z))
    out = list(deck)
    done = set()
    orbits = []
    refused = None
    for axis, axial in _rs._lines(deck, seeds, tol):
        done |= set(axial)
        found_here = []
        items = []
        for cand in _candidate_sets(
            deck, [w for w in range(len(deck)) if w not in done], axis, tol
        ):
            if len(cand) < 2:
                continue
            found = _rs._try_partition(deck, sorted(cand), axis, tol)
            if found is None:
                continue
            n, sectors, rev = found
            done |= set(cand)
            items.extend(_profiles(deck, axis, n, sectors, rev))
            found_here.append((axis, n, tuple(sorted(cand))))
        if not found_here:
            continue
        attempts = [_mirror(items, deck, axis, tol), items] if _SNAP_MIRROR else [items]
        for tried in attempts:
            trial = list(out)
            _write(tried, trial, axis)
            # An orbit whose copies already agree to `EXACT_REL` stays as
            # written (a C2 head printed exactly, beside radials that snap).
            for n, sectors, _rev, c, _prof, _fwd in tried:
                ws = [sectors[s][c] for s in range(n)]
                if max(float(np.max(norm3(trial[w] - deck[w]))) for w in ws) <= (
                    EXACT_REL * extent
                ):
                    for w in ws:
                        trial[w] = out[w]
            if _partition(trial) == base_partition:
                break
        move = max(float(np.max(norm3(a - b))) for a, b in zip(deck, trial))
        if move <= EXACT_REL * extent:
            continue  # already exact copies: solved as given
        why = None
        if move > tol:
            why = (
                f"a vertex would move {move:.2g} m, past {tol_rel:.0e} x {extent:.3g} m"
            )
        elif _partition(trial) != base_partition:
            why = "the snap would change which wire ends join"
        elif base_sides is not None and any(
            not np.array_equal(a, b)
            for a, b in zip(base_sides, _ground_sides(trial, float(ground_z)))
        ):
            why = "the snap would move a vertex across the ground plane's contact band"
        if why is not None:
            refused = refused or f"axis ({axis[0]:.3g}, {axis[1]:.3g}): {why}"
            SNAP_STATS["refused"] += 1
            continue
        out = trial
        orbits.extend(found_here)
    moved = [w for w, (a, b) in enumerate(zip(deck, out)) if a.tobytes() != b.tobytes()]
    if not moved:
        return Snap(list(polylines), 0, (), 0.0, refused)
    max_move = max(float(np.max(norm3(deck[w] - out[w]))) for w in moved)
    result = [out[w] if w in set(moved) else polylines[w] for w in range(len(deck))]
    SNAP_STATS["snapped_decks"] += 1
    SNAP_STATS["orbits"] += sum(len(o[2]) // o[1] for o in orbits)
    SNAP_STATS["wires"] += len(moved)
    SNAP_STATS["max_move"] = max(SNAP_STATS["max_move"], max_move)
    return Snap(result, len(moved), tuple(orbits), max_move, refused)
