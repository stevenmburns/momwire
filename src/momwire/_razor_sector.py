"""razor2p on the sector routes (momwire#2323): `rotational_symmetry` and
`partial_rotational_symmetry`'s harmonic and mirror readings.

An acceleration only: the same deck and the same fill, solved through one
sector's rows (or the representatives' rows of the deck's mirror group)
instead of the whole matrix, so the answer is the dense solve's within the
switches' registry drift. Nothing here adds a modelling capability; a deck
the routes do not serve is solved densely and says why.

**The tents.** razor's unknowns are tents, and a junction tent straddles two
wires: at a junction of K ends it carries the K-1 through-currents from the
junction's FIRST end into each other one (`RazorSolver._find_junctions`).
The block-circulant algebra (and the mirror group's) needs every unknown to
map onto an unknown under each symmetry element (momwire#1251's design
problem). This module reads that off the tents themselves rather than off
their wires: an element carries each segment onto a segment (the wire map of
`SectorMap` / `MirrorGroup`, a reversed member's segments taken backwards),
so it carries a tent with wings (a, b) onto the pair of image segments, and
the deck's tents are equivariant exactly when that pair is a tent -- in
either order. Each wing's current runs along `wing_sigma * seg_t`, so the
image's sign is read off one wing (and checked on the other).

That holds on the deck every sector route is for: a mast listed before its
radials, so the hub's reference end is the axial mast and its tents run
mast -> radial i, which the rotation permutes.

**A hub listed from a radial** (momwire#1251's remaining case): radials
listed before the mast make the reference end a sector wire, whose
through-currents no rotation permutes. When the hub has an axial member (a
wire every element fixes, unflipped), the route solves in the same tents
re-referenced to it (`Hubs`): the hub's ends with the axial end swapped
into first place, its wings rebuilt by `RazorSolver._junction_wings`. That
is a change of basis on the hub's K-1 dofs and nothing else -- the same
function space, the deck's own convention restored for every readout.
Writing h_e for a unit current leaving the node along end e, the deck's
tents are t_j = h_j - h_0 (slot j-1 for end j >= 1) and the
route's u_j = h_j - h_a, with u_0 = h_0 - h_a landing in end a's slot. So
x = C y with C the identity except end a's slot, which reads
x_a = -(sum of every hub slot of y); C is an involution. The route's rows
are tested by the u's, and the testing paths are additive along their
wings, so they ARE the t's rows recombined: Z_u = C^T Z_t C, B_u = C^T B_t.
The route never fills the u's: it fills the deck's own rows (its sector's,
plus the old reference wire, whose tent t_a every hub row needs) and
recombines them (`Hubs.route_rows`). So the crossing table, which serves
the deck's tents and refuses any other spelling, serves the route too, and
the route's matrix is the dense one's rows to round-off. `Hubs.geom`, the
u's spelled as wings, is what the reading checks the symmetry against.
A hub with no axial member has no end every element fixes: the route
declines it, naming why. Re-spelling that hub symmetrically is momwire#1251's open
decision ((a) / (b) / (c)), not this route's.

**An apex** (momwire#1251's two-end case): an inverted V whose top is on
the axis with nothing else there is a junction of two ends, neither axial,
and one tent t = h_1 - h_0. The half-turn swaps the arms, so R t = -t: an
orbit of ONE dof with character -1, which lives only in the harmonic where
the half-turn acts as -1 (harmonic 1 of C2). No rotation of order other
than 2 carries a two-end junction onto itself, and the route says so for
any other N (`_cyclic_apex`). The harmonic reading has no slot for a
fixed dof with a sign, so the rotation reads a deck that has an apex as
the cyclic group C_N (`_cyclic_group`) on `_mirror_symmetry`'s signed tent
action, whose projectors P = (1/|G|) sum_g conj(chi(g)) R(g) carry the sign
like any other: the apex's P_chi e_t is e_t for the irrep with
chi(half-turn) = -1 and zero in every other. The mirror group reads it as it
stands (under C2v the mirror holding the V keeps t, the one across it
reverses it). Either way the apex's own row is the only row its orbit
has, and that row's testing path runs along both arms, so the fill adds the
arm outside the representatives (`_apex_tents`). A deck with no
apex never meets the cyclic group: its reading is the one it always had.

**The fill.** One `_compute_Z_operator(rows=, compact=True)`, the restricted
fill razor has served since momwire#1337 phase 2: every held row the dense
fill's row bit for bit. A crossing deck's cross terms come from the crossing
table on the restricted rows (`_crossing_cheb_terms`, momwire#2323).

**The solves** are `_rotational_symmetry`'s and `_mirror_symmetry`'s, with no
constraint rows: razor's junction conditions are in its tents, as the
point-matched sinusoidal solver's are in its basis (momwire#1912).
"""

from __future__ import annotations

import time

import numpy as np

from . import _fill_report, _lapack, _mirror_symmetry
from . import _rotational_symmetry as RS

# The route's runs, per reading, for the tests' adversarial checks, and the
# hubs it re-referenced to their axial member (`Hubs`), counted per solve.
RUNS = {"harmonic": 0, "mirror": 0, "hubs": 0, "apex": 0}

_HUB_SENTENCE = (
    "razor2p's tents are not carried onto tents by the deck's symmetry: {what}. "
    "A junction's through-currents run from one of its ends, and the route "
    "spells a hub's from its axial wire (the mast); a hub with no axial "
    "member has no end the rotation fixes (momwire#1251)."
)


def _refuse(what):
    return RS.RotationalSymmetryRefused(
        "rotational symmetry: " + _HUB_SENTENCE.format(what=what)
    )


def _tent_index(geom):
    """`{(seg a, seg b): tent}` over every tent's wing pair."""
    ws = np.asarray(geom["wing_seg"], dtype=np.int64)
    return {(int(a), int(b)): m for m, (a, b) in enumerate(ws)}


def _seg_map(geom, wire_perm, wire_flip, wires):
    """`(seg_img, seg_flip)` over the segments of `wires`: each segment's
    image under the element carrying wire w onto `wire_perm[w]`, taken
    backwards when `wire_flip[w]`; -1 off `wires`."""
    off = np.asarray(geom["seg_offsets"], dtype=np.int64)
    n_seg = int(geom["n_segs_total"])
    img = np.full(n_seg, -1, dtype=np.int64)
    flip = np.zeros(n_seg, dtype=bool)
    for w in wires:
        u = int(wire_perm[w])
        n_w, n_u = int(off[w + 1] - off[w]), int(off[u + 1] - off[u])
        if n_w != n_u:
            raise _refuse(f"wire {w} has {n_w} segments and its image {u} {n_u}")
        local = np.arange(n_w, dtype=np.int64)
        img[off[w] : off[w + 1]] = off[u] + (local[::-1] if wire_flip[w] else local)
        flip[off[w] : off[w + 1]] = bool(wire_flip[w])
    return img, flip


def _tent_images(geom, index, tents, seg_img, seg_flip):
    """`(perm, sign)` of `tents` under one element (its segment map)."""
    ws = np.asarray(geom["wing_seg"], dtype=np.int64)
    sig = np.asarray(geom["wing_sigma"], dtype=np.float64)
    perm = np.empty(len(tents), dtype=np.int64)
    sign = np.empty(len(tents), dtype=np.float64)
    for i, m in enumerate(tents):
        a, b = int(ws[m, 0]), int(ws[m, 1])
        ia, ib = int(seg_img[a]), int(seg_img[b])
        if ia < 0 or ib < 0:
            raise _refuse(f"tent {m} has a wing on a wire the element does not map")
        hit = index.get((ia, ib))
        order = (0, 1)
        if hit is None:
            hit = index.get((ib, ia))
            order = (1, 0)
        if hit is None:
            raise _refuse(f"tent {m}'s image (segments {ia}, {ib}) is no tent")
        # Wing k of m lands on wing order[k] of its image: the current there
        # is sigma * t, and the element carries t onto -t where it flips.
        s = [
            sig[m, k] * (-1.0 if seg_flip[(a, b)[k]] else 1.0) * sig[hit, order[k]]
            for k in (0, 1)
        ]
        if s[0] != s[1] or abs(s[0]) != 1.0:
            raise _refuse(f"tent {m}'s two wings disagree on its image's sign")
        perm[i] = hit
        sign[i] = s[0]
    return perm, sign


def _wire_tents(geom, wires):
    """The tents whose two wings both lie on `wires`."""
    off = np.asarray(geom["seg_offsets"], dtype=np.int64)
    on = np.zeros(int(geom["n_segs_total"]), dtype=bool)
    for w in wires:
        on[off[w] : off[w + 1]] = True
    ws = np.asarray(geom["wing_seg"], dtype=np.int64)
    return np.flatnonzero(on[ws].all(axis=1)).astype(np.int64)


def _seg_rows(geom, wires):
    off = np.asarray(geom["seg_offsets"], dtype=np.int64)
    return np.sort(
        np.concatenate([np.arange(off[w], off[w + 1], dtype=np.int64) for w in wires])
    )


class Hubs:
    """The route's tents: the deck's, with every free junction whose first
    end is not axial but which has an axial end re-referenced to its first
    axial end (the module docstring's algebra). `geom` is the route's
    geometry -- the deck's own dict, the very object, when no hub moves --
    and `hubs` each moved junction's `(bases, slot)`, `slot` the position in
    `bases` that now holds the tent into the deck's old reference end."""

    def __init__(self, solver, smap, geom):
        fixed = {int(w) for w in smap.axial}
        hubs, moved, ref = [], [], set()
        for j, jn in enumerate(geom["junctions"]):
            ends = list(jn["ends"])
            if jn["grounded"] or len(ends) < 2 or int(ends[0][0]) in fixed:
                continue
            p = next((i for i, (w, _k) in enumerate(ends) if int(w) in fixed), None)
            if p is None:
                continue
            ends[0], ends[p] = ends[p], ends[0]
            moved.append((j, dict(jn, ends=ends)))
            ref.add(int(ends[p][0]))
            hubs.append((np.asarray(jn["bases"], dtype=np.int64), p - 1))
        self.hubs = hubs
        self.ref_wires = tuple(sorted(ref))
        if not hubs:
            self.geom = geom
            return
        ws = np.array(geom["wing_seg"], copy=True)
        wr = np.array(geom["wing_rise"], copy=True)
        wg = np.array(geom["wing_sigma"], copy=True)
        junctions = list(geom["junctions"])
        off = geom["seg_offsets"]
        for j, jn in moved:
            wings = list(solver._junction_wings(off, jn))
            for m, (sa, ra, ga, sb, rb, gb) in zip(jn["bases"], wings, strict=True):
                ws[m] = (sa, sb)
                wr[m] = (ra, rb)
                wg[m] = (ga, gb)
            junctions[j] = jn
        self.geom = dict(
            geom, wing_seg=ws, wing_rise=wr, wing_sigma=wg, junctions=junctions
        )

    def to_route(self, B):
        """C^T B: the deck's tents' right-hand sides tested by the route's."""
        if not self.hubs:
            return B
        B = np.array(B, copy=True)
        for bases, s in self.hubs:
            b_a = B[bases[s]].copy()
            B[bases] -= b_a
            B[bases[s]] = -b_a
        return B

    def fill_rows(self, geom, seg_rows):
        """The observer segments the deck's fill holds for the route: the
        route's own, plus each moved hub's old reference wire, whose tent
        into the axial end every route row of the hub is recombined from."""
        if not self.hubs:
            return seg_rows
        return np.union1d(seg_rows, _seg_rows(geom, self.ref_wires))

    def route_rows(self, Z, held, want):
        """`(C^T Z C)[want]` from the deck's row-compact fill `(Z, held)`:
        the route's rows (tents `want`, sorted) recombined from the deck's,
        the columns re-referenced. Rows of the deck's own fill, so every
        table and every restricted serve is the one the deck's tents get."""
        n = Z.shape[1]
        row_of = np.full(n, -1, dtype=np.int64)
        row_of[held] = np.arange(held.size, dtype=np.int64)
        src = row_of[want]
        if np.any(src < 0):
            raise AssertionError("the deck's fill lacks a row the route recombines")
        order = "F" if Z.flags.f_contiguous and not Z.flags.c_contiguous else "C"
        out = np.empty((want.size, n), dtype=Z.dtype, order=order)
        out[...] = Z[src]
        for bases, s in self.hubs:
            ra = int(row_of[bases[s]])
            if ra < 0:
                raise AssertionError("the deck's fill lacks a hub's reference row")
            for m in bases:
                i = int(np.searchsorted(want, m))
                if i == want.size or want[i] != m:
                    continue
                if m == bases[s]:
                    out[i] = -Z[ra]
                else:
                    out[i] -= Z[ra]
        # every hub's rows first: they read Z's columns, which the column
        # pass below re-references
        for bases, s in self.hubs:
            c_a = out[:, bases[s]].copy()
            out[:, bases] -= c_a[:, None]
            out[:, bases[s]] = -c_a
        return out

    def to_deck(self, Y):
        """C Y: the route's coefficients as the deck's own tents."""
        if not self.hubs:
            return Y
        X = np.array(Y, copy=True)
        for bases, s in self.hubs:
            X[bases[s]] = -Y[bases].sum(axis=0)
        return X


class Harmonic:
    """The harmonic reading's tent groups: `sectors[s][i]` the image of
    sector 0's tent i under the rotation onto sector s, `axial` the tents
    every rotation fixes, `D` the +-1 that turns the deck's tents into the
    rotated ones (None when every sign is +1), and `seg_rows` the observer
    segments the fill holds (sector 0's wires and the axial ones)."""

    def __init__(self, smap, geom):
        n = int(geom["n_basis_total"])
        index = _tent_index(geom)
        axial_w = tuple(int(w) for w in smap.axial)
        s0 = tuple(int(w) for w in smap.sectors[0])
        held = _wire_tents(geom, s0 + axial_w)
        axial = _wire_tents(geom, axial_w)
        base = np.setdiff1d(held, axial).astype(np.int64)
        rev = smap.reversed
        sectors, D = [], np.ones(n, dtype=np.float64)
        seen = np.zeros(n, dtype=np.int64)
        seen[axial] += 1
        for s in range(smap.n_sectors):
            wire_perm = {w: w for w in axial_w}
            wire_flip = {w: False for w in axial_w}
            for c, w in enumerate(s0):
                wire_perm[w] = int(smap.sectors[s][c])
                wire_flip[w] = bool(rev and rev[s][c]) != bool(rev and rev[0][c])
            img, flip = _seg_map(geom, wire_perm, wire_flip, s0 + axial_w)
            perm, sign = _tent_images(geom, index, base, img, flip)
            if s == 0 and not (np.array_equal(perm, base) and np.all(sign == 1.0)):
                raise _refuse("sector 0 is not its own image")
            sectors.append(perm)
            D[perm] = sign
            seen[perm] += 1
        for m in axial:
            a_img, a_sign = _tent_images(
                geom,
                index,
                [m],
                *_seg_map(
                    geom,
                    {w: w for w in axial_w},
                    {w: False for w in axial_w},
                    axial_w,
                ),
            )
            if a_img[0] != m or a_sign[0] != 1.0:
                raise _refuse(f"axial tent {m} is not fixed")
        if not np.all(seen == 1):
            bad = int(np.flatnonzero(seen != 1)[0])
            raise _refuse(
                f"tent {bad} is in no sector or in two (a junction between "
                "two sectors' wires)"
            )
        self.sectors = sectors
        self.axial = axial
        self.D = None if np.all(D == 1.0) else D
        self.seg_rows = _seg_rows(geom, s0 + axial_w)
        self.held = held
        self.n = n


class Mirror:
    """The mirror reading's signed tent permutation per group element
    (`_mirror_symmetry.DofAction`), the representatives' observer segments
    and the tents their rows hold."""

    def __init__(self, group, geom, axial=()):
        n = int(geom["n_basis_total"])
        index = _tent_index(geom)
        n_w = len(geom["seg_offsets"]) - 1
        everything = np.arange(n, dtype=np.int64)
        perm = np.empty((group.order, n), dtype=np.int64)
        sign = np.empty((group.order, n), dtype=np.float64)
        for i in range(group.order):
            img, flip = _seg_map(
                geom, group.wire_perm[i], group.wire_flip[i], range(n_w)
            )
            perm[i], sign[i] = _tent_images(geom, index, everything, img, flip)
            if np.unique(perm[i]).size != n:
                raise _refuse(f"group element {i} does not permute the tents")
        self.act = _mirror_symmetry.DofAction(perm, sign)
        reps = group.rep_wires()
        self.apex = _apex_tents(geom, self.act, reps, axial)
        reps = tuple(sorted({*reps, *(w for _m, ws in self.apex for w in ws)}))
        self.seg_rows = _seg_rows(geom, reps)
        self.held = _wire_tents(geom, reps)
        filled = np.zeros(n, dtype=bool)
        filled[self.held] = True
        self.filled = filled
        try:
            self.adapted = _mirror_symmetry.adapted_basis(group, self.act, filled)
        except AssertionError as exc:
            raise _refuse(str(exc)) from None
        self.n = n


def _apex_tents(geom, act, reps, axial):
    """`[(tent, wires)]`: the apexes the representatives' rows leave out,
    with the wires whose rows hold them. An apex is a two-end junction with
    no axial member whose one tent every element carries onto plus or minus
    itself (an inverted V's top on the axis: the half-turn swaps its arms,
    so its through-current maps onto MINUS itself). It is an orbit of one
    dof, so its own row is the only row the adapted basis can read for it,
    and that row needs both arms' segments: `wires` are its arms' wires
    outside `reps`. A junction of three or more ends with no axial member
    is no apex here (momwire#1251's open decision)."""
    fixed = {int(w) for w in axial}
    reps = {int(w) for w in reps}
    held = _wire_tents(geom, sorted(reps))
    out = []
    for jn in geom["junctions"]:
        if jn["grounded"] or len(jn["ends"]) != 2:
            continue
        wires = [int(w) for w, _k in jn["ends"]]
        if any(w in fixed for w in wires):
            continue
        m = int(jn["bases"][0])
        if m in held or not np.all(act.perm[:, m] == m):
            continue
        out.append((m, tuple(sorted({w for w in wires if w not in reps}))))
    return out


def _cyclic_apex(smap, geom):
    """Whether the rotation has an apex: a two-end junction with no axial
    member whose two ends are wires the half-turn swaps (an inverted V's top
    on the axis). Only a half-turn carries a two-end junction onto itself,
    so under N > 2 sectors a junction between two sectors' wires (a ring's
    corner) is no apex: the harmonic reading declines it as it always has."""
    pos = {}
    for t, sec in enumerate(smap.sectors):
        for c, w in enumerate(sec):
            pos[int(w)] = (t, c)
    n = smap.n_sectors
    found = False
    for jn in geom["junctions"]:
        if jn["grounded"] or len(jn["ends"]) != 2:
            continue
        a, b = (int(w) for w, _k in jn["ends"])
        if a not in pos or b not in pos:
            continue
        (sa, ca), (sb, cb) = pos[a], pos[b]
        if ca != cb or sa == sb:
            continue
        if n == 2:
            found = True
    return found


def _cyclic_group(smap, n_w):
    """The rotation as `_mirror_symmetry.MirrorGroup` C_N, no mirror: element
    k carries sector t's wire c onto sector t+k's (the harmonic reading's
    labelling), every axial wire onto itself. Its irreps are the N
    harmonics, and its signed tent action reads an apex's tent as an orbit
    of one with character -1 on the half-turn: harmonic 1 of C2 alone."""
    n = smap.n_sectors
    rev = smap.reversed
    pos = {}
    for t, sec in enumerate(smap.sectors):
        for c, w in enumerate(sec):
            pos[int(w)] = (t, c)
    perms, flips = [], []
    for k in range(n):
        p, f = list(range(n_w)), [False] * n_w
        for w, (t, c) in pos.items():
            u = (t + k) % n
            p[w] = int(smap.sectors[u][c])
            f[w] = bool(rev and rev[u][c]) != bool(rev and rev[t][c])
        perms.append(tuple(p))
        flips.append(tuple(f))
    return _mirror_symmetry.MirrorGroup(
        name=_mirror_symmetry.group_name(n, None),
        axis=tuple(smap.axis),
        n_rot=n,
        mirror=None,
        elements=tuple((k, 0) for k in range(n)),
        wire_perm=tuple(perms),
        wire_flip=tuple(flips),
        wire_rep=tuple(
            int(smap.sectors[0][pos[w][1]]) if w in pos else w for w in range(n_w)
        ),
        wire_elem=tuple(pos[w][0] if w in pos else 0 for w in range(n_w)),
    )


def _group_of(smap, geom):
    """The group the mirror reading solves on: the deck's mirror group, or
    for the rotation the cyclic group when (and only when) the deck has an
    apex (`_cyclic_apex`); None for the harmonic reading."""
    if smap.group is not None:
        return smap.group
    if _cyclic_apex(smap, geom):
        return _cyclic_group(smap, len(geom["seg_offsets"]) - 1)
    return None


def reading(solver, smap, geom):
    """The route's tent reading of `smap` on the deck's `geom`, its hubs
    re-referenced (`Hubs`): `Mirror` for a group, else `Harmonic`. Raises
    RotationalSymmetryRefused where the tents are not equivariant (the
    construction-time check reads it too)."""
    if smap.split is not None:
        # Unreachable through `resolve`, which offers razor2p only the
        # harmonic and mirror readings: a guard, not a refusal a deck meets.
        raise RS.RotationalSymmetryRefused(
            "rotational symmetry: sub-structure split: razor2p reads the "
            "rotation and the mirror group only; the split is bs2's "
            "(momwire#2238)."
        )
    geom = Hubs(solver, smap, geom).geom
    group = _group_of(smap, geom)
    if group is not None:
        return Mirror(group, geom, smap.axial)
    return Harmonic(smap, geom)


def _fill(solver, geom, r, hubs):
    """The route's one fill: `(Z, row_of)`, Z row-compact over `r.held`.
    `geom` is the deck's: a moved hub's rows are the deck's recombined
    (`Hubs.route_rows`), never a fill of the route's own tents."""
    seg_rows = hubs.fill_rows(geom, r.seg_rows)
    _fill_report.note_sector_rows(solver, seg_rows.size, geom["n_segs_total"])
    t0 = time.perf_counter()
    # The crossing table marks the route's own rows only where they are a
    # sector's (or the representatives'): by the symmetry they ask what the
    # whole deck's do (`RazorSolver._table_replay_kw`). A re-referenced hub's
    # old reference wire or an apex's outer arm is no sector row, so a deck
    # with either keeps the replay, exact by construction.
    sector_rows = not hubs.hubs and not getattr(r, "apex", None)
    if sector_rows:
        solver._table_replay = False
    try:
        Z, held = solver._compute_Z_operator(geom, rows=seg_rows, compact=True)
    finally:
        if sector_rows:
            del solver._table_replay
    if hubs.hubs:
        Z = hubs.route_rows(Z, held, r.held)
        held = r.held
    stats = getattr(solver, "rotational_symmetry_stats", None)
    if isinstance(stats, dict):
        stats["fill_s"] = time.perf_counter() - t0
    if not np.array_equal(held, r.held):
        raise AssertionError(
            "the compact fill holds a different row set than the route reads "
            f"({held.size} rows against {r.held.size})"
        )
    row_of = np.full(r.n, -1, dtype=np.int64)
    row_of[held] = np.arange(held.size, dtype=np.int64)
    return Z, row_of


def _setup(solver):
    """`(geom, hubs, r)`: the deck's geometry, its re-referenced hubs
    (`hubs.geom` the route's tents) and the reading of those tents."""
    geom = solver._build_geometry()
    solver._refuse_coincident_segments(geom)
    smap = solver._rotational_map
    hubs = Hubs(solver, smap, geom)
    RUNS["hubs"] += len(hubs.hubs)
    group = _group_of(smap, hubs.geom)
    if group is not None:
        if smap.group is not None:
            group, stats = _mirror_symmetry._begin(solver)
        else:
            stats = {"group": group.name, "order": group.order}
            solver.rotational_symmetry_stats = stats
        r = Mirror(group, hubs.geom, smap.axial)
        RUNS["apex"] += len(r.apex)
        if r.apex:
            stats["apex"] = len(r.apex)
        stats["fill_rows"] = int(r.held.size)
        stats["n"] = int(r.n)
        stats["irreps"] = _mirror_symmetry.irrep_sizes(r.adapted)
    else:
        r = Harmonic(smap, hubs.geom)
    return geom, hubs, r


def _solve_columns(solver, geom, hubs, r, B, invariant_only):
    """Y with (C^T Z C) Y = B, through the route: `B` (n, n_cols) tested by
    the route's tents (`Hubs.to_route`), Y in them; `geom` the deck's."""
    no_kcl = np.zeros((0, r.n), dtype=np.float64)
    if isinstance(r, Mirror):
        solver._checkpoint()  # before the representatives' fill
        Z, row_of = _fill(solver, geom, r, hubs)
        Zr = Z[row_of[r.adapted.reps]]
        del Z
        solver._checkpoint()  # before the irreps' solves
        stats = solver.rotational_symmetry_stats
        X = _mirror_symmetry.solve(r.adapted, r.act, Zr, B, no_kcl, stats, solver)
        RUNS["mirror"] += 1
        return X
    D = r.D
    Bt = B if D is None else D[:, None] * B
    if invariant_only:
        RS.check_drive(Bt[:, 0], no_kcl, r.sectors)
        harmonics = (0,)
    else:
        harmonics = RS.harmonics_needed(Bt, no_kcl, r.sectors)
    solver._checkpoint()  # after geometry and drive, before the one-sector fill
    Z, row_of = _fill(solver, geom, r, hubs)
    if D is not None:
        Z *= D[None, :]
    solver._checkpoint()  # before the harmonic solves
    if invariant_only:
        x = RS.solve(solver, Z, Bt[:, 0], no_kcl, r.sectors, r.axial, row_of=row_of)
        X = x[:, None]
    else:
        blocks = RS.harmonic_blocks(
            solver, Z, r.sectors, r.axial, harmonics, row_of=row_of
        )
        del Z
        X = RS.solve_ports(blocks, Bt, no_kcl, r.sectors, r.axial)
    if D is not None:
        X = D[:, None] * X
    RUNS["harmonic"] += 1
    return X


def compute_impedance(solver):
    """`RazorSolver.compute_impedance` on the route: `(z, coeffs)`."""
    from ._port_solution import port_impedances

    geom, hubs, r = _setup(solver)
    cols = solver._port_columns(geom)
    voltages = solver._port_voltages()
    rhs = (cols @ voltages).astype(np.complex128)
    B = hubs.to_route(rhs[:, None])
    coeffs = hubs.to_deck(_solve_columns(solver, geom, hubs, r, B, True))[:, 0]
    solver.Z_factors = None
    port_currents = cols.T @ coeffs
    z_per_port = port_impedances(voltages, port_currents)
    return (z_per_port[0] if cols.shape[1] == 1 else z_per_port), coeffs


def compute_port_solution(solver):
    """`(Y, X, geom)` for `RazorSolver.compute_port_solution` on the route."""
    geom, hubs, r = _setup(solver)
    cols = solver._port_columns(geom)
    B = hubs.to_route(cols.astype(np.complex128))
    X = hubs.to_deck(_solve_columns(solver, geom, hubs, r, B, False))
    return _lapack.matmul(cols.T, X), X, geom
