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
mast -> radial i, which the rotation permutes. A hub whose reference end is
itself a sector wire (radials listed before the mast, or a hub with no
axial member) spells its through-currents from one sector's wire, which no
rotation permutes; the route declines it, naming why. Re-spelling that hub
symmetrically is momwire#1251's open decision, not this route's.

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

# The route's runs, per reading, for the tests' adversarial checks.
RUNS = {"harmonic": 0, "mirror": 0}

_HUB_SENTENCE = (
    "razor2p's tents are not carried onto tents by the deck's symmetry: {what}. "
    "A junction's through-currents run from its first listed end, so a hub "
    "must list its axial wire (the mast) first for the rotation to permute "
    "them (momwire#1251)."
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

    def __init__(self, group, geom):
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


def reading(solver, smap, geom):
    """The route's tent reading of `smap` on `geom`: `Mirror` for a group,
    else `Harmonic`. Raises RotationalSymmetryRefused where the tents are not
    equivariant (the construction-time check reads it too)."""
    if smap.split is not None:
        # Unreachable through `resolve`, which offers razor2p only the
        # harmonic and mirror readings: a guard, not a refusal a deck meets.
        raise RS.RotationalSymmetryRefused(
            "rotational symmetry: sub-structure split: razor2p reads the "
            "rotation and the mirror group only; the split is bs2's "
            "(momwire#2238)."
        )
    if smap.group is not None:
        return Mirror(smap.group, geom)
    return Harmonic(smap, geom)


def _fill(solver, geom, r):
    """The route's one fill: `(Z, row_of)`, Z row-compact over `r.held`."""
    _fill_report.note_sector_rows(solver, r.seg_rows.size, geom["n_segs_total"])
    t0 = time.perf_counter()
    Z, held = solver._compute_Z_operator(geom, rows=r.seg_rows, compact=True)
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
    geom = solver._build_geometry()
    solver._refuse_coincident_segments(geom)
    smap = solver._rotational_map
    if smap.group is not None:
        group, stats = _mirror_symmetry._begin(solver)
        r = Mirror(group, geom)
        stats["fill_rows"] = int(r.held.size)
        stats["n"] = int(r.n)
        stats["irreps"] = _mirror_symmetry.irrep_sizes(r.adapted)
    else:
        r = Harmonic(smap, geom)
    return geom, r


def _solve_columns(solver, geom, r, B, invariant_only):
    """X with Z X = B, through the route: `B` (n, n_cols) in the deck's tents."""
    no_kcl = np.zeros((0, r.n), dtype=np.float64)
    if isinstance(r, Mirror):
        solver._checkpoint()  # before the representatives' fill
        Z, row_of = _fill(solver, geom, r)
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
    Z, row_of = _fill(solver, geom, r)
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

    geom, r = _setup(solver)
    cols = solver._port_columns(geom)
    voltages = solver._port_voltages()
    rhs = (cols @ voltages).astype(np.complex128)
    coeffs = _solve_columns(solver, geom, r, rhs[:, None], True)[:, 0]
    solver.Z_factors = None
    port_currents = cols.T @ coeffs
    z_per_port = port_impedances(voltages, port_currents)
    return (z_per_port[0] if cols.shape[1] == 1 else z_per_port), coeffs


def compute_port_solution(solver):
    """`(Y, X, geom)` for `RazorSolver.compute_port_solution` on the route."""
    geom, r = _setup(solver)
    cols = solver._port_columns(geom)
    X = _solve_columns(solver, geom, r, cols.astype(np.complex128), False)
    return _lapack.matmul(cols.T, X), X, geom
