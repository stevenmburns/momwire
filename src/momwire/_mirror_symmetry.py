"""Vertical mirror planes in the sector route (momwire#2238 step 1).

The harmonic route (`_rotational_symmetry`, momwire#1029 / #1897) reads a deck
as N copies of one sector under rotation about a vertical axis, and refuses a
wire that is not in an orbit of size N. Real verticals are often less
symmetric than that and still symmetric: a flat head in one vertical plane
over a radial field is C2v, not C_N. This module reads a deck's largest group
of rotations about a vertical axis and reflections in vertical planes through
it -- C_N, C_Nv, or C_s / C_2v -- and solves it in a symmetry-adapted basis,
one block per irreducible representation, solving only the irreps the
excitation touches (route A of momwire#2238).

THE ALGEBRA. Each group element g moves every basis function onto another
one, possibly with its sign flipped (a wire mapped onto a wire drawn the
other way, or onto itself reversed). As a matrix that is a signed
permutation R(g), and Z commutes with it. For an irrep rho with unitary
matrices D(g) of dimension d, the partner projectors

    P_lk = (d/|G|) sum_g conj(D_lk(g)) R(g)

split the dof space. Within one orbit of dofs (rep r), the vectors P_1k e_r,
k = 1..d, span partner 1 of rho's share of that orbit; orthonormalised they
are the columns of U_rho. An unknown that a mirror maps onto itself WITH a
sign flip (the middle basis of a wire crossing the mirror) cancels in every
irrep whose character is +1 on that mirror, which is how the fixed unknowns
are counted without any special case. Then

    Z_rho(a, b) = (d/|G|) sum_{l,m} conj(M_la) M_mb H_lm[o(a), o(b)],
    H_lm = sum_g conj(D_lm(g)) G_g,   G_g[o, o'] = s_g(r_o') Z(r_o, pi_g(r_o'))

so only the rows of one representative dof per orbit are ever filled. A 2-D
irrep's partner 2 (P_21 U_rho) has the same block, so it is factorised once
and solved twice. The KCL constraints are handled per irrep partner: when
their null space is G-invariant (checked), it splits along the irreps, and
each partner's Schur step sees the rows A U_rho, reduced to an orthonormal
row basis.

WHICH ROUTE A DECK TAKES is `MIRRORS`, a module switch, because the
existing tests pin refusals of decks this route would serve:

* "off" (the default): the mirror reading never runs, and every deck reads
  exactly as before -- the same maps, bytes and refusals.
* "fallback": tried only when the rotation reading cannot partition the
  deck's wires at all (a deck whose wires ARE N sectors but which fails a
  later condition keeps that refusal). The headed vertical of momwire#2238
  is served.
* "prefer": a deck with a mirror group goes through it even when the
  rotation reading serves it (a C_Nv radial screen then solves A1, half
  of the harmonic route's harmonic-0 block).

"fallback" by default changes six pinned refusals: each of those decks is
one element moved off a C_N deck that keeps a mirror, and the route would
solve it, correctly, at C_s. Which default to ship is Steve's call.

OVER A GROUND (momwire#2238 step 3). A horizontal ground is carried onto
itself by every rotation about a vertical axis and every reflection in a
vertical plane, wherever the axis stands, so each such element of the deck's
group is an element of the ground's, and Z (image, Sommerfeld remainder and,
on a buried deck, the cross-medium family) commutes with R(g) exactly as in
free space. Those are the only elements `find_group` ever tries: a deck
whose free-space symmetry is a horizontal or tilted mirror has none of them,
and the route declines it. The grounds served are `MIRROR_GROUNDS`; any
other name a solver gives its ground is refused by name. The fill is the
same row-compact call (`_compute_Z_operator(rows=..., compact=True)`), and
over a ground that call restricts every family to the representative wires'
rows: the direct and image windows, the remainder's observer set, and on a
buried deck both slices of the cross family out of one evaluation of its
tables. That evaluation is NOT reduced: its kernel tables are keyed on
distinct (rho, z, z') triples, and the rows of one fundamental domain
against every source meet every triple the whole matrix does, so on a buried
deck the route saves the assembly and the factor, not the tables
(`scratch/2238-ground/README.md`).
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import NamedTuple

import numpy as np

from . import _fill_report, _lapack

# "off", "fallback" or "prefer": see the module docstring (momwire#2238).
MIRRORS = "off"

# The grounds the mirror route serves: every ground the harmonic route
# serves (`_rotational_symmetry.AXISYMMETRIC_GROUNDS`), a buried deck
# included (its ground is "sommerfeld"). Every vertical mirror and every
# rotation about a vertical axis is a symmetry of each of them; step 3 of
# momwire#2238 certified the over-ground and buried fills against the dense
# solve (`scratch/2238-ground/`).
MIRROR_GROUNDS = ("free", "pec", "refl-coef", "sommerfeld")

# Solves taken through this route, by basis ("bs2", "sinusoidal"), so a
# gate can prove the mirror route ran rather than the harmonic or dense one.
RUNS: Counter = Counter()

# A right-hand side whose projection onto an irrep partner is at most this
# fraction of its largest entry is solved as zero there. The projections of
# an excitation onto an irrep it does not touch are exact zeros or roundoff
# (1e-16); every skipped one is recorded (`stats["left_out_max"]`).
DRIVE_TOL = 1e-12

# Singular values of an orbit's projected vectors at or under this are zero:
# a nonzero one is at least sqrt(1/|G|)-sized, a cancelled one roundoff.
_RANK_TOL = 1e-9


class MirrorGroup(NamedTuple):
    """A deck's group: rotations about a vertical axis through `axis` by
    2*pi*k/n_rot, and (when `mirror` is not None) the reflections in the
    vertical planes through it at `mirror + pi*k/n_rot`.

    `elements[i]` is (k, f), the element r^k s^f with r the rotation by
    2*pi/n_rot and s the reflection in the plane at angle `mirror`;
    `wire_perm[i][w]` is the wire element i carries wire w onto and
    `wire_flip[i][w]` whether that image runs the other way."""

    name: str
    axis: tuple[float, float]
    n_rot: int
    mirror: float | None
    elements: tuple[tuple[int, int], ...]
    wire_perm: tuple[tuple[int, ...], ...]
    wire_flip: tuple[tuple[bool, ...], ...]
    # Per wire: its orbit's representative (the lowest wire index), and an
    # element carrying that representative onto it.
    wire_rep: tuple[int, ...]
    wire_elem: tuple[int, ...]

    @property
    def order(self):
        return len(self.elements)

    def rep_wires(self):
        return tuple(sorted(set(self.wire_rep)))


def group_name(n_rot, mirror):
    if mirror is None:
        return f"C{n_rot}"
    return "Cs" if n_rot == 1 else f"C{n_rot}v"


def _xy_matrix(element, n_rot, mirror):
    """The 3x3 matrix of element (k, f): r^k s^f, s applied first."""
    k, f = element
    th = 2.0 * math.pi * k / n_rot
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if not f:
        return R
    c2, s2 = math.cos(2.0 * mirror), math.sin(2.0 * mirror)
    S = np.array([[c2, s2, 0.0], [s2, -c2, 0.0], [0.0, 0.0, 1.0]])
    return R @ S


# ---------------------------------------------------------------------------
# Reading the group
# ---------------------------------------------------------------------------


def _act(polylines, wires, centre, M, tol, index):
    """`(perm, flip)` arrays over every wire when `M` (about `centre`) maps
    the deck's wires onto themselves vertex for vertex, else None."""
    from ._rotational_symmetry import _image

    perm = np.empty(len(polylines), dtype=np.int64)
    flip = np.zeros(len(polylines), dtype=bool)
    taken = set()
    for w in wires:
        a = (polylines[w] - centre) @ M.T + centre
        found = _image(polylines, wires, index, a, tol, taken)
        if found is None:
            return None
        perm[w], flip[w] = found
        taken.add(int(perm[w]))
    return perm, flip


def _compose(a, b):
    """a after b, on (perm, flip) wire actions."""
    pa, fa = a
    pb, fb = b
    return pa[pb], fb ^ fa[pb]


def find_group(polylines, tol):
    """`MirrorGroup` of the largest group of vertical-axis rotations and
    vertical-plane reflections that maps the wires onto themselves within
    `tol`, or None when that group moves no wire and reverses none (nothing
    to save) or there is no off-axis vertex at all.

    Any such symmetry of a finite structure fixes the centroid of its
    vertices, so the axis is the vertical line through it. The vertex
    farthest from the axis has every image on its own ring at its own
    height, so the candidates are read off that ring: a rotation by 2*pi/n
    needs a ring vertex at that angle, and a mirror's plane bisects the
    reference vertex and its image."""
    from ._rotational_symmetry import _first_vertex_index

    polylines = [np.asarray(p, dtype=float) for p in polylines]
    pts = np.concatenate(polylines)
    c = pts[:, :2].mean(axis=0)
    axis = (float(c[0]), float(c[1]))
    rho = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    ip = int(np.argmax(rho))
    rp = float(rho[ip])
    if rp <= tol:
        return None
    zp = float(pts[ip, 2])
    ring = np.flatnonzero(
        (np.abs(rho - rp) <= 2 * tol) & (np.abs(pts[:, 2] - zp) <= 2 * tol)
    )
    phi = np.arctan2(pts[ring, 1] - c[1], pts[ring, 0] - c[0])
    php = math.atan2(pts[ip, 1] - c[1], pts[ip, 0] - c[0])
    wires = list(range(len(polylines)))
    index = _first_vertex_index(polylines, wires)
    centre = np.array([c[0], c[1], 0.0])
    ident = (np.arange(len(polylines), dtype=np.int64), np.zeros(len(polylines), bool))

    def wrap(x):
        return (x + math.pi) % (2 * math.pi) - math.pi

    n_rot, rot = 1, ident
    dphi = phi - php
    for n in range(len(ring), 1, -1):
        if not np.any(np.abs(wrap(dphi - 2 * math.pi / n)) * rp <= 2 * tol):
            continue
        act = _act(polylines, wires, centre, _xy_matrix((1, 0), n, None), tol, index)
        if act is not None:
            n_rot, rot = n, act
            break
    mirror, sig = None, None
    tried = []
    for q in phi:
        psi = (0.5 * (php + float(q))) % math.pi
        if any(abs(wrap(2 * (psi - t))) * rp <= 4 * tol for t in tried):
            continue
        tried.append(psi)
        act = _act(polylines, wires, centre, _xy_matrix((0, 1), 1, psi), tol, index)
        if act is not None:
            mirror, sig = psi, act
            break
    elements = [(k, 0) for k in range(n_rot)]
    if mirror is not None:
        elements += [(k, 1) for k in range(n_rot)]
    perms, flips = [], []
    rk = ident
    rot_powers = []
    for _k in range(n_rot):
        rot_powers.append(rk)
        rk = _compose(rot, rk)
    for k, f in elements:
        act = rot_powers[k] if not f else _compose(rot_powers[k], sig)
        perms.append(act[0])
        flips.append(act[1])
    moved = any(
        bool(np.any(p != ident[0]) or np.any(fl)) for p, fl in zip(perms, flips)
    )
    if not moved:
        return None
    n_w = len(polylines)
    wire_rep = [-1] * n_w
    wire_elem = [-1] * n_w
    for w in range(n_w):
        if wire_rep[w] != -1:
            continue
        orbit = {int(p[w]) for p in perms}
        rep = min(orbit)
        for u in orbit:
            wire_rep[u] = rep
        for i, p in enumerate(perms):
            u = int(p[rep])
            if wire_elem[u] == -1:
                wire_elem[u] = i
    return MirrorGroup(
        name=group_name(n_rot, mirror),
        axis=axis,
        n_rot=n_rot,
        mirror=mirror,
        elements=tuple(elements),
        wire_perm=tuple(tuple(int(x) for x in p) for p in perms),
        wire_flip=tuple(tuple(bool(x) for x in fl) for fl in flips),
        wire_rep=tuple(wire_rep),
        wire_elem=tuple(wire_elem),
    )


def _generators(group):
    """Indices of the elements r and s (the ones that generate the group)."""
    gens = []
    if group.n_rot > 1:
        gens.append(group.elements.index((1, 0)))
    if group.mirror is not None:
        gens.append(group.elements.index((0, 1)))
    return gens


def check_attributes(solver, group, polylines, tol):
    """momwire#1029's conditions 3 to 5 under the mirror group: every wire
    carries its image's mesh (read backwards for a reversed image), radius,
    conductivity, jacket and distributed load; junctions map onto
    junctions; lumped loads onto lumped loads. Raises the refusal naming the
    first that fails, or returns None."""
    from ._rotational_symmetry import _junction_of_end, _refuse, _wire_name

    labels = solver.wire_labels
    a_cond = solver._conductor_radius_per_wire
    per_wire_specs = (
        ("conductivity", solver.wire_conductivity),
        ("jacket radius", solver.insulation_radius),
        ("jacket eps_r", solver.insulation_eps_r),
        ("jacket loss tangent", solver.insulation_loss_tangent),
    )
    junction_ids = {
        frozenset((int(w), str(e)) for w, e in members): j
        for j, members in enumerate(solver.junctions)
    }
    of_end, _sizes = _junction_of_end(solver.junctions, len(polylines))
    other = {"start": "end", "end": "start"}
    for gi in _generators(group):
        perm, flip = group.wire_perm[gi], group.wire_flip[gi]
        for w in range(len(polylines)):
            u, back = perm[w], flip[w]
            which = f"{_wire_name(labels, w)} and its image {_wire_name(labels, u)}"
            npe_w = list(solver.n_per_edge_per_wire[w])
            if (npe_w[::-1] if back else npe_w) != list(solver.n_per_edge_per_wire[u]):
                raise _refuse(
                    f"under the deck's {group.name} group, {which} are meshed "
                    f"{list(solver.n_per_edge_per_wire[w])} and "
                    f"{list(solver.n_per_edge_per_wire[u])}. A wire and its "
                    f"mirror or rotated image must carry the same per-edge "
                    f"segment counts."
                )
            if float(a_cond[w]) != float(a_cond[u]):
                raise _refuse(
                    f"under the deck's {group.name} group, {which} have radii "
                    f"{1e3 * float(a_cond[w]):.3f} mm and "
                    f"{1e3 * float(a_cond[u]):.3f} mm. A wire and its image "
                    f"must carry the same radius, conductivity and jacket."
                )
            for name, arr in per_wire_specs:
                if arr is None:
                    continue
                x, y = float(arr[w]), float(arr[u])
                if not ((math.isnan(x) and math.isnan(y)) or x == y):
                    raise _refuse(
                        f"under the deck's {group.name} group, {which} differ "
                        f"in {name}. A wire and its image must carry the same "
                        f"radius, conductivity and jacket."
                    )
            if solver.distributed_rlc is not None and (
                solver.distributed_rlc[w] != solver.distributed_rlc[u]
            ):
                raise _refuse(
                    f"under the deck's {group.name} group, {which} carry "
                    f"different distributed loads. A load must map onto an "
                    f"identical load."
                )
            for end in ("start", "end"):
                end_u = other[end] if back else end
                if ((w, end) in of_end) != ((u, end_u) in of_end):
                    raise _refuse(
                        f"under the deck's {group.name} group, {which}: one "
                        f"is junctioned at that end and the other is not. A "
                        f"junction must map onto a junction."
                    )
        for j, members in enumerate(solver.junctions):
            image = frozenset(
                (
                    int(perm[int(w)]),
                    other[str(e)] if flip[int(w)] else str(e),
                )
                for w, e in members
            )
            if image not in junction_ids:
                raise _refuse(
                    f"under the deck's {group.name} group, junction {j} has no "
                    f"image among the deck's junctions. A junction must map "
                    f"onto a junction."
                )
        loads = list(getattr(solver, "lumped_loads", ()) or ())
        for w, arc, z in loads:
            w = int(w)
            u = perm[w]
            if arc is None:
                want = None
            elif flip[w]:
                want = _wire_length(polylines[w]) - float(arc)
            else:
                want = float(arc)
            if not any(
                int(w2) == u
                and complex(z2) == complex(z)
                and (
                    (a2 is None and want is None)
                    or (
                        a2 is not None
                        and want is not None
                        and abs(float(a2) - want) <= tol
                    )
                )
                for w2, a2, z2 in loads
            ):
                raise _refuse(
                    f"under the deck's {group.name} group, the lumped load {z} "
                    f"on {_wire_name(labels, w)} has no image. The loads break "
                    f"the symmetry: a load must map onto an identical load."
                )


def _wire_length(pl):
    return float(np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=1)))


def read(solver, tol_rel):
    """`SectorMap` with a `MirrorGroup`, or None when the deck has no group
    with a mirror or a rotation to use, or raises the refusal naming the
    first condition the group breaks. `solver` is a `_SectorInputs`.

    A ground the route does not know to be invariant under vertical mirrors
    and rotations (a name outside `MIRROR_GROUNDS`: a solver family's
    terrain or two-media ground) is refused by name before any group is
    read."""
    from ._rotational_symmetry import EXACT_REL, RotationalSymmetryRefused, _refuse

    polylines = [np.asarray(p, dtype=float) for p in solver.wires_polylines]
    extent = max(float(np.max(np.abs(p))) for p in polylines)
    kind = solver._rotational_ground_kind()
    if kind not in MIRROR_GROUNDS:
        raise _refuse(
            f"the mirror route: the deck is over a {kind!r} ground, which is "
            f"not known to be invariant under reflection in a vertical plane "
            f"and rotation about a vertical axis. Free space, PEC, a "
            f"reflection-coefficient ground and a Sommerfeld ground (a buried "
            f"deck included) are."
        )
    group = find_group(polylines, EXACT_REL * extent)
    if group is None:
        loose = find_group(polylines, tol_rel * extent) if tol_rel > EXACT_REL else None
        if loose is not None:
            raise _refuse(
                f"the deck is {loose.name}-symmetric only to {tol_rel:.0e} of its "
                f"extent, and the mirror route reads a deck exact to "
                f"{EXACT_REL:.0e}; it does not yet solve a symmetric "
                f"idealisation the way the rotation route does."
            )
        return None
    exact = _group_map(solver, group, polylines, EXACT_REL * extent, extent)
    if tol_rel <= EXACT_REL:
        return exact
    # momwire#2340, as `_rotational_symmetry._rotation_map`: a deck exact
    # at a SMALLER group than its own (256 radials at eight decimals read as
    # C4v) takes the group the loose bar finds when its order is a multiple
    # of the exact one's, solved as that group's symmetric idealisation.
    # A deck whose exact group is its whole group keeps the exact map, bit
    # for bit, and so does one whose larger group's model is refused.
    tol = tol_rel * extent
    loose = find_group(polylines, tol)
    if loose is None or loose.order <= group.order or loose.order % group.order:
        return exact
    try:
        return _idealised(
            solver, _group_map(solver, loose, polylines, tol, extent), polylines
        )
    except RotationalSymmetryRefused:
        return exact


def _group_map(solver, group, polylines, tol, extent):
    """The `SectorMap` of `group`, read at `tol`, once `check_attributes`
    holds."""
    from ._rotational_symmetry import SectorMap

    check_attributes(solver, group, polylines, tol)
    fixed = tuple(
        w
        for w in range(len(polylines))
        if all(p[w] == w and not f[w] for p, f in zip(group.wire_perm, group.wire_flip))
    )
    return SectorMap(
        axis=group.axis,
        n_sectors=group.order,
        sectors=(),
        axial=fixed,
        tol=tol,
        extent=extent,
        group=group,
    )


def _idealised(solver, smap, polylines):
    """`smap` with the deck's exactly `smap.group`-symmetric idealisation
    attached (momwire#2340), or the refusal of a model that is not the deck's
    own structure, by `_rotational_symmetry._idealised`'s three holds.

    The model is that of `_rotational_symmetry._idealised`, over the whole
    group: each orbit's representative is the MEAN of its |G| images carried
    back by their elements (a reversed image read backwards), and every
    member is the mean carried out again. The mean is invariant under the
    representative's stabiliser, so a wire the group maps onto itself (one
    in a mirror plane, a bar reversed by a mirror, a wire on the axis) lands
    in that plane or on the axis, whichever element wrote it."""
    from ._rotational_symmetry import _held_model

    group = smap.group
    centre = np.array([group.axis[0], group.axis[1], 0.0])
    mats = [_xy_matrix(e, group.n_rot, group.mirror) for e in group.elements]
    out = list(polylines)
    for r in group.rep_wires():
        acc = np.zeros_like(polylines[r])
        for M, perm, flip in zip(mats, group.wire_perm, group.wire_flip):
            pl = polylines[perm[r]]
            if flip[r]:
                pl = pl[::-1]
            # M is orthogonal: rows times M apply its inverse.
            acc += (pl - centre) @ M
        mean = acc / group.order
        for M, perm, flip in zip(mats, group.wire_perm, group.wire_flip):
            q = mean @ M.T + centre
            if flip[r]:
                q = q[::-1]
            out[perm[r]] = np.ascontiguousarray(q)
    worst, worst_w = _held_model(
        solver,
        polylines,
        out,
        smap.tol,
        smap.extent,
        f"the mean of its {group.order} images under {group.name}",
        f"Every wire must map onto a wire under each element of {group.name}.",
    )
    return smap._replace(
        symmetric=tuple(out), mismatch=(worst, worst_w), wire_labels=solver.wire_labels
    )


# ---------------------------------------------------------------------------
# Irreps
# ---------------------------------------------------------------------------


class Irrep(NamedTuple):
    name: str
    d: int
    D: np.ndarray  # (|G|, d, d), D[i] the matrix of group element i


def irreps(group):
    """The irreps of `group`, unitary, as matrices per element. C_n: the n
    characters exp(2 pi j m k / n). C_nv: A1, A2, (B1, B2 for even n), and
    E_m for 0 < m < n/2, real orthogonal."""
    n = group.n_rot
    els = group.elements

    def mats(Dr, Ds):
        Dr = np.asarray(Dr, dtype=np.complex128)
        Ds = np.asarray(Ds, dtype=np.complex128)
        out = []
        for k, f in els:
            m = np.linalg.matrix_power(Dr, k)
            out.append(m @ Ds if f else m)
        return np.array(out)

    out = []
    if group.mirror is None:
        for m in range(n):
            w = np.exp(2j * math.pi * m / n)
            out.append(Irrep(f"m{m}", 1, mats([[w]], [[1.0]])))
        return out
    out.append(Irrep("A1", 1, mats([[1.0]], [[1.0]])))
    out.append(Irrep("A2", 1, mats([[1.0]], [[-1.0]])))
    if n % 2 == 0:
        out.append(Irrep("B1", 1, mats([[-1.0]], [[1.0]])))
        out.append(Irrep("B2", 1, mats([[-1.0]], [[-1.0]])))
    for m in range(1, (n + 1) // 2):
        th = 2 * math.pi * m / n
        c, s = math.cos(th), math.sin(th)
        out.append(
            Irrep(f"E{m}", 2, mats([[c, -s], [s, c]], [[1.0, 0.0], [0.0, -1.0]]))
        )
    return out


# ---------------------------------------------------------------------------
# The dof action and the symmetry-adapted basis
# ---------------------------------------------------------------------------


class DofAction(NamedTuple):
    """Per group element, the signed permutation of the dofs:
    R(g) e_j = sign[g][j] e_{perm[g][j]}."""

    perm: np.ndarray  # (|G|, n) int64
    sign: np.ndarray  # (|G|, n) float64


def dof_action(group, wire_dofs, n):
    """The `DofAction` of `group` on the dofs, `wire_dofs[w]` being wire w's
    dofs in its own order (its run, `_rotational_symmetry.basis_runs` /
    `segment_runs`). A wire's image takes its dofs in order, or backwards
    with the sign flipped when the image runs the other way
    (`_rotational_symmetry.run_image`): the reading `dof_groups` /
    `dof_signs` already make for a reversed sector member, on a mesh
    condition 3 has held to the mirror's."""
    from ._rotational_symmetry import run_image

    seen = np.zeros(n, dtype=np.int64)
    for d in wire_dofs:
        seen[d] += 1
    if not np.all(seen == 1):
        raise AssertionError(
            "the mirror route needs every dof on exactly one wire "
            f"({int(np.sum(seen != 1))} are not)"
        )
    G = group.order
    perm = np.empty((G, n), dtype=np.int64)
    sign = np.empty((G, n), dtype=np.float64)

    def mismatch(w, u, n_w, n_u):
        return AssertionError(f"wire {w} has {n_w} dofs and its image {u} {n_u}")

    every = range(len(wire_dofs))
    for i in range(G):
        # every dof is on exactly one wire (`seen`), so the image covers all n
        perm[i], back = run_image(
            wire_dofs, group.wire_perm[i], group.wire_flip[i], every, n, mismatch
        )
        sign[i] = np.where(back, -1.0, 1.0)
    return DofAction(perm, sign)


class Adapted(NamedTuple):
    """The symmetry-adapted basis on one deck's dofs."""

    reps: np.ndarray  # (n_orb,) the representative dof of each orbit
    irreps: list
    # Per irrep: (orbit of each column, M (d, n_cols), U1, U2 or None), the U
    # sparse n x n_cols with orthonormal columns.
    parts: list


def adapted_basis(group, act, filled):
    """`Adapted` for `act`, each orbit's representative taken among the
    `filled` dofs (a bool mask: the rows the fill computes)."""
    import scipy.sparse as sp

    G, n = act.perm.shape
    big = np.int64(n)
    key = np.where(filled[act.perm], act.perm, big)
    rep_of = key.min(axis=0)
    if np.any(rep_of == big):
        raise AssertionError("an orbit of dofs has no member among the filled rows")
    reps = np.unique(rep_of)
    n_orb = reps.size
    # members of each orbit: the images of its rep, sorted and unique
    images = act.perm[:, reps].T  # (n_orb, G)
    signs = act.sign[:, reps].T
    members = [np.unique(images[o]) for o in range(n_orb)]
    sizes = np.array([m.size for m in members])
    irr = irreps(group)
    parts = []
    for ir in irr:
        d = ir.d
        coef = (d / G) * np.conj(ir.D)  # (G, d, d): coef[g, l, k] for P_lk
        col_orbit, col_M, rows1, cols1, vals1, vals2 = [], [], [], [], [], []
        n_cols = 0
        for size in np.unique(sizes):
            obs = np.flatnonzero(sizes == size)
            mem = np.stack([members[o] for o in obs])  # (c, size)
            loc = np.stack(
                [np.searchsorted(members[o], images[o]) for o in obs]
            )  # (c, G)
            sg = signs[obs]  # (c, G)
            c = obs.size
            V = np.zeros((c, size, d, d), dtype=np.complex128)  # [.., i, l, k]
            for g in range(G):
                np.add.at(
                    V,
                    (np.arange(c), loc[:, g]),
                    sg[:, g, None, None] * coef[g][None, :, :],
                )
            V1 = V[:, :, 0, :]  # partner 1: P_1k e_r
            U, s, Wh = np.linalg.svd(V1, full_matrices=False)
            for i, o in enumerate(obs):
                k = int(np.sum(s[i] > _RANK_TOL))
                if k == 0:
                    continue
                M = Wh[i].conj().T[:, :k] / s[i][:k]  # (d, k)
                u1 = U[i][:, :k]
                for j in range(k):
                    col_orbit.append(int(o))
                    col_M.append(M[:, j])
                    rows1.append(mem[i])
                    cols1.append(np.full(size, n_cols, dtype=np.int64))
                    vals1.append(u1[:, j])
                    if d == 2:
                        vals2.append(V[i, :, 1, :] @ M[:, j])
                    n_cols += 1
        if n_cols == 0:
            parts.append((np.zeros(0, np.int64), np.zeros((d, 0)), None, None))
            continue
        r = np.concatenate(rows1)
        cidx = np.concatenate(cols1)
        U1 = sp.csc_matrix((np.concatenate(vals1), (r, cidx)), shape=(n, n_cols))
        U2 = None
        if d == 2:
            U2 = sp.csc_matrix((np.concatenate(vals2), (r, cidx)), shape=(n, n_cols))
        parts.append((np.asarray(col_orbit, np.int64), np.array(col_M).T, U1, U2))
    return Adapted(reps, irr, parts)


def partners(adapted, i):
    """The (partner index, U) pairs of irrep i that carry any column."""
    col_orbit, _M, U1, U2 = adapted.parts[i]
    if U1 is None:
        return []
    out = [(0, U1)]
    if U2 is not None:
        out.append((1, U2))
    return out


# ---------------------------------------------------------------------------
# Constraints, blocks, solve
# ---------------------------------------------------------------------------


def _row_key(idx, vals):
    order = np.argsort(idx)
    idx, vals = idx[order], vals[order]
    if vals.size and vals[0] < 0:
        vals = -vals
    return idx.tobytes() + vals.tobytes()


def check_constraints(A, act, group):
    """Refuse when the constraint rows' null space is not carried onto
    itself by every group element: then the irreps do not decouple. Rows are
    matched exactly up to sign first (a KCL row is a +-1 pattern); a rank
    test settles anything that does not match that way."""
    from ._rotational_symmetry import RotationalSymmetryRefused, _WAY_OUT

    if A.shape[0] == 0:
        return
    A = np.asarray(A)
    keys = set()
    rows = []
    for r in range(A.shape[0]):
        nz = np.flatnonzero(A[r])
        rows.append(nz)
        keys.add(_row_key(nz, A[r, nz].astype(np.float64)))
    for g in range(act.perm.shape[0]):
        p, s = act.perm[g], act.sign[g]
        inv = np.empty_like(p)
        inv[p] = np.arange(p.size)
        ok = True
        for r, nz in enumerate(rows):
            # (A R(g))[r, j] = s[j] A[r, p[j]]: nonzero where p[j] in nz
            j = inv[nz]
            vals = s[j] * A[r, nz].astype(np.float64)
            if _row_key(j, vals) not in keys:
                ok = False
                break
        if ok:
            continue
        AR = A[:, p] * s[None, :]
        rank = np.linalg.matrix_rank(A)
        if np.linalg.matrix_rank(np.vstack([A, AR])) != rank:
            raise RotationalSymmetryRefused(
                f"rotational symmetry: the junction constraints do not map onto "
                f"themselves under the deck's {group.name} group (a junction "
                f"port or a node gap breaks it), so its irreps do not "
                f"decouple. {_WAY_OUT}"
            )


def _reduced_rows(C, scale):
    """An orthonormal basis of the row space of C (rows x k), as rows.

    The rank is read against `scale`, the constraint matrix's own largest
    entry, never against C's: an irrep the constraints do not reach has a C
    of pure roundoff (1e-17), and a bar relative to C itself would keep
    those rows as constraints."""
    if C.shape[0] == 0 or C.shape[1] == 0:
        return np.zeros((0, C.shape[1]), dtype=np.complex128)
    _u, s, vh = np.linalg.svd(C, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * scale))
    return vh[:rank]


def irreps_touched(adapted, rhs):
    """`(needed, left_out_max)`: per irrep, the list of (partner, U, b) it
    must solve, b = U^H rhs, and the largest projection of `rhs` onto an
    irrep partner left out, relative to `rhs`'s largest entry."""
    scale = max(float(np.max(np.abs(rhs))) if rhs.size else 0.0, 1e-300)
    needed = {}
    left = 0.0
    for i in range(len(adapted.irreps)):
        for p, U in partners(adapted, i):
            b = np.asarray(U.conj().T @ rhs)
            frac = float(np.max(np.abs(b))) / scale if b.size else 0.0
            if frac <= DRIVE_TOL:
                left = max(left, frac)
                continue
            needed.setdefault(i, []).append((p, U, b))
    return needed, left


def assemble_blocks(adapted, act, Zr, which):
    """`{i: Z_rho}` for every irrep index in `which`, from `Zr`, the
    representatives' rows against every source (n_orb x n)."""
    G = act.perm.shape[0]
    reps = adapted.reps
    n_orb = reps.size
    keys = []
    for i in which:
        d = adapted.irreps[i].d
        for l in range(d):
            for m in range(d):
                keys.append((i, l, m))
    if not keys:
        return {}
    W = np.empty((len(keys), G), dtype=np.complex128)
    for q, (i, l, m) in enumerate(keys):
        W[q] = np.conj(adapted.irreps[i].D[:, l, m])
    stack = np.empty((G, n_orb * n_orb), dtype=np.complex128)
    for g in range(G):
        cols = act.perm[g, reps]
        sg = act.sign[g, reps]
        stack[g] = (Zr[:, cols] * sg[None, :]).ravel()
    H = _lapack.matmul(W, stack)
    del stack
    Hd = {key: H[q].reshape(n_orb, n_orb) for q, key in enumerate(keys)}
    out = {}
    for i in which:
        d = adapted.irreps[i].d
        col_orbit, M, _U1, _U2 = adapted.parts[i]
        K = np.zeros((col_orbit.size, col_orbit.size), dtype=np.complex128, order="F")
        ix = np.ix_(col_orbit, col_orbit)
        for l in range(d):
            for m in range(d):
                K += np.conj(M[l])[:, None] * Hd[(i, l, m)][ix] * M[m][None, :]
        K *= d / G
        out[i] = K
    return out


def solve(adapted, act, Zr, rhs, A, stats, solver=None):
    """The constrained solve of Z x = rhs, A x = 0, irrep by irrep: x in the
    dense ordering (n x n_cols). `stats` gathers what ran."""
    from ._rotational_symmetry import _constrained

    rhs = np.asarray(rhs, dtype=np.complex128)
    needed, left = irreps_touched(adapted, rhs)
    t0 = time.perf_counter()
    blocks = assemble_blocks(adapted, act, Zr, sorted(needed))
    stats["assemble_s"] = time.perf_counter() - t0
    x = np.zeros_like(rhs)
    factor_s = 0.0
    sizes = {}
    for i in sorted(needed):
        K = blocks.pop(i)
        sizes[adapted.irreps[i].name] = int(K.shape[0])
        if solver is not None:
            _fill_report.note_sector_block(solver, K.shape[0])
        t0 = time.perf_counter()
        lu = _lapack.lu_factor_strict(K, overwrite_a=True)
        factor_s += time.perf_counter() - t0
        del K
        for _p, U, b in needed[i]:
            rows = (
                _reduced_rows(
                    np.asarray((U.T @ A.T).T, dtype=np.complex128),
                    float(np.max(np.abs(A))),
                )
                if A.shape[0]
                else np.zeros((0, U.shape[1]), np.complex128)
            )
            y = _constrained(lu, b, rows, np.conj(rows).T)
            x += np.asarray(U @ y)
    stats["factor_s"] = factor_s
    stats["blocks"] = sizes
    stats["solved"] = [adapted.irreps[i].name for i in sorted(needed)]
    stats["skipped"] = [
        adapted.irreps[i].name
        for i in range(len(adapted.irreps))
        if i not in needed and partners(adapted, i)
    ]
    stats["left_out_max"] = left
    return x


def irrep_sizes(adapted):
    """Partner-1 block size per irrep (every irrep, solved or not)."""
    return {
        ir.name: int(adapted.parts[i][0].size) for i, ir in enumerate(adapted.irreps)
    }


# ---------------------------------------------------------------------------
# The two families
# ---------------------------------------------------------------------------


def _begin(solver):
    group = solver._rotational_map.group
    stats = {"group": group.name, "order": group.order}
    solver.rotational_symmetry_stats = stats
    return group, stats


def _bs2_setup(solver):
    group, stats = _begin(solver)
    geom = solver._build_geometry()
    supp_seg, polys, kcl_A, wire_knots, wire_basis_global = (
        solver._build_basis_polynomials(geom)
    )
    n = supp_seg.shape[0]
    from ._rotational_symmetry import basis_runs

    wire_dofs = basis_runs(wire_basis_global)
    act = dof_action(group, wire_dofs, n)
    reps_w = group.rep_wires()
    filled = np.zeros(n, dtype=bool)
    for w in reps_w:
        filled[wire_dofs[w]] = True
    seg_off = geom["seg_offsets"]
    per_wire = geom["per_wire"]
    seg_rows = np.sort(
        np.concatenate(
            [np.arange(seg_off[w], seg_off[w] + per_wire[w]["n_total"]) for w in reps_w]
        )
    )
    return (
        group,
        stats,
        geom,
        supp_seg,
        polys,
        kcl_A,
        wire_knots,
        wire_basis_global,
        n,
        act,
        filled,
        seg_rows,
    )


def _bs2_fill(solver, geom, supp_seg, polys, seg_rows, filled, n, stats):
    _fill_report.note_sector_rows(solver, seg_rows.size, geom["n_segs_total"])
    t0 = time.perf_counter()
    Z, held = solver._compute_Z_operator(
        geom, supp_seg, polys, rows=seg_rows, compact=True
    )
    stats["fill_s"] = time.perf_counter() - t0
    want = np.flatnonzero(filled)
    if not np.array_equal(held, want):
        raise AssertionError(
            "the compact fill holds a different row set than the mirror route "
            f"reads ({held.size} rows against {want.size})"
        )
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[held] = np.arange(held.size, dtype=np.int64)
    stats["fill_rows"] = int(held.size)
    stats["n"] = int(n)
    return Z, row_of


def bs2_compute_impedance(solver):
    """`BSplineSolver.compute_impedance` on the mirror route."""
    (
        group,
        stats,
        geom,
        supp_seg,
        polys,
        kcl_A,
        wire_knots,
        wire_basis_global,
        n,
        act,
        filled,
        seg_rows,
    ) = _bs2_setup(solver)
    v, port_vectors, _vpf_T, all_voltages, kcl_con = solver._feed_drive_and_readout(
        geom, wire_knots, wire_basis_global, n, kcl_A
    )
    check_constraints(kcl_con, act, group)
    adapted = adapted_basis(group, act, filled)
    stats["irreps"] = irrep_sizes(adapted)
    solver._checkpoint()
    Z, row_of = _bs2_fill(solver, geom, supp_seg, polys, seg_rows, filled, n, stats)
    Zr = Z[row_of[adapted.reps]]
    del Z
    solver._checkpoint()
    x = solve(adapted, act, Zr, v[:, None], kcl_con, stats, solver)[:, 0]
    RUNS["bs2"] += 1
    return solver._per_feed_z(x, port_vectors, all_voltages), x


def bs2_compute_port_solution(solver):
    """`(Y, X, pieces)` for `compute_port_solution` on the mirror route."""
    (
        group,
        stats,
        geom,
        supp_seg,
        polys,
        kcl_A,
        wire_knots,
        wire_basis_global,
        n,
        act,
        filled,
        seg_rows,
    ) = _bs2_setup(solver)
    B, kcl_con = solver._port_columns(geom, wire_knots, wire_basis_global, n, kcl_A)
    check_constraints(kcl_con, act, group)
    adapted = adapted_basis(group, act, filled)
    stats["irreps"] = irrep_sizes(adapted)
    solver._checkpoint()
    Z, row_of = _bs2_fill(solver, geom, supp_seg, polys, seg_rows, filled, n, stats)
    Zr = Z[row_of[adapted.reps]]
    del Z
    solver._checkpoint()
    X = solve(adapted, act, Zr, B, kcl_con, stats, solver)
    RUNS["bs2"] += 1
    Y = _lapack.matmul(B.T, X)
    pieces = (geom, supp_seg, polys, wire_knots, wire_basis_global, n)
    return Y, X, pieces


def _sin_setup(solver):
    group, stats = _begin(solver)
    geom = solver._build_geometry()
    n = int(geom["n_segs"])
    from ._rotational_symmetry import segment_runs

    wire_dofs = segment_runs(geom["wire_first"], n)
    act = dof_action(group, wire_dofs, n)
    filled = np.zeros(n, dtype=bool)
    for w in group.rep_wires():
        filled[wire_dofs[w]] = True
    rows = np.flatnonzero(filled).astype(np.int64)
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[rows] = np.arange(rows.size, dtype=np.int64)
    stats["fill_rows"] = int(rows.size)
    stats["n"] = n
    adapted = adapted_basis(group, act, filled)
    stats["irreps"] = irrep_sizes(adapted)
    return stats, geom, n, act, rows, row_of, adapted


def sin_compute_impedance(solver):
    """`SinusoidalSolver.compute_impedance` on the mirror route: `(z, alpha)`."""
    stats, geom, n, act, rows, row_of, adapted = _sin_setup(solver)
    v, voltages = solver._feed_drive_vector(geom)
    solver._checkpoint()
    t0 = time.perf_counter()
    G, seg_view, _k = solver._rotational_fill(geom, rows)
    stats["fill_s"] = time.perf_counter() - t0
    Zr = G[row_of[adapted.reps]]
    del G
    solver._checkpoint()
    no_kcl = np.zeros((0, n), dtype=np.float64)
    alpha = solve(adapted, act, Zr, v[:, None], no_kcl, stats, solver)[:, 0]
    solver.Z_factors = None
    RUNS["sinusoidal"] += 1
    return solver._feed_impedances(alpha, geom, seg_view, voltages), alpha


def sin_compute_port_solution(solver):
    """`(Y, alphas, geom, seg_view, k)` for the sinusoidal port solution."""
    stats, geom, n, act, rows, row_of, adapted = _sin_setup(solver)
    feed_segs = geom["feed_segs"]
    B = np.zeros((n, len(feed_segs)), dtype=np.complex128)
    for j, fi in enumerate(feed_segs):
        B[fi, j] = -1.0 / geom["seg_h"][fi]
    solver._checkpoint()
    t0 = time.perf_counter()
    G, seg_view, k_solve = solver._rotational_fill(geom, rows)
    stats["fill_s"] = time.perf_counter() - t0
    Zr = G[row_of[adapted.reps]]
    del G
    solver._checkpoint()
    no_kcl = np.zeros((0, n), dtype=np.float64)
    alphas = solve(adapted, act, Zr, B, no_kcl, stats, solver)
    RUNS["sinusoidal"] += 1
    Y = np.zeros((len(feed_segs), len(feed_segs)), dtype=np.complex128)
    for j in range(len(feed_segs)):
        for i, fi in enumerate(feed_segs):
            Y[i, j] = solver._feed_segment_current(alphas[:, j], seg_view, fi)
    return Y, alphas, geom, seg_view, k_solve
