"""The sub-structure split in the sector route (momwire#2238 step 2).

The rotation reading (`_rotational_symmetry`) serves a deck only when ALL of
it is N copies of one sector plus wires on the axis. Many verticals are a
C_N radial field under something that is not: a flat head in one plane, a
counterpoise leg or feed line off to one side. This module splits such a
deck into R, its cheapest C_N-invariant sub-structure, and T, everything
else, and solves R by harmonic block factorisation and T through a Schur
complement (route B of momwire#2238).

THE ALGEBRA. Order the unknowns [R_0, ..., R_{N-1}, T], R_s being sector s
of R (`dof_groups`: position c of every sector is the same basis under the
rotation, `dof_signs` signing a member drawn backwards). In free space
Z(R_s, R_t) depends only on t - s, so Z_RR is block-circulant and one block
row C_d = Z(R_0, R_d) carries it:

    Z_RR = F^H diag(Lambda_h) F,   Lambda_h = sum_d C_d exp(+2 pi j h d / N)

with x_t = (1/sqrt N) sum_h exp(+2 pi j h t / N) x_hat_h, the convention of
`_rotational_symmetry.solve_ports`. T is not invariant, so every harmonic
couples to it, through

    W_h = (1/sqrt N) sum_t exp(+2 pi j h t / N) Z(T, R_t)        (p x m)
    A_h = Lambda_h^-1 Z_hat(R, T)_h                               (m x p)
    S   = Z_TT - sum_h W_h A_h

and a right-hand side (b_R, b_T) solves as u_h = Lambda_h^-1 b_hat_h,
x_T = S^-1 (b_T - sum_h W_h u_h), x_hat_h = u_h - A_h x_T. That is the
block elimination of [[Z_RR, Z_RT], [Z_TR, Z_TT]] with Z_RR^-1 applied
harmonic by harmonic; nothing in it is approximate.

THE FILL is one row-compact call: sector 0's rows of R and every row of T,
against every source -- C_d, Z_TR and Z_TT. Z(R_s, T) for s != 0 is never
filled. It is Z_TR transposed: the Galerkin operator is symmetric (reciprocity,
the testing and expansion functions being the same), and Z(R_0, T), which the
same fill does compute, measures what the transpose costs on every solve
(`stats["transpose_spread"]`). That is the one place this route reads Z
through an identity the dense fill does not use; the harmonic route already
reads Z(R_s, R_t) through the rotation in the same way. The one fill term
that is not reciprocal, bs2's bend correction (`bend_exact_kernel`,
momwire#2494), is added back to the transposed block from its own sparse
entries (`_transpose_skew`).

That identity holds only pair by pair. The fill regularises each OBSERVER
row with its own wire's conductor radius, and a jacket enters per observer
too, so Z(i, j) != Z(j, i) wherever wires i and j differ in either, and a
mast thicker than its radials makes Z(R, T) a different matrix from
Z(T, R)^T (momwire#2238: 1.2e-6 in Z_in at 1.5x, 1.4e-4 at 12.7x). The
reading therefore refuses, by name, a deck whose R and T do not carry one
radius and one jacket (`_check_reciprocal`); the harmonic and mirror routes
read every block through a rotation or a reflection, which carries each
wire's radius with it, and serve such a deck exactly.

CONSTRAINTS. The junction rows are applied by the multiplier step of
`_solve_with_kcl` on the split inverse: every harmonic is available, so a
row need not be rotation-invariant (an off-axis junction of T, a hub shared
by R and T).

WHICH DECKS reach it is `SUBSTRUCTURE`, a module switch, as step 1's
`MIRRORS` is, and for the same reason: the existing tests pin refusals of
decks this route would serve.

* "off" (the default): never read; every deck reads exactly as before.
* "fallback": read only when the rotation reading cannot partition the
  deck's wires (and, with `MIRRORS` on, when no mirror group serves it), so
  every deck the harmonic route serves keeps its map and its bits.
* "prefer": read first; a deck the harmonic route serves whole is then
  solved with T = its axial group, all harmonics, as a gate only.

OVER A GROUND AND BURIED (momwire#2238 step 3, `SPLIT_GROUNDS`). A
horizontal ground is carried onto itself by a rotation about ANY vertical
axis, so Z_RR stays block-circulant about R's own axis even where that is
not the deck's centroid, and the algebra above is unchanged. The fill is the
same row-compact call, which over a ground restricts every family to sector
0's and T's rows: the direct and image windows, the Sommerfeld remainder's
observer set, and on a buried deck both slices of the cross-medium family,
out of one evaluation of its tables. That evaluation is NOT reduced: its
kernel tables are keyed on distinct (rho, z, z') triples, and the rows of
one fundamental domain against every source meet every triple the whole
matrix does, so on a buried deck the route saves the assembly and the
factor, not the tables (`scratch/2238-ground/README.md`). The transpose read
stands on the ground operator's reciprocity, which the fills keep to the
bit: the image and remainder blocks are Galerkin-symmetric, and the cross
family is written as `Z -= t; Z -= t.T` from one block (`_below_interface`).
`stats["transpose_spread"]` measures it on every solve over a ground too.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import Counter
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from . import _fill_report, _kcl_nullspace, _lapack
from ._rotational_symmetry import RotationalSymmetryRefused

# "off", "fallback" or "prefer": see the module docstring (momwire#2238).
SUBSTRUCTURE = "off"

# The grounds the split serves: every ground the harmonic route serves
# (`_rotational_symmetry.AXISYMMETRIC_GROUNDS`), a buried deck included (its
# ground is "sommerfeld"). Step 3 of momwire#2238 certified the over-ground
# and buried fills against the dense solve (`scratch/2238-ground/`).
SPLIT_GROUNDS = ("free", "pec", "refl-coef", "sommerfeld")

# Solves taken through this route, by basis, so a gate can prove the split
# ran (and that a dense comparison did not).
RUNS: Counter = Counter()


class NoSubstructure(RotationalSymmetryRefused):
    """The split's refusal of a deck with no C_N sub-structure at all."""


class Split(NamedTuple):
    """What the reading chose, carried on `SectorMap.split`: the segment
    counts of R and T and the fill rows that choice costs, in segments
    (R / N + T, the quantity the choice minimises)."""

    r_segs: int
    t_segs: int
    fill_segs: int


def _NoR(exc):
    """`exc` as `NoSubstructure`: the deck has no R at all, which
    `_rotational_symmetry.select` reads as "the split has nothing to say"
    and leaves the refusal to another reading."""
    return NoSubstructure(str(exc))


def _refuse(sentence):
    from ._rotational_symmetry import _refuse as refuse

    return refuse(f"sub-structure split: {sentence}")


def _segs(inputs, w):
    return int(sum(int(x) for x in inputs.n_per_edge_per_wire[w]))


# ---------------------------------------------------------------------------
# Reading R and T
# ---------------------------------------------------------------------------


def _axes(inputs, polylines, tol):
    """Candidate axes: every vertical line a wire stands on, then every
    junction of three or more ends. A rotation axis of R passes through the
    centre of each of its orbits, which need not be the deck's centroid once
    T is asymmetric, so the centroid is not a candidate; a radial field
    meets its axis at a hub (a junction) or along a mast (a vertical wire)."""
    from ._rotational_symmetry import _junction_point

    out = []

    def add(xy):
        xy = (float(xy[0]), float(xy[1]))
        if all(math.hypot(xy[0] - a[0], xy[1] - a[1]) > tol for a in out):
            out.append(xy)

    for pl in polylines:
        xy = pl[:, :2]
        centre = xy.mean(axis=0)
        if float(np.max(np.linalg.norm(xy - centre, axis=1))) <= tol:
            add(centre)
    for j, members in enumerate(inputs.junctions):
        if len(members) >= 3:
            add(_junction_point(polylines, inputs.junctions, j)[:2])
    return out


def _candidate_ns(polylines, off, axis, tol):
    """The N worth trying about `axis`, largest first.

    Rotation about the axis keeps each vertex's distance from it and its
    height, so the N wires of one orbit share their farthest vertex's
    (rho, z): an orbit of size N needs a cluster of at least N wires on that
    pair (single linkage on the sorted rho, each cluster then split on z).
    Not a divisor of the cluster size: a cluster can also hold wires in no
    orbit at all (a radial moved 1 mm out of its own), which belong to T.
    Every N up to the largest cluster is verified by matching
    (`_orbits_under`), never trusted."""
    from ._rotational_symmetry import _rho

    keys = []
    for w in off:
        r = _rho(polylines[w], axis)
        i = int(np.argmax(r))
        keys.append((float(r[i]), float(polylines[w][i, 2])))
    order = sorted(range(len(off)), key=lambda i: keys[i])
    largest = 0

    def split_z(group):
        nonlocal largest
        zs = sorted(keys[i][1] for i in group)
        run = 1
        for a, b in zip(zs, zs[1:]):
            run = run + 1 if b - a <= 2 * tol else 1
            largest = max(largest, run)
        largest = max(largest, run)

    group = [order[0]] if order else []
    for a, b in zip(order, order[1:]):
        if keys[b][0] - keys[a][0] <= 2 * tol:
            group.append(b)
        else:
            split_z(group)
            group = [b]
    if group:
        split_z(group)
    return list(range(largest, 1, -1))


def _orbits_under(polylines, off, axis, n, tol, index, every_vertex, far):
    """`(sectors, reversed)` for the wires of `off` that lie in orbits of
    size exactly `n` under rotation by 2*pi/n about `axis`, or None when
    none do. `sectors[s][c]` is orbit c's s-th wire, `reversed` as
    `SectorMap.reversed`. A wire whose image is not a wire, or whose chain
    closes early (a wire the rotation maps onto itself or a smaller cycle),
    stays out: it belongs to T.

    `every_vertex` is a k-d tree over every vertex of `off`, `far` each
    wire's farthest vertex from the axis: a wire whose rotated far vertex
    lands on no vertex has no image, which one batched query settles before
    any wire is compared vertex for vertex."""
    from ._rotational_symmetry import _image, _rot

    R = _rot(2 * math.pi / n)
    centre = np.array([axis[0], axis[1], 0.0])
    near = every_vertex.query_ball_point((far - centre) @ R.T + centre, r=2.0 * tol)
    if sum(1 for hit in near if hit) < n:
        return None
    image, flip = {}, {}
    for w, hit in zip(off, near):
        if not hit:
            continue
        a = (polylines[w] - centre) @ R.T + centre
        found = _image(polylines, off, index, a, tol, set())
        if found is not None:
            image[w], flip[w] = found
    seen = set()
    cycles = []
    for w in sorted(image):
        if w in seen:
            continue
        cyc = [w]
        u = image[w]
        while u != w and u in image and u not in cyc and len(cyc) <= n:
            cyc.append(u)
            u = image[u]
        if u != w or len(cyc) != n or any(c in seen for c in cyc):
            continue
        seen.update(cyc)
        cycles.append(cyc)
    if not cycles:
        return None
    runs_back = {}
    for cyc in cycles:
        o = False
        for w in cyc:
            runs_back[w] = o
            o ^= flip[w]
    sectors = tuple(tuple(cyc[s] for cyc in cycles) for s in range(n))
    rev = tuple(tuple(runs_back[w] for w in sec) for sec in sectors)
    return sectors, (rev if any(any(r) for r in rev) else ())


def _best(inputs, polylines, tol):
    """`(axis, n, sectors, rev, fill_segs)` of the cheapest split, or None.

    "Largest" in momwire#2238's sense is read as the split whose fill is
    smallest: the route fills sector 0's rows of R and every row of T, so a
    reading costs R/N + T rows, in segments. That puts a radial field under
    a head in R at its own N: a coarser rotation that takes the head's arms
    in as well (C2 for a planar head) makes R larger and the fill larger
    too. A reading whose T outweighs its R (which `read` refuses) loses to
    any that does not; ties go to the larger N, then the earlier axis."""
    from scipy.spatial import cKDTree

    from ._rotational_symmetry import _first_vertex_index, _rho

    total = sum(_segs(inputs, w) for w in range(len(polylines)))
    best = None
    for axis in _axes(inputs, polylines, tol):
        off = [
            w for w, pl in enumerate(polylines) if float(np.max(_rho(pl, axis))) > tol
        ]
        if len(off) < 2:
            continue
        index = _first_vertex_index(polylines, off)
        every_vertex = cKDTree(np.concatenate([polylines[w] for w in off]))
        far = np.array(
            [polylines[w][int(np.argmax(_rho(polylines[w], axis)))] for w in off]
        )
        for n in _candidate_ns(polylines, off, axis, tol):
            found = _orbits_under(
                polylines, off, axis, n, tol, index, every_vertex, far
            )
            if found is None:
                continue
            sectors, rev = found
            r_segs = sum(_segs(inputs, w) for sec in sectors for w in sec)
            fill = r_segs // n + (total - r_segs)
            key = (total - r_segs > r_segs, fill, -n)
            if best is None or key < best[0]:
                best = (key, (axis, n, sectors, rev, fill))
    return None if best is None else best[1]


def _observer_spec(inputs, w):
    """What the fill reads off an OBSERVER row's own wire, beyond the
    geometry: its conductor radius (the a^2 regularisation, "Per-wire
    radius" in `bspline.py`) and its jacket. Two wires that differ in any of
    these give Z(i, j) != Z(j, i) for their pairs."""
    out = [("conductor radius", float(inputs._conductor_radius_per_wire[w]))]
    for name, arr in (
        ("jacket radius", inputs.insulation_radius),
        ("jacket eps_r", inputs.insulation_eps_r),
        ("jacket loss tangent", inputs.insulation_loss_tangent),
    ):
        x = None if arr is None else float(arr[w])
        out.append((name, None if x is None or math.isnan(x) else x))
    return tuple(out)


def _check_reciprocal(inputs, r_wires, t_wires):
    """Refuse a split whose Z(R, T) block is not Z(T, R) transposed.

    The split never fills Z(R_s, T) for s != 0: it reads Z(T, R_s)^T, which
    is the same matrix only when every pair across R and T is reciprocal.
    The fill regularises each observer row with its own wire's radius, and
    a jacket enters per observer too, so a pair of wires that differ in
    either is not (measured on invented decks, `scratch/2238-switch/`: a
    mast 1.5x the radials' radius moves Z_in 1.2e-6 through that read, a
    jacketed mast 2.2e-6, 12.7x 1.4e-4). A mesh or a conductivity difference
    keeps Z symmetric and is not refused here."""
    from ._rotational_symmetry import _wire_name

    if not t_wires:
        return
    r0 = r_wires[0]
    want = _observer_spec(inputs, r0)
    for w in (*r_wires, *t_wires):
        got = _observer_spec(inputs, w)
        if got == want:
            continue
        for (name, x), (_n, y) in zip(got, want):
            if x != y:
                break
        side = "T" if w in t_wires else "R"
        raise _refuse(
            f"{side}'s {_wire_name(inputs.wire_labels, w)} carries "
            f"{name} {_fmt(name, x)} against {_fmt(name, y)} on R's "
            f"{_wire_name(inputs.wire_labels, r0)}. The split reads Z(R, T) "
            f"as Z(T, R) transposed, and the fill regularises each row with "
            f"its own wire's radius and jacket, so it is only that matrix "
            f"when R and T carry one radius and one jacket."
        )


def _fmt(name, x):
    if x is None:
        return "none"
    if "radius" in name:
        return f"{1e3 * x:.6g} mm"
    return f"{x:.6g}"


def read(inputs, tol_rel):
    """The split's `SectorMap` (`split` set, `axial` = T's wires), or the
    refusal naming why the deck has none. `inputs` is a `_SectorInputs`."""
    from ._rotational_symmetry import (
        EXACT_REL,
        SectorMap,
        _check_mesh_and_material,
    )

    kind = inputs._rotational_ground_kind()
    if kind not in SPLIT_GROUNDS:
        raise _refuse(
            f"the deck is over a {kind!r} ground, which is not known to be "
            f"invariant under rotation about a vertical axis. Free space, "
            f"PEC, a reflection-coefficient ground and a Sommerfeld ground (a "
            f"buried deck included) are."
        )
    polylines = [np.asarray(p, dtype=float) for p in inputs.wires_polylines]
    extent = max(float(np.max(np.abs(p))) for p in polylines)
    tol = EXACT_REL * extent
    found = _best(inputs, polylines, tol)
    if found is None:
        if tol_rel > EXACT_REL and _best(inputs, polylines, tol_rel * extent):
            raise _refuse(
                f"the deck's rotated copies meet only to {tol_rel:.0e} of its "
                f"extent, and the split reads a deck exact to {EXACT_REL:.0e}; "
                f"it does not solve a symmetric idealisation the way the "
                f"rotation route does."
            )
        raise _NoR(
            _refuse(
                "no part of the deck is N >= 2 rotated copies of one sector "
                "about a vertical axis, so R would have fewer than 2 sectors."
            )
        )
    axis, n, sectors, rev, fill = found
    in_r = {w for sec in sectors for w in sec}
    t_wires = tuple(w for w in range(len(polylines)) if w not in in_r)
    r_segs = sum(_segs(inputs, w) for w in in_r)
    t_segs = sum(_segs(inputs, w) for w in t_wires)
    if t_segs > r_segs:
        raise _refuse(
            f"the rest of the deck (T, {t_segs} segments) is larger than its "
            f"{n}-fold sub-structure (R, {r_segs} segments); the split pays "
            f"only when R carries most of the unknowns."
        )
    _check_mesh_and_material(inputs, sectors, polylines, axis, tol, rev)
    _check_reciprocal(inputs, sorted(in_r), t_wires)
    return SectorMap(
        axis=axis,
        n_sectors=n,
        sectors=sectors,
        axial=t_wires,
        tol=tol,
        extent=extent,
        reversed=rev,
        wire_labels=inputs.wire_labels,
        split=Split(r_segs=r_segs, t_segs=t_segs, fill_segs=fill),
    )


# ---------------------------------------------------------------------------
# The solve
# ---------------------------------------------------------------------------


def _schur(z_tt, W, A):
    """S = Z_TT - sum_h W_h A_h. A seam so the negative control can drop the
    coupling term and show the agreement gate catches it."""
    N, p, m = W.shape
    flat_w = np.ascontiguousarray(np.transpose(W, (1, 0, 2))).reshape(p, N * m)
    return z_tt - _lapack.matmul(flat_w, A.reshape(N * m, p))


# With T at or under this many dofs, the whole factor and solve run on one
# BLAS thread (`_scope`): every product and factor is then small, and a
# threaded one costs its pool's wake-up (a getrf of 140 x 140: 60 ms threaded,
# 1 ms single) and leaves the workers spinning into the next fill, whose
# OpenMP threads they then slow (the second solve's fill measured 5x the
# first's on Skylake until this scope was added).
_SMALL_SCHUR = 512


def _scope(p):
    if p <= _SMALL_SCHUR:
        return _small()
    return contextlib.nullcontext()


def _small():
    """One BLAS thread for the N harmonic blocks: each is m x m with m a
    sector's dofs (tens), where a threaded getrf/getrs costs its pool's
    wake-up and not its arithmetic (measured: 64 factors of 45 x 45 took
    2 ms each on 8 threads)."""
    return threadpool_limits(limits=1, user_api="blas")


class Factored(NamedTuple):
    lams: list  # per harmonic, Lambda_h's LU
    W: np.ndarray  # (N, p, m)
    A: np.ndarray  # (N, m, p)
    s_lu: tuple | None  # S's LU, None when T is empty
    sectors: list
    tdofs: np.ndarray
    n: int


def _transpose_skew(entries, sectors, tdofs, n, D):
    """(N, m, p): what Z(R_t, T) has over Z(T, R_t)^T from a fill term that
    is not reciprocal, given as sparse ``(rows, cols, values)`` of the full
    matrix (unsigned; `D` signs them as the fill's columns are)."""
    rows, cols, vals = entries
    N = len(sectors)
    m = int(sectors[0].size)
    p = int(tdofs.size)
    sec = np.full(n, -1, dtype=np.int64)
    loc = np.zeros(n, dtype=np.int64)
    for t, dofs in enumerate(sectors):
        sec[dofs] = t
        loc[dofs] = np.arange(m)
    tloc = np.full(n, -1, dtype=np.int64)
    tloc[tdofs] = np.arange(p)
    if D is not None:
        vals = vals * D[rows] * D[cols]
    out = np.zeros((N, m, p), dtype=np.complex128)
    rt = (sec[rows] >= 0) & (tloc[cols] >= 0)
    np.add.at(out, (sec[rows[rt]], loc[rows[rt]], tloc[cols[rt]]), vals[rt])
    tr = (tloc[rows] >= 0) & (sec[cols] >= 0)
    np.add.at(out, (sec[cols[tr]], loc[cols[tr]], tloc[rows[tr]]), -vals[tr])
    return out


def factor(Zc, row_of, sectors, tdofs, stats, solver=None, skew=None):
    """`Factored` from the row-compact fill `Zc` (sector 0 of R and T
    against every source, columns already signed). `skew`: what Z(R_t, T)
    holds beyond Z(T, R_t)^T (`_transpose_skew`), or None."""
    N = len(sectors)
    m = int(sectors[0].size)
    p = int(tdofs.size)
    sq = math.sqrt(N)
    r0 = row_of[sectors[0]]
    rt = row_of[tdofs]
    t0 = time.perf_counter()
    C = np.empty((N, m, m), dtype=np.complex128)
    for d in range(N):
        C[d] = Zc[np.ix_(r0, sectors[d])]
    # Lambda_h = sum_d C_d exp(+2 pi j h d / N): numpy's inverse DFT, times N.
    lam = np.fft.ifft(C, axis=0) * N
    del C
    lus = []
    with _small():
        for h in range(N):
            if solver is not None:
                _fill_report.note_sector_block(solver, m)
            lus.append(_lapack.lu_factor_strict(np.asfortranarray(lam[h])))
    del lam
    stats["harmonic_factor_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Ztr = np.empty((N, p, m), dtype=np.complex128)
    for t in range(N):
        Ztr[t] = Zc[np.ix_(rt, sectors[t])]
    # Z(R_t, T) = Z(T, R_t)^T, read off the T rows (see the module
    # docstring); sector 0's own rows hold the directly filled block, whose
    # distance from the transpose is the price of that identity.
    direct = Zc[np.ix_(r0, tdofs)]
    scale = max(float(np.max(np.abs(direct))) if direct.size else 0.0, 1e-300)
    Zrt = np.transpose(Ztr, (0, 2, 1))
    if skew is not None:
        Zrt = Zrt + skew
    stats["transpose_spread"] = (
        float(np.max(np.abs(direct - Zrt[0]))) / scale if direct.size else 0.0
    )
    # Z_hat(R, T)_h = (1/sqrt N) sum_t exp(-2 pi j h t / N) Z(R_t, T)
    zrt_hat = np.fft.fft(Zrt, axis=0) / sq
    # W_h = (1/sqrt N) sum_t exp(+2 pi j h t / N) Z(T, R_t)
    W = np.fft.ifft(Ztr, axis=0) * sq
    del Ztr, Zrt
    A = np.empty((N, m, p), dtype=np.complex128)
    with _small():
        for h in range(N):
            A[h] = _lapack.lu_solve(lus[h], zrt_hat[h])
    del zrt_hat
    s_lu = None
    if p:
        S = _schur(Zc[np.ix_(rt, tdofs)], W, A)
        if solver is not None:
            _fill_report.note_sector_block(solver, p)
        s_lu = _lapack.lu_factor_strict(np.asfortranarray(S), overwrite_a=True)
    stats["schur_s"] = time.perf_counter() - t0
    stats["blocks"] = {"harmonic": m, "harmonics": N, "schur": p}
    return Factored(lus, W, A, s_lu, sectors, tdofs, N)


def apply_inverse(f, rhs):
    """Z^-1 rhs (rhs n x k, dense ordering, signed bases)."""
    N = f.n
    sq = math.sqrt(N)
    m = int(f.sectors[0].size)
    k = rhs.shape[1]
    b = np.empty((N, m, k), dtype=np.complex128)
    for t in range(N):
        b[t] = rhs[f.sectors[t]]
    bh = np.fft.fft(b, axis=0) / sq
    u = np.empty_like(bh)
    with _small():
        for h in range(N):
            u[h] = _lapack.lu_solve(f.lams[h], bh[h])
    out = np.empty((rhs.shape[0], k), dtype=np.complex128)
    if f.s_lu is not None:
        p = int(f.tdofs.size)
        flat_w = np.ascontiguousarray(np.transpose(f.W, (1, 0, 2)))
        bt = rhs[f.tdofs] - _lapack.matmul(
            flat_w.reshape(p, N * m), u.reshape(N * m, k)
        )
        xt = _lapack.lu_solve(f.s_lu, bt)
        u -= _lapack.matmul(f.A.reshape(N * m, p), xt).reshape(N, m, k)
        out[f.tdofs] = xt
    x = np.fft.ifft(u, axis=0) * sq
    for t in range(N):
        out[f.sectors[t]] = x[t]
    return out


def constrained_solve(f, rhs, kcl_A):
    """`_solve_with_kcl`'s multiplier step on the split inverse: Z x = rhs
    under kcl_A x = 0, for every column of rhs."""
    w = apply_inverse(f, rhs)
    if kcl_A.shape[0] == 0:
        return w
    X = apply_inverse(f, kcl_A.T.astype(np.complex128))
    return _kcl_nullspace.schur_step(w, X, kcl_A)


def _bs2_prepare(solver):
    from . import _rotational_symmetry as RS

    stats = {"n_sectors": solver._rotational_map.n_sectors}
    solver.rotational_symmetry_stats = stats
    geom = solver._build_geometry()
    supp_seg, polys, kcl_A, wire_knots, wbg = solver._build_basis_polynomials(geom)
    n = supp_seg.shape[0]
    sectors, tdofs = RS.dof_groups(solver, wbg, n)
    sizes = {int(s.size) for s in sectors}
    if len(sizes) != 1:
        raise AssertionError(f"the sectors of R carry {sorted(sizes)} dofs")
    D = RS.dof_signs(solver, wbg, n)
    stats["n"] = int(n)
    stats["m"] = int(sectors[0].size)
    stats["p"] = int(tdofs.size)
    return geom, supp_seg, polys, kcl_A, wire_knots, wbg, n, sectors, tdofs, D


def _bs2_factor(solver, geom, supp_seg, polys, sectors, tdofs, n, D, stats):
    from . import _rotational_symmetry as RS

    solver._checkpoint()
    t0 = time.perf_counter()
    Zc, row_of = RS.sector_fill(solver, geom, supp_seg, polys, sectors, tdofs, n)
    stats["fill_s"] = time.perf_counter() - t0
    stats["fill_rows"] = int(Zc.shape[0])
    if D is not None:
        Zc *= D[None, :]
    solver._checkpoint()
    # momwire#2494: the bend correction is not reciprocal, so the block read
    # by transpose gets its difference back.
    bend = solver._bend_exact_kernel_entries(geom, supp_seg, polys)
    skew = None if bend is None else _transpose_skew(bend, sectors, tdofs, n, D)
    with _scope(int(tdofs.size)):
        f = factor(Zc, row_of, sectors, tdofs, stats, solver, skew=skew)
    del Zc
    return f


def bs2_compute_impedance(solver):
    """`BSplineSolver.compute_impedance` on the split: `(z, coeffs)`."""
    geom, supp_seg, polys, kcl_A, wire_knots, wbg, n, sectors, tdofs, D = _bs2_prepare(
        solver
    )
    stats = solver.rotational_symmetry_stats
    v, port_vectors, _vpf_T, all_voltages, kcl_con = solver._feed_drive_and_readout(
        geom, wire_knots, wbg, n, kcl_A
    )
    if D is not None:
        v = D * v
        kcl_con = kcl_con * D[None, :]
    f = _bs2_factor(solver, geom, supp_seg, polys, sectors, tdofs, n, D, stats)
    t0 = time.perf_counter()
    with _scope(int(tdofs.size)):
        x = constrained_solve(f, v[:, None].astype(np.complex128), kcl_con)[:, 0]
    stats["solve_s"] = time.perf_counter() - t0
    if D is not None:
        x = D * x
    RUNS["bs2"] += 1
    return solver._per_feed_z(x, port_vectors, all_voltages), x


def bs2_compute_port_solution(solver):
    """`(Y, X, pieces)` for `compute_port_solution` on the split."""
    geom, supp_seg, polys, kcl_A, wire_knots, wbg, n, sectors, tdofs, D = _bs2_prepare(
        solver
    )
    stats = solver.rotational_symmetry_stats
    B, kcl_con = solver._port_columns(geom, wire_knots, wbg, n, kcl_A)
    Bt, kcl_t = (B, kcl_con) if D is None else (D[:, None] * B, kcl_con * D[None, :])
    f = _bs2_factor(solver, geom, supp_seg, polys, sectors, tdofs, n, D, stats)
    with _scope(int(tdofs.size)):
        X = constrained_solve(f, np.asarray(Bt, dtype=np.complex128), kcl_t)
    if D is not None:
        X = D[:, None] * X
    RUNS["bs2"] += 1
    Y = _lapack.matmul(B.T, X)
    pieces = (geom, supp_seg, polys, wire_knots, wbg, n)
    return Y, X, pieces
