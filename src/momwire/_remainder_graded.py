"""Graded panels for the Sommerfeld remainder's grazing segment pairs.

momwire#1201. The remainder field over a segment pair has a near-image spike
of width ~R_min at a point that is KNOWN in advance: the foot of the
observer's image on the source segment. momwire#631 resolved it with one
Gauss rule of order `ceil(c · len / R_min)` over the whole segment, capped at
192, and #1189 applied that per pair. A single rule converges only
algebraically on a feature of relative width R_min/len, so at the cap a
48-radial surface screen was still 1.1e-2 from its converged impedance.

This module integrates each listed pair on panels that are laid out from the
geometry instead:

* **Inner (source) rule, per observer node.** The source segment is split at
  the foot of that node's image and graded geometrically toward it, the
  smallest panel sized to the node's distance from the source line.
* **Outer (observer) rule, per pair.** The inner integral is a smooth function
  of the observer position except where the foot runs off a source endpoint,
  where the observer's image passes closest to the source line, and where a
  source ENDPOINT crosses one of the interpolant's seams (below). The observer
  segment is split and graded toward each of those points.

Why not subtract the near-image singular part in closed form, as #631 does for
the exact image? Because the remainder is not a closed-form kernel: it is
`e^{-jkR₁}/R₁` times four surfaces TABULATED in (R₁, θ), and across the spike
θ = atan2(z + z', ρ) sweeps from 90° to 0°. The singular part's coefficient is
that angular table, so there is nothing closed-form to subtract; the table
itself is what has to be integrated.

**The interpolant's seams are breakpoints too.** `SommerfeldGrid` is a 4x4
Lagrange interpolant on per-region lattices, so the integrand is not analytic
across (a) the θ = `th_split` band boundary, where the two bands carry
different lattices and the VALUE jumps (2e-4 relative at R₁ = 2h on #631's
grazing wire, 2e-3 at 1 m); (b) the R₁ region breaks; (c) every R₁ lattice
line of the region a point is in, where the stencil shifts and the slope
jumps. A Gauss rule straddling (a) converges like 1/n whatever the grading,
which is also why the brute-force ladder in #1201 creeps rather than
converges. Every such crossing on a segment is found in closed form (each is
a quadratic in the segment parameter) and becomes a panel boundary. The θ
lattice lines inside a band are left alone: splitting at them too moved no
pair moment of #631's grazing wire by more than the q = 4000 Gauss reference
resolves (~1e-9).

With those boundaries the integrand is analytic on every panel, and a fixed
`N_PANEL`-point rule on panels shrinking by `SIGMA` converges exponentially.

The panels are laid out here in numpy; the source-side sum over them runs in
C++ (`remainder_graded_inner`, which generates each panel's nodes itself) when
the accelerator is loaded, and over explicit nodes with
`_sommerfeld.remainder_field_proj_owned` otherwise.

The kernel `t_m · F(r_m, r_n) · t_n` is reciprocal (the projected table is
symmetric to 3e-14 under swapping observer and source), so only i <= j is
integrated and (j, i) is its transpose, which keeps the filled Q symmetric as
the same-order fill always was.
"""

from __future__ import annotations

import math

import numpy as np
from . import _quadrature, _sommerfeld
from ._quadrature import leggauss
from ._vec3 import norm3

# Geometric grading ratio and points per panel. Measured on #631's grazing
# wire (h/lambda = 1.09e-4) against brute force at q = 4000: the self pair's
# moments land within the reference's own error (~7e-9) at (0.25, 8), and the
# whole-deck impedance at (0.25, 8), (0.2, 10) and (0.3, 6) agrees to 2e-9.
SIGMA = 0.25
N_PANEL = 8

# Smallest panel, as a fraction of the segment. Only a genuine CONTACT (a wire
# ending in the plane, where the image distance really reaches zero) ever
# grades this far; 1e-6 bounds such a pair at ~10 panels per side while
# leaving the innermost panel's share of an integrable 1/R corner at the 1e-6
# level. Every non-contact spike in the suite is wider than this.
SCALE_FLOOR = 1e-6

# Pairs per chunk, and observer nodes per inner block. They bound the working
# set (an observer node carries ~50-150 source nodes, so a block is ~2e5
# kernel evaluations and a few tens of MiB), never the answer: every node's
# rule and sum are its own, so the partition is invisible in the bits.
PAIR_CHUNK = 256
OUTER_BLOCK = 2048


def _lattice(grid):
    """The interpolant's seams, as arrays `_crossings` can vectorise over.

    Returns `(th_split, r_breaks, regions)`: `r_breaks` the R₁ region breaks
    below `r1_max`, and `regions` one row per region
    `(r0, dr, n_r, r_lo, r_hi, upper_band)` where `[r_lo, r_hi]` is the R₁
    interval the region SERVES (its lattice may extend past it) and
    `upper_band` is True for the θ > th_split band.
    """
    th_split = math.radians(_sommerfeld._SOMM_TH_SPLIT_DEG)
    r_break, r_near, r1_max = (
        float(grid.r_break),
        float(grid.r_near),
        float(grid.r1_max),
    )
    bounds = [(0.0, r_break), (r_break, r_near), (r_near, r1_max)]
    rows = []
    for idx, reg in enumerate(grid._regions):
        lo, hi = bounds[idx // 2]
        rows.append(
            (float(reg["r0"]), float(reg["dr"]), int(reg["n_r"]), lo, hi, idx % 2 == 1)
        )
    breaks = [r for r in (r_break, r_near) if 0.0 < r < r1_max]
    return th_split, np.array(breaks, dtype=float), rows


def _roots01(a, b, c):
    """Real roots in (0, 1) of a·u² + b·u + c, elementwise.

    Returns `(k, u)`: the input index each root belongs to and the root. The
    stable pairing `q = -(b + sign(b)·√disc)/2`, roots q/a and c/q, avoids the
    cancellation the textbook form suffers when one root is near zero; a
    vanishing `a` is the linear case.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    idx = np.arange(a.size)
    scale = np.abs(a) + np.abs(b) + np.abs(c)
    lin = np.abs(a) <= 1e-14 * scale
    ks, us = [], []
    # Linear.
    ok = lin & (np.abs(b) > 0.0)
    if ok.any():
        ks.append(idx[ok])
        us.append(-c[ok] / b[ok])
    # Quadratic.
    quad = ~lin
    disc = b * b - 4.0 * a * c
    ok = quad & (disc >= 0.0)
    if ok.any():
        sq = np.sqrt(disc[ok])
        bb = b[ok]
        q = -0.5 * (bb + np.where(bb >= 0.0, sq, -sq))
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = q / a[ok]
            r2 = np.where(q != 0.0, c[ok] / q, np.nan)
        ks += [idx[ok], idx[ok]]
        us += [r1, r2]
    if not ks:
        return np.empty(0, np.int64), np.empty(0)
    k = np.concatenate(ks)
    u = np.concatenate(us)
    keep = np.isfinite(u) & (u > 0.0) & (u < 1.0)
    return k[keep], u[keep]


def _crossings(P, C, D, gz, lattice):
    """Where the pair (P, C + u·D), u in (0, 1), crosses an interpolant seam.

    `P`, `C`, `D` are `(T, 3)`; the geometry the grid is queried with is
    symmetric in its two points (ρ is their horizontal distance, z + z' their
    summed heights), so `P` may be an observer node against a source line or
    a source endpoint against an observer line. Returns `(task, u)`.
    """
    th_split, breaks, regions = lattice
    h0 = (P - C)[:, :2]
    hd = -D[:, :2]
    c0 = (P[:, 2] - gz) + (C[:, 2] - gz)
    c1 = D[:, 2]
    hh0 = np.einsum("ij,ij->i", h0, h0)
    hdd = np.einsum("ij,ij->i", hd, hd)
    h0d = np.einsum("ij,ij->i", h0, hd)
    T = P.shape[0]
    tasks, roots = [], []

    # (a) the band boundary θ = th_split: (z+z')² = tan²θ · ρ².
    t2 = math.tan(th_split) ** 2
    k, u = _roots01(
        c1 * c1 - t2 * hdd, 2.0 * c0 * c1 - 2.0 * t2 * h0d, c0 * c0 - t2 * hh0
    )
    tasks.append(k)
    roots.append(u)

    # R₁(u)² = A u² + B u + C0 along the line; its range over [0, 1].
    A = hdd + c1 * c1
    Bq = 2.0 * h0d + 2.0 * c0 * c1
    C0 = hh0 + c0 * c0
    with np.errstate(divide="ignore", invalid="ignore"):
        ustar = np.clip(np.where(A > 0.0, -Bq / (2.0 * A), 0.0), 0.0, 1.0)
    r2_at = lambda uu: A * uu * uu + Bq * uu + C0  # noqa: E731
    r_lo = np.sqrt(np.maximum(r2_at(ustar), 0.0))
    r_hi = np.sqrt(np.maximum(np.maximum(r2_at(0.0), r2_at(1.0)), 0.0))

    # (b) the R₁ region breaks.
    for r in breaks:
        k, u = _roots01(A, Bq, C0 - r * r)
        tasks.append(k)
        roots.append(u)

    # (c) the lattice lines of the region a crossing lands in. Candidate lines
    # per task are the ones inside [r_lo, r_hi] and inside the region's served
    # interval; a root counts only if the point is in that region's band.
    for r0, dr, n_r, lo, hi, upper in regions:
        a_lo = np.maximum(r_lo, lo)
        a_hi = np.minimum(r_hi, hi)
        k0 = np.maximum(np.ceil((a_lo - r0) / dr), 1.0)
        k1 = np.minimum(np.floor((a_hi - r0) / dr), float(n_r - 1))
        n = np.maximum(k1 - k0 + 1.0, 0.0).astype(np.int64)
        tot = int(n.sum())
        if tot == 0:
            continue
        own = np.repeat(np.arange(T), n)
        start = np.repeat(np.cumsum(n) - n, n)
        kk = k0[own] + (np.arange(tot) - start)
        rr = r0 + kk * dr
        k, u = _roots01(A[own], Bq[own], C0[own] - rr * rr)
        own = own[k]
        rho = np.hypot(h0[own, 0] + u * hd[own, 0], h0[own, 1] + u * hd[own, 1])
        th = np.arctan2(c0[own] + u * c1[own], rho)
        in_band = (th > th_split) if upper else (th <= th_split)
        tasks.append(own[in_band])
        roots.append(u[in_band])

    return np.concatenate(tasks), np.concatenate(roots)


def _panels(task, bp, scale, sigma):
    """Graded panels on [0, 1] per task, as `(owner, x0, x1)` sorted by owner.

    `task`, `bp`, `scale` list every breakpoint of every task, INCLUDING 0 and
    1. Each gap between consecutive breakpoints is one panel when both its
    ends' scales exceed it; otherwise it is halved and each half is graded
    geometrically (ratio `sigma`) toward its end, down to a panel no longer
    than that end's scale.
    """
    order = np.lexsort((bp, task))
    task, bp, scale = task[order], bp[order], scale[order]
    # A breakpoint listed twice (a seam crossing at the foot, say) takes the
    # tighter of its scales on both sides.
    first = np.r_[True, (task[1:] != task[:-1]) | (bp[1:] != bp[:-1])]
    starts = np.flatnonzero(first)
    tight = np.minimum.reduceat(scale, starts)
    task, bp, scale = task[starts], bp[starts], tight
    same = task[1:] == task[:-1]
    a, b = bp[:-1][same], bp[1:][same]
    da, db = scale[:-1][same], scale[1:][same]
    t = task[:-1][same]
    L = b - a
    live = L > 0.0
    a, b, da, db, t, L = a[live], b[live], da[live], db[live], t[live], L[live]
    single = (da >= L) & (db >= L)
    split = ~single
    n1, n2 = int(single.sum()), int(split.sum())
    anchor = np.concatenate([a[single], a[split], b[split]])
    direc = np.concatenate([np.ones(n1 + n2), -np.ones(n2)])
    length = np.concatenate([L[single], 0.5 * L[split], 0.5 * L[split]])
    delta = np.concatenate([np.full(n1, np.inf), da[split], db[split]])
    owner = np.concatenate([t[single], t[split], t[split]])

    with np.errstate(divide="ignore"):
        K = np.where(
            delta >= length,
            0,
            np.ceil(np.log(length / delta) / math.log(1.0 / sigma)),
        ).astype(np.int64)
    npan = K + 1
    rep = np.repeat(np.arange(anchor.size), npan)
    k = np.arange(rep.size) - np.repeat(np.cumsum(npan) - npan, npan)
    far = length[rep] * sigma ** k.astype(float)
    near = np.where(k == K[rep], 0.0, far * sigma)
    lo = np.where(direc[rep] > 0.0, near, -far)
    hi = np.where(direc[rep] > 0.0, far, -near)
    x0 = anchor[rep] + lo
    x1 = anchor[rep] + hi
    own = owner[rep]
    srt = np.argsort(own, kind="stable")
    return own[srt], x0[srt], x1[srt]


def _nodes(owner, x0, x1, xg, wg):
    """Gauss nodes of the panels `(owner, x0, x1)`: `(owner, x, w)`."""
    half = 0.5 * (x1 - x0)
    x = x0[:, None] + half[:, None] * (xg[None, :] + 1.0)
    w = half[:, None] * wg[None, :]
    return np.repeat(owner, xg.size), x.ravel(), w.ravel()


def _mirror(p, gz):
    m = p.copy()
    m[..., 2] = 2.0 * gz - p[..., 2]
    return m


def _seg_dist(P, A, D):
    """Distance from points P to segments A + t·D (t in [0, 1]), and t raw."""
    dd = np.einsum("ij,ij->i", D, D)
    with np.errstate(divide="ignore", invalid="ignore"):
        traw = np.where(dd > 0.0, np.einsum("ij,ij->i", P - A, D) / dd, 0.0)
    t = np.clip(traw, 0.0, 1.0)
    return norm3(P - (A + t[:, None] * D)), traw


def pair_moments(
    seg_l, seg_r, tang, h, I, J, gz, k, grid, d1, *, cancel_flag=0, checkpoint=None
):
    """Segment-pair remainder moments `Jf[n, p, P]` for pairs (I[n], J[n]).

    `Jf[n, p, P] = ∫∫ u^p · t_i·F(r_i(u), r_j(u'))·t_j · u'^P du du'` over the
    two segments in physical arc length — the quantity
    `BSplineSolver._remainder_pair_moments` returns at a fixed Gauss order,
    here integrated on the graded panels of this module's docstring.
    """
    I = np.asarray(I, dtype=np.int64)
    J = np.asarray(J, dtype=np.int64)
    out = np.zeros((I.size, d1, d1), dtype=np.complex128)
    if I.size == 0:
        return out
    # Integrate each unordered pair once; the transpose serves its mirror.
    lo_ij = np.minimum(I, J)
    hi_ij = np.maximum(I, J)
    key = lo_ij * (int(max(I.max(), J.max())) + 1) + hi_ij
    ukey, first, inv = np.unique(key, return_index=True, return_inverse=True)
    Iu, Ju = lo_ij[first], hi_ij[first]
    Jf_u = np.zeros((ukey.size, d1, d1), dtype=np.complex128)
    lattice = _lattice(grid)
    xg, wg = leggauss(N_PANEL)
    powers = np.arange(d1)
    for c0 in range(0, Iu.size, PAIR_CHUNK):
        if checkpoint is not None:
            checkpoint()
        c1 = min(c0 + PAIR_CHUNK, Iu.size)
        Jf_u[c0:c1] = _chunk_moments(
            seg_l, seg_r, tang, h, Iu[c0:c1], Ju[c0:c1], gz, k, grid, lattice,
            xg, wg, powers, cancel_flag, checkpoint,
        )  # fmt: skip
    fwd = I <= J
    out[fwd] = Jf_u[inv[fwd]]
    out[~fwd] = np.swapaxes(Jf_u[inv[~fwd]], 1, 2)
    return out


def _chunk_moments(
    seg_l, seg_r, tang, h, I, J, gz, k, grid, lattice, xg, wg, powers, cancel_flag,
    checkpoint,
):  # fmt: skip
    npair = I.size
    oA, oD = seg_l[I], seg_r[I] - seg_l[I]
    sA, sD = seg_l[J], seg_r[J] - seg_l[J]
    Li, Lj = h[I], h[J]
    mA, mD = _mirror(oA, gz), oD.copy()
    mD[:, 2] = -oD[:, 2]

    # ---- outer breakpoints, per pair (observer parameter s) ----
    pid = [np.arange(npair), np.arange(npair)]
    sv = [np.zeros(npair), np.ones(npair)]
    kind_seg = [np.ones(npair, bool), np.ones(npair, bool)]  # scale = dist to seg
    anchor = [np.zeros((npair, 3)), np.zeros((npair, 3))]
    # The foot of the observer's image, t*(s) = t0 + alpha·s, leaving [0, 1].
    sdd = np.einsum("ij,ij->i", sD, sD)
    t0 = np.einsum("ij,ij->i", mA - sA, sD) / sdd
    alpha = np.einsum("ij,ij->i", mD, sD) / sdd
    moving = np.abs(alpha) > 1e-12
    for edge in (0.0, 1.0):
        with np.errstate(divide="ignore", invalid="ignore"):
            s_e = np.where(moving, (edge - t0) / np.where(moving, alpha, 1.0), -1.0)
        ok = (s_e > 0.0) & (s_e < 1.0)
        pid.append(np.flatnonzero(ok))
        sv.append(s_e[ok])
        kind_seg.append(np.ones(int(ok.sum()), bool))
        anchor.append(np.zeros((int(ok.sum()), 3)))
    # Closest approach of the observer's image line to the source line.
    w0 = mA - sA
    aa = np.einsum("ij,ij->i", mD, mD)
    bb = np.einsum("ij,ij->i", mD, sD)
    den = aa * sdd - bb * bb
    skew = den > 1e-12 * aa * sdd
    with np.errstate(divide="ignore", invalid="ignore"):
        s_c = np.where(
            skew,
            (bb * np.einsum("ij,ij->i", sD, w0) - sdd * np.einsum("ij,ij->i", mD, w0))
            / np.where(skew, den, 1.0),
            -1.0,
        )
    ok = (s_c > 0.0) & (s_c < 1.0)
    pid.append(np.flatnonzero(ok))
    sv.append(s_c[ok])
    kind_seg.append(np.ones(int(ok.sum()), bool))
    anchor.append(np.zeros((int(ok.sum()), 3)))
    # Where a SOURCE ENDPOINT crosses an interpolant seam as the observer moves.
    for E in (sA, sA + sD):
        kk, uu = _crossings(E, oA, oD, gz, lattice)
        pid.append(kk)
        sv.append(uu)
        kind_seg.append(np.zeros(kk.size, bool))
        anchor.append(E[kk])
    pid = np.concatenate(pid)
    sv = np.concatenate(sv)
    kind_seg = np.concatenate(kind_seg)
    anchor = np.concatenate(anchor)
    mpt = mA[pid] + sv[:, None] * mD[pid]
    d_seg, _ = _seg_dist(mpt, sA[pid], sD[pid])
    d_pt = norm3(mpt - anchor)
    scale = np.maximum(np.where(kind_seg, d_seg, d_pt) / Li[pid], SCALE_FLOOR)
    o_pair, s_o, w_o = _nodes(*_panels(pid, sv, scale, SIGMA), xg, wg)

    # ---- inner rule and kernel, a block of outer nodes at a time ----
    n_o = o_pair.size
    obs = oA[o_pair] + s_o[:, None] * oD[o_pair]
    t_obs = tang[I][o_pair]
    t_src = tang[J][o_pair]
    A_o, D_o, Lj_o = sA[o_pair], sD[o_pair], Lj[o_pair]
    v = np.empty((n_o, powers.size), dtype=np.complex128)
    for b0 in range(0, n_o, OUTER_BLOCK):
        if checkpoint is not None:
            checkpoint()
        b1 = min(b0 + OUTER_BLOCK, n_o)
        v[b0:b1] = _inner_moments(
            obs[b0:b1], t_obs[b0:b1], A_o[b0:b1], D_o[b0:b1], t_src[b0:b1],
            Lj_o[b0:b1], gz, k, grid, lattice, xg, wg, powers, cancel_flag,
        )  # fmt: skip

    # ---- outer contraction ----
    li_n = Li[o_pair]
    u_o = li_n * s_o
    wo = (li_n * w_o)[:, None] * u_o[:, None] ** powers[None, :]  # (n_o, d1): p
    starts_o = np.flatnonzero(np.r_[True, o_pair[1:] != o_pair[:-1]])
    return np.add.reduceat(wo[:, :, None] * v[:, None, :], starts_o, axis=0)


def _inner_moments(
    obs, t_obs, A_o, D_o, t_src, Lj_o, gz, k, grid, lattice, xg, wg, powers, cancel_flag
):
    """`v[n, P] = ∫ t·F(obs[n], A + t·D)·t' · u'^P du'` per outer node n,
    on the source segment split at the node's foot and at every interpolant
    seam it crosses, graded toward each."""
    n_o = obs.shape[0]
    mobs = _mirror(obs, gz)
    _, traw = _seg_dist(mobs, A_o, D_o)
    ar = np.arange(n_o)
    foot = (traw > 0.0) & (traw < 1.0)
    kx, ux = _crossings(obs, A_o, D_o, gz, lattice)
    tid = np.concatenate([ar, ar, ar[foot], kx])
    tv = np.concatenate([np.zeros(n_o), np.ones(n_o), traw[foot], ux])
    spt = A_o[tid] + tv[:, None] * D_o[tid]
    r1 = norm3(mobs[tid] - spt)
    scale_i = np.maximum(r1 / Lj_o[tid], SCALE_FLOOR)
    p_own, p0, p1 = _panels(tid, tv, scale_i, SIGMA)
    if _sommerfeld._acc is not None and hasattr(
        _sommerfeld._acc, "remainder_graded_inner"
    ):
        ptr = np.searchsorted(p_own, np.arange(n_o + 1))
        return _sommerfeld._acc.remainder_graded_inner(
            np.ascontiguousarray(obs),
            np.ascontiguousarray(t_obs),
            np.ascontiguousarray(A_o),
            np.ascontiguousarray(D_o),
            np.ascontiguousarray(t_src),
            np.ascontiguousarray(Lj_o, dtype=np.float64),
            ptr.astype(np.int64),
            p0,
            p1,
            np.ascontiguousarray(xg),
            np.ascontiguousarray(wg),
            int(powers.size),
            float(gz),
            float(k),
            *_sommerfeld.grid_cpp_args(grid),
            int(cancel_flag),
        )
    i_own, t_i, w_i = _nodes(p_own, p0, p1, xg, wg)

    src = A_o[i_own] + t_i[:, None] * D_o[i_own]
    F = _sommerfeld.remainder_field_proj_owned(
        obs, t_obs, src, t_src[i_own], i_own, gz, k, grid, cancel_flag
    )
    lj_n = Lj_o[i_own]
    u_i = lj_n * t_i
    wu = (lj_n * w_i)[:, None] * u_i[:, None] ** powers[None, :]
    starts_i = np.flatnonzero(np.r_[True, i_own[1:] != i_own[:-1]])
    return np.add.reduceat(F[:, None] * wu, starts_i, axis=0)


# ---------------------------------------------------------------------------
# Point observers (momwire#2298): the same rule read by a consumer that tests
# at POINTS (razor2p's testing paths), where there is no outer integral. The
# listing is `_quadrature.remainder_qp_pairs`' with one observer node per
# row, at bspline's graded constants below; a listed pair's source integral is
# `_inner_moments`' graded panels when its keyed order is at least `MIN_Q`,
# and that order's Gauss rule over the segment otherwise. The C++ core
# (`_remainder_graded_core.h`, `mw::graded`) is the one bs2's own C++ fill
# reads, and the executable's front calls it too, so with the accelerator
# loaded the Python route and the executable run the same arithmetic.
# ---------------------------------------------------------------------------

# The listing constant, the graded threshold, the broadside guard's tolerance
# and the order cap: bspline's `_REMAINDER_GRADED_C`, `_REMAINDER_GRADED_MIN_Q`,
# `_REMAINDER_GRADED_EDGE_TOL` and `_REMAINDER_QP_CAP` (the measurements are
# beside them there), and `mw::graded`'s constants.
LIST_C = 4.0
MIN_Q = 16
EDGE_TOL = 1e-9
QP_CAP = 192


def segment_touch_lists(seg_l, seg_r):
    """CSR lists of the segments sharing an endpoint with each segment,
    each segment included in its own list (`mw::graded::touch_lists`)."""
    from scipy.spatial import cKDTree

    n = seg_l.shape[0]
    ends = np.concatenate([seg_l, seg_r])
    owner = np.concatenate([np.arange(n), np.arange(n)])
    lens = norm3(seg_r - seg_l)
    tol = 1e-9 * max(float(lens.max()), 1e-300)
    pairs = cKDTree(ends).query_pairs(tol, output_type="ndarray")
    a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
    keep = a != b
    a, b = a[keep], b[keep]
    ii = np.concatenate([np.arange(n), a, b])
    jj = np.concatenate([np.arange(n), b, a])
    key = np.unique(ii * n + jj)
    ii, jj = key // n, key % n
    ptr = np.concatenate([[0], np.cumsum(np.bincount(ii, minlength=n))])
    return ptr, jj


def _acc_has(name):
    acc = _sommerfeld._acc
    return acc is not None and hasattr(acc, name)


def pair_max(I, J, Q, n):
    """The distinct (I, J) pairs, sorted by I then J, each with its largest Q."""
    uk, inv = np.unique(I * n + J, return_inverse=True)
    qmax = np.zeros(uk.size, dtype=np.int64)
    np.maximum.at(qmax, inv, Q)
    return uk // n, uk % n, qmax


def csr_expand(ptr, idx, rows):
    """For each entry of `rows`, every member of its CSR list: returns
    `(k, members)` with `k` the position in `rows` each member came from."""
    counts = np.diff(ptr)[rows]
    k = np.repeat(np.arange(rows.size), counts)
    off = np.arange(k.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return k, idx[ptr[rows][k] + off]


def dilate_pairs(ptr, idx, I, J, Q, n, rows=None):
    """The one-ring of listed pairs: each (I, J, Q) spread to every (a, b)
    with a touching I and b touching J (CSR touch lists `ptr`, `idx`), then
    the distinct pairs, sorted by I then J, each at its largest Q. `rows`
    (sorted local indices, None for all) keeps only those output rows.

    Rows, then columns, reducing to the distinct pairs in between: the
    product of both touch lists at once is |touch(i)|·|touch(j)| entries per
    listed pair (momwire#1201). Even so, at a hub of N radials each side is
    N^3 entries (37.6M at 256 for 861k distinct pairs, 4.6 s), so the
    accelerator forms the same answer a row at a time
    (`graded::dilate_pairs`, momwire#2337): touching is symmetric, so row a
    is the pairs on the rows touching a, spread over their sources' touch
    lists. The same integer max over the same set; this body is the
    reference it is tested against.
    """
    if _acc_has("remainder_dilate_pairs"):
        # over the touch lists' own segments: `n` may count more (SG keys its
        # pairs over the whole class list), which only the numpy body's
        # `I * n + J` key reads
        return _sommerfeld._acc.remainder_dilate_pairs(
            ptr, idx, I, J, Q, ptr.size - 1, rows
        )
    k1, ii = csr_expand(ptr, idx, I)
    I, J, Q = pair_max(ii, J[k1], Q[k1], n)
    k2, jj = csr_expand(ptr, idx, J)
    I, J, Q = pair_max(I[k2], jj, Q[k2], n)
    if rows is not None:
        on = np.isin(I, rows)
        I, J, Q = I[on], J[on], Q[on]
    return I, J, Q


def raised_pair_list(
    nodes,
    seg_l,
    seg_r,
    gz,
    base,
    cap,
    c,
    *,
    edge_tol=0.0,
    n=None,
    dilate=True,
    obs=None,
):
    """The segment pairs a Galerkin remainder fill raises above `base`:
    `_quadrature.remainder_qp_pairs` over the observer `nodes`, symmetrised,
    then dilated to the touching pairs. `(I, J, Q)` int64, sorted by I then
    J; empty for a deck with nothing grazing.

    The one post-processing bs2's above-plane (`_remainder_qp_pairs`) and
    below/below (`_below_remainder_pairs`) listings and SG's two
    (`_sinusoidal_mp.remainder_raised_pairs`, `remainder_Q_above`) share
    (momwire#1189, #1201, #1672). The rule's constants stay each caller's.

    Symmetrised: pair (i, j) and pair (j, i) are the same near-image ridge
    read from either side (the remainder field is reciprocal), and the dense
    fill's Q is symmetric because both are filled at one order. Each takes
    the larger of the two readings, which keeps that true.

    Dilated (`dilate`): a pair's ridge does not stop at a segment boundary.
    The near-image ridge of pair (i, j) runs on into the pairs whose
    segments TOUCH i and j, where it is a corner feature of the same width
    that the base-order nodes of neither segment can see. The deck-wide
    order resolved those corners by accident; a per-pair order has to raise
    them on purpose. Measured on #631's grazing wire (n = 16, h/lambda =
    1.09e-4): the pairs alone land 6.6e-3 from a q = 192 reference where the
    deck-wide order lands 1.5e-3; with this one-ring they land 2.6e-7 from
    the deck-wide answer. One side at a time, reducing to the distinct pairs
    in between (`dilate_pairs`). `dilate=False` takes each distinct pair's
    largest reading and nothing more: no route asks for it, and it exists
    so a test can show what the one-ring is for.

    `n` is the index range the pairs are keyed over (default: the segments
    handed in; SG keys over its whole class list). `obs` (momwire#2318, a
    restricted fill's observers: sorted local indices, None for all) lists
    only the pairs observed there, and they are the full list's pairs with
    those observers, orders and order alike. A listed pair's observer is a
    segment touching the observer of a symmetrised reading (the one-ring
    moves the observer side first, then only the source side), so the
    readings whose observer touches `obs` carry every order those pairs
    take; the rest are dropped before the dilation's `unique`.
    """
    I, J, Q = _quadrature.remainder_qp_pairs(
        nodes, seg_l, seg_r, gz, base, cap, c, edge_tol=edge_tol
    )
    if I.size == 0:
        return I, J, Q
    n = int(seg_l.shape[0]) if n is None else n
    I, J = np.concatenate([I, J]), np.concatenate([J, I])
    Q = np.concatenate([Q, Q])
    ptr = idx = None
    if obs is not None:
        obs = np.asarray(obs, dtype=np.int64)
        reach = obs
        if dilate:
            ptr, idx = segment_touch_lists(seg_l, seg_r)
            reach = np.unique(csr_expand(ptr, idx, obs)[1])
        on = np.isin(I, reach)
        I, J, Q = I[on], J[on], Q[on]
    if dilate:
        if ptr is None:
            ptr, idx = segment_touch_lists(seg_l, seg_r)
        return dilate_pairs(ptr, idx, I, J, Q, n, obs)
    I, J, Q = pair_max(I, J, Q, n)
    if obs is not None:
        on = np.isin(I, obs)
        I, J, Q = I[on], J[on], Q[on]
    return I, J, Q


def point_pairs(obs, seg_l, seg_r, gz, base, obs_seg=None):
    """The raised (observer point, source segment) pairs `(I, J, Q)`, sorted
    by I then J: Q = clip(ceil(LIST_C len / R_min), base, QP_CAP) above
    `base`, R_min the point's broadside distance to the source's mirror (0:
    the cap), then dilated as bs2 dilates its Galerkin pairs: to the
    observers on the segments touching the observer's own (`obs_seg`, the
    segment each observer sits on, or -1; None: none), then to the segments
    touching the source, each pair at the largest Q that reaches it (the
    near-image ridge runs on past a segment's end; `mw::graded::point_pairs`
    has the measurements). Empty for a deck whose bound lists nothing, which
    fills exactly as before."""
    n_obs = np.shape(obs)[0]
    obs_seg = (
        np.full(n_obs, -1, dtype=np.int64)
        if obs_seg is None
        else np.ascontiguousarray(obs_seg, dtype=np.int64)
    )
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    seg_l = np.ascontiguousarray(seg_l, dtype=np.float64)
    seg_r = np.ascontiguousarray(seg_r, dtype=np.float64)
    if _acc_has("remainder_point_pairs"):
        return _sommerfeld._acc.remainder_point_pairs(
            obs, obs_seg, seg_l, seg_r, float(gz), int(base)
        )
    # numpy: the C++ scan's expressions (`decide_all`), element by element.
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64))
    if obs.shape[0] == 0 or seg_l.shape[0] == 0:
        return empty
    mir_l, mir_r = seg_l.copy(), seg_r.copy()
    mir_l[:, 2] = 2.0 * gz - seg_l[:, 2]
    mir_r[:, 2] = 2.0 * gz - seg_r[:, 2]
    d = mir_r - mir_l
    dd = (d[:, 0] * d[:, 0] + d[:, 2] * d[:, 2]) + d[:, 1] * d[:, 1]
    lengths = norm3(seg_r - seg_l)
    h_min = min(
        float(np.min(np.minimum(seg_l[:, 2], seg_r[:, 2]) - gz)),
        float(np.min(obs[:, 2] - gz)),
    )
    if (
        h_min > 0.0
        and math.ceil(LIST_C * (float(lengths.max()) / (2.0 * h_min))) <= base
    ):
        return empty
    I_out, J_out, Q_out = [], [], []
    for j in range(seg_l.shape[0]):
        if not (lengths[j] > 0.0 and dd[j] > 0.0):
            continue
        a = obs - mir_l[j]
        t_raw = (a[:, 0] * d[j, 0] + a[:, 1] * d[j, 1] + a[:, 2] * d[j, 2]) / dd[j]
        ok = (t_raw > -EDGE_TOL) & (t_raw < 1.0 + EDGE_TOL)
        t = np.clip(t_raw, 0.0, 1.0)
        r = norm3(obs - (mir_l[j] + t[:, None] * d[j]))
        with np.errstate(divide="ignore"):
            need = np.ceil(LIST_C * (lengths[j] / r))
        q = np.where(r <= 0.0, QP_CAP, np.minimum(np.maximum(need, base), QP_CAP))
        rows = np.flatnonzero(ok & (q > base))
        I_out.append(rows)
        J_out.append(np.full(rows.size, j, np.int64))
        Q_out.append(q[rows].astype(np.int64))
    if not I_out:
        return empty
    I, J, Q = np.concatenate(I_out), np.concatenate(J_out), np.concatenate(Q_out)
    if I.size == 0:
        return empty
    # the one-ring, rows then columns (see `mw::graded::point_pairs`)
    n = seg_l.shape[0]
    ptr, idx = segment_touch_lists(seg_l, seg_r)

    def expand(rows):
        counts = np.diff(ptr)[rows]
        k = np.repeat(np.arange(rows.size), counts)
        off = np.arange(k.size) - np.repeat(np.cumsum(counts) - counts, counts)
        return k, idx[ptr[rows][k] + off]

    on = obs_seg[I]
    lone = (on < 0) | (on >= n)
    I_r, J_r, Q_r = [I[lone]], [J[lone]], [Q[lone]]
    sel = np.flatnonzero(~lone)
    if sel.size:
        k, t = expand(on[sel])  # the segments touching each observer's own
        order = np.argsort(obs_seg, kind="stable")
        segs = obs_seg[order]
        lo = np.searchsorted(segs, t, side="left")
        hi = np.searchsorted(segs, t, side="right")
        c = hi - lo
        kk = np.repeat(np.arange(t.size), c)
        o = order[
            np.repeat(lo, c) + (np.arange(kk.size) - np.repeat(np.cumsum(c) - c, c))
        ]
        I_r.append(o)
        J_r.append(J[sel][k][kk])
        Q_r.append(Q[sel][k][kk])
    I, J, Q = np.concatenate(I_r), np.concatenate(J_r), np.concatenate(Q_r)
    k, jj = expand(J)
    uk, inv = np.unique(I[k].astype(np.int64) * n + jj, return_inverse=True)
    q = np.zeros(uk.size, dtype=np.int64)
    np.maximum.at(q, inv, Q[k])
    return uk // n, uk % n, q


def point_census(obs, seg_l, seg_r, pairs, gz, grid):
    """The grid nodes `point_moments` reads, a bool mask per region, or None
    without the accelerator (the caller then takes the whole grid)."""
    if not _acc_has("remainder_point_nodes"):
        return None
    I, J, Q = pairs
    masks = _sommerfeld._acc.remainder_point_nodes(
        np.ascontiguousarray(obs, dtype=np.float64),
        np.ascontiguousarray(seg_l, dtype=np.float64),
        np.ascontiguousarray(seg_r, dtype=np.float64),
        I,
        J,
        Q,
        float(gz),
        *_sommerfeld._census_args(grid),
    )
    return [np.asarray(m, dtype=bool) for m in masks]


def point_moments(
    obs, t_obs, seg_l, seg_r, t_src, pairs, gz, k, grid, d1, cancel_flag=0
):
    """`v[n, P]`, the listed pairs' source moments `∫ t_obs·F·t_src u^P du`
    over segment J[n] at observer I[n] (u the arc length from seg_l), P < d1:
    graded panels where Q >= MIN_Q, the keyed Gauss rule at Q otherwise."""
    I, J, Q = pairs
    if _acc_has("remainder_point_moments"):
        return _sommerfeld._acc.remainder_point_moments(
            np.ascontiguousarray(obs, dtype=np.float64),
            np.ascontiguousarray(t_obs, dtype=np.float64),
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(t_src, dtype=np.float64),
            I,
            J,
            Q,
            int(d1),
            float(gz),
            float(k),
            *_sommerfeld.grid_cpp_args(grid),
            int(cancel_flag),
        )
    # numpy: `_inner_moments` for the graded pairs, the keyed rule's own
    # nodes through `remainder_field_proj_owned` for the rest.
    out = np.zeros((I.size, d1), dtype=np.complex128)
    if I.size == 0:
        return out
    A = seg_l[J]
    D = seg_r[J] - seg_l[J]
    L = norm3(D)
    powers = np.arange(d1)
    graded = Q >= MIN_Q
    if graded.any():
        g = np.flatnonzero(graded)
        xg, wg = leggauss(N_PANEL)
        out[g] = _inner_moments(
            obs[I[g]], t_obs[I[g]], A[g], D[g], t_src[J[g]], L[g], gz, k, grid,
            _lattice(grid), xg, wg, powers, cancel_flag,
        )  # fmt: skip
    for q in np.unique(Q[~graded]):
        g = np.flatnonzero((~graded) & (Q == q))
        xg, wg = leggauss(int(q))
        own, t, w = _nodes(np.arange(g.size), np.zeros(g.size), np.ones(g.size), xg, wg)
        src = A[g][own] + t[:, None] * D[g][own]
        F = _sommerfeld.remainder_field_proj_owned(
            obs[I[g]], t_obs[I[g]], src, t_src[J[g]][own], own, gz, k, grid, cancel_flag
        )
        lj = L[g][own]
        wu = (lj * w)[:, None] * (lj * t)[:, None] ** powers[None, :]
        out[g] = np.add.reduceat(
            F[:, None] * wu, np.flatnonzero(np.r_[True, own[1:] != own[:-1]]), axis=0
        )
    return out
