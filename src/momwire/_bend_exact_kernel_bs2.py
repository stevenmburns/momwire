"""bs2's exact ring kernel on the near NON-coaxial pairs: the bent neighbour
(momwire#2497, the bspline row of the opt-in `bend_exact_kernel`).

razor2p's version (`_bend_exact_kernel`, momwire#2494) is the design: the
kernel, the region, the pair search and the ring kernel's point moments are
its, read from there. What is bs2's own is the Galerkin side: razor2p takes
the kernel at a few observer POINTS per row, bs2 integrates it against the
observer segment's basis polynomials, so the correction is a moment table
over (observer segment, source segment) pairs, assembled as the fill's own
off-edge moments are.

Why. bs2's off-edge fill integrates the reduced kernel, R^2 = |dr|^2 + a0^2
(a0 the OBSERVER's radius), times the extended-kernel factor (momwire#1368:
every pair extended, the coaxial factor applied whatever the bend angle).
The coaxial exact-kernel correction (`BSplineSolver.
_add_exact_kernel_correction`, momwire#1408/#1438) replaces that on coaxial
pairs only. On a bent pair of short segments of fat wire the observer sits
within a radius of the source's axis and a few radii of its end, where the
factor's a^2/R^2 series is evaluated at R ~ a, far outside its range. The
measured signature (momwire#2497): bs2's loop ladder does not settle, and at
h/a 0.1 it is 2 omega eps0 a off NEC-5 (licensed, a black box) once the
feed's own constant (momwire#2496) is taken out.

The kernel. NEC-2 Theory Manual p. 30 (paraphrased) evaluates the field on
the observation segment's surface, at rho' = sqrt(rho^2 + a0^2) from the
source axis; the NEC-4 Theory Manual (UCRL-MA-109338, p. 26) names the case,
one segment's match point inside its neighbour at a thick-wire bend, as a
breakdown of the thin-wire approximation. A bs2 observer point is on its
segment's axis, so for each one the source tube's ring kernel is taken at
rho', `_exact_kernel.ring_kernel2(z; rho', a)`, whose point moments over the
source (`_bend_exact_kernel.pair_moments`, C++ where built) are

    N_q(u) = int_0^h v^q K2(c + v; rho'(u), a) dv,   q = 0 .. d.

rho -> 0 at a0 = a is the one-radius exact kernel, the coaxial correction's
own, so the kernel is continuous through a bend angle of zero.

The base. The same observer point sees the fill's kernel as a function of
the same two numbers: |dr|^2 + a0^2 = (c + v)^2 + rho'^2, so the fill's
point moments are the reduced kernel's at radius rho', times the factor
`_ek_factor(max(R, b), a0, k, b)` (b the source tube's radius) where the
fill extends. They are integrated here on a graded rule about the foot point
(`base_point_moments`): the rule of `_bspline_close_pairs`' inner integral,
which is how the fill itself takes every close pair (momwire#2296), so on the
selected pairs the base is the fill's value to that rule's 1e-11. A pair the
fill leaves on its product rule is a pair the 8-point grid resolves (2e-9 at
0.75 lengths, the close-pair cut), except a near-coaxial one inside the
exact kernel's tolerance (`_bspline_close_pairs.COAXIAL_SIN`), which the
census leaves to the exact kernel and which therefore still carries the
product rule's error; see `near_coaxial_product_error`.

The Galerkin moments. Over the observer segment, a fixed composite
Gauss-Legendre rule (`observer_rule`): one panel where the segment is under
two radii, else panels from a radius at each end growing by 2 toward the
middle, where the bent neighbour's joint and the kernel's width sit. With
w the region weight at each (observer node, source) pair,

    dJ[i, j][p, q] = sum_n W_n u_n^p w_nj (N_exact - N_base)_q(u_n),

and dJ is assembled as every off-edge moment table is (`assemble`): the
vector term t_i.t_j P_a^T dJ P_b, the scalar term the derivative
polynomials' over the d x d corner.

The region, the owner labels and the pair search are razor2p's
(`_bend_exact_kernel.region_weight`, `_owner_labels`, `select_pairs`): the
blend is a property of the kernel, not of the basis, and taking it unchanged
keeps its edge bounds (tests/test_bend_exact_kernel_edge_2494.py). The
correction acts exactly where the coaxial one does, on the free-space block
only: an image pair keeps the fill's kernel, as it does under the coaxial
correction.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from . import _bend_exact_kernel as _bek
from ._bspline_kernels import _ek_factor
from ._quadrature import leggauss
from ._vec3 import dot3

# The observer rules: Gauss points per panel, the plain rule's end panel in
# radii (`observer_rule`), the touching rule's first panel in min(a, h)
# (`_joint_breaks`), and the growth away from either.
NQ_OBS = 4
OBS_END_PANEL = 1.0
TOUCH_PANEL = 1.0 / 16.0
OBS_GROWTH = 2.0
# The base's inner rule (`base_point_moments`): `_bspline_close_pairs`'.
NQ_BASE = 8
BASE_GROWTH = 2.0

STATS = {"corrections": 0, "pairs": 0, "evaluated": 0}


def clear_stats():
    for key in STATS:
        STATS[key] = 0


# Plans per geometry and basis, across solvers, as `_bend_exact_kernel`'s.
ENABLED = True
_PLAN_ENTRIES = 4
_K_ENTRIES = 4
_LOCK = threading.Lock()
_PLANS: OrderedDict = OrderedDict()


def clear():
    with _LOCK:
        _PLANS.clear()


def _gl01(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _panel_breaks(h, a):
    """The plain observer rule's breakpoints on [0, h] (`observer_rule`)."""
    s0 = OBS_END_PANEL * a
    if h <= 2.0 * s0:
        return np.array([0.0, h])
    steps = []
    acc, s = s0, s0
    while acc < 0.5 * h:
        steps.append(acc)
        s *= OBS_GROWTH
        acc += s
    left = [0.0, *steps]
    return np.array([*left, 0.5 * h, *[h - x for x in reversed(left)]])


def _joint_breaks(h, a, ends):
    """The touching rule's breakpoints on [0, h]: graded toward each shared
    end in `ends` (0 the start, 1 the end), from TOUCH_PANEL min(a, h) by
    OBS_GROWTH; two graded ends meet at the middle."""
    s0 = TOUCH_PANEL * min(a, h)
    lim = 0.5 * h if len(ends) == 2 else h
    steps = []
    acc, s = s0, s0
    while acc < lim * (1.0 - 1e-12):
        steps.append(acc)
        s *= OBS_GROWTH
        acc += s
    left = [0.0, *steps]
    if len(ends) == 2:
        return np.array([*left, 0.5 * h, *[h - x for x in reversed(left)]])
    if 0 in ends:
        return np.array([*left, h])
    return np.array([0.0, *[h - x for x in reversed(steps)], h])


def _rule(br, nq):
    t, w = _gl01(nq)
    lo, wd = br[:-1], np.diff(br)
    return (lo[:, None] + wd[:, None] * t).ravel(), (wd[:, None] * w).ravel()


def observer_rule(seg_h, seg_a):
    """``(seg, u, W)``: the plain observer nodes, their segment, coordinate
    from the segment's start and weight. One panel of NQ_OBS points where
    h <= 2 OBS_END_PANEL a; else panels of OBS_END_PANEL a at each end
    growing by OBS_GROWTH toward the middle. Every pair but a touching one
    is smooth on the observer at the scale of the larger of h and a."""
    seg_l, u_l, w_l = [], [], []
    rules = {}
    for s, (h, a) in enumerate(zip(seg_h, seg_a)):
        key = (float(h), float(a))
        hit = rules.get(key)
        if hit is None:
            hit = rules[key] = _rule(_panel_breaks(*key), NQ_OBS)
        seg_l.append(np.full(hit[0].size, s, dtype=np.int64))
        u_l.append(hit[0])
        w_l.append(hit[1])
    return np.concatenate(seg_l), np.concatenate(u_l), np.concatenate(w_l)


def touching(seg_l, seg_r, seg_h):
    """``(i, j, ends)``: each ordered pair of distinct segments sharing a
    node, and the observer i's shared ends as a bit mask (1 its start, 2 its
    end). Nodes coincide within 1e-9 of the shortest segment."""
    from scipy.spatial import cKDTree  # noqa: PLC0415 - geometry-only, on use

    n = seg_h.size
    pts = np.concatenate([seg_l, seg_r])
    tol = 1e-9 * float(np.min(seg_h))
    pr = cKDTree(pts).query_pairs(tol, output_type="ndarray")
    if pr.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e, e
    p, q = pr[:, 0], pr[:, 1]
    si, ei = p % n, p // n
    sj, ej = q % n, q // n
    keep = si != sj
    si, ei, sj, ej = si[keep], ei[keep], sj[keep], ej[keep]
    i = np.concatenate([si, sj])
    j = np.concatenate([sj, si])
    bit = np.concatenate([1 << ei, 1 << ej])
    key, inv = np.unique(i * n + j, return_inverse=True)
    mask = np.zeros(key.size, dtype=np.int64)
    np.bitwise_or.at(mask, inv.ravel(), bit)
    return key // n, key % n, mask


def _touching_pairs(seg_l, seg_r, seg_t, seg_h, seg_a, labels, line):
    """The touching pairs' (observer node, source) pairs on the touching
    rule, as `_bend_exact_kernel.select_pairs` returns them, with each
    node's segment, coordinate and weight."""
    ti, tj, mask = touching(seg_l, seg_r, seg_h)
    owned = (labels[ti] == labels[tj]) | (line[ti] == line[tj])
    ti, tj, mask = ti[~owned], tj[~owned], mask[~owned]
    rules = {}
    oi_l, oj_l, u_l, w_l = [], [], [], []
    for i, j, m in zip(ti, tj, mask):
        ends = tuple(e for e in (0, 1) if m & (1 << e))
        key = (float(seg_h[i]), float(seg_a[i]), ends)
        hit = rules.get(key)
        if hit is None:
            hit = rules[key] = _rule(_joint_breaks(*key), NQ_OBS)
        oi_l.append(np.full(hit[0].size, i, dtype=np.int64))
        oj_l.append(np.full(hit[0].size, j, dtype=np.int64))
        u_l.append(hit[0])
        w_l.append(hit[1])
    if not oi_l:
        e = np.zeros(0)
        ei = np.zeros(0, dtype=np.int64)
        return ei, ei, e, e, e, e, e, (ti, tj)
    oi, pj = np.concatenate(oi_l), np.concatenate(oj_l)
    u, W = np.concatenate(u_l), np.concatenate(w_l)
    d = seg_l[oi] + u[:, None] * seg_t[oi] - seg_l[pj]
    z = dot3(d, seg_t[pj])
    perp = d - z[:, None] * seg_t[pj]
    rho = np.sqrt(dot3(perp, perp))
    gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
    w = _bek.region_weight(rho, gap, seg_a[pj])
    sel = w > 0.0
    return (
        oi[sel],
        pj[sel],
        u[sel],
        W[sel],
        z[sel],
        rho[sel],
        w[sel],
        (ti, tj),
    )


def base_point_moments(c, h, a1, a0, b, k, nq, ek):
    """(nq, P) the fill's point moments, int_0^h v^q G(R) dv with
    R^2 = (c + v)^2 + a1^2, G = e^{-jkR} / (4 pi R), times
    `_ek_factor(max(R, b), a0, k, b)` under `ek`.

    Graded about the foot point v0 = clip(-c, 0, h): panels from a1 (the
    kernel's width) growing by BASE_GROWTH, NQ_BASE points each, the rule of
    `_bspline_close_pairs`' inner integral; where the floored factor kinks
    inside the source (b > a1 under `ek`) the kink splits its panel."""
    c, h, a1 = (np.asarray(x, dtype=np.float64) for x in (c, h, a1))
    a0, b = np.asarray(a0, dtype=np.float64), np.asarray(b, dtype=np.float64)
    P = c.size
    out = np.zeros((nq, P), dtype=np.complex128)
    if P == 0:
        return out
    t, w = _gl01(NQ_BASE)
    v0 = np.clip(-c, 0.0, h)
    sides = (v0, h - v0)
    longest = float(np.max(np.maximum(*sides) / a1))
    M = max(1, int(np.ceil(np.log2(longest + 1.0))) + 1)
    m = np.arange(M + 1)
    edges = a1[:, None] * (BASE_GROWTH**m - 1.0) / (BASE_GROWTH - 1.0)
    kink = None
    if ek:
        d2 = b * b - a1 * a1
        kink = np.where(d2 > 0.0, np.sqrt(np.maximum(d2, 0.0)), -1.0)
    for sgn, side in ((-1.0, sides[0]), (1.0, sides[1])):
        e = np.minimum(edges, side[:, None])
        if kink is not None and np.any(kink > 0.0):
            kk = np.where((kink > 0.0) & (kink < side), kink, side)
            e = np.sort(np.concatenate([e, kk[:, None]], axis=1), axis=1)
        lo, wd = e[:, :-1], np.diff(e, axis=1)
        x = lo[:, :, None] + wd[:, :, None] * t
        wx = wd[:, :, None] * w
        x = x.reshape(P, -1)
        wx = wx.reshape(P, -1)
        v = v0[:, None] + sgn * x
        z = c[:, None] + v
        R = np.sqrt(z * z + (a1 * a1)[:, None])
        G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
        if ek:
            G = G * _ek_factor(np.maximum(R, b[:, None]), a0[:, None], k, b[:, None])
        Gw = G * wx
        vq = np.ones_like(v)
        for q in range(nq):
            out[q] += np.sum(Gw * vq, axis=1)
            vq = vq * v
    return out


class Plan:
    """The geometry-only half: the selected (observer node, source) pairs,
    their Galerkin weights, and the assembly's terms."""

    __slots__ = (
        "n_pairs",
        "nd",
        "c",
        "h",
        "a1",
        "a0",
        "b",
        "Wu",
        "sp_inv",
        "n_sp",
        "t_sp",
        "t_A",
        "t_P",
        "z_hit",
        "z_inv",
        "n_basis",
        "u_first",
        "u_inv",
        "by_k",
    )


def _dedup(cols):
    """``(first, inv)`` over the rows of `cols` quantised as
    `_bend_exact_kernel._dedup` quantises (1e-11 of the largest length,
    and of the largest radius)."""
    c, h, a1, a0, b = cols
    if c.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e
    q = 1e-11 * float(np.max(h))
    qa = 1e-11 * float(max(np.max(a1), np.max(a0), np.max(b)))
    key = np.ascontiguousarray(
        np.stack(
            [
                np.round(c / q),
                np.round(h / q),
                np.round(a1 / qa),
                np.round(a0 / qa),
                np.round(b / qa),
            ],
            -1,
        ).astype(np.int64)
    )
    _u, first, inv = np.unique(
        key.view(np.dtype((np.void, 40))).ravel(),
        return_index=True,
        return_inverse=True,
    )
    return first.astype(np.int64), inv.ravel().astype(np.int64)


def _seg_wings(supp_seg, polys, n_seg):
    """Per segment its live (basis, polynomial) wings, padded to the most
    any segment has: (basis (S, E) with -1 for none, polys (S, E, d+1))."""
    nb, nw = supp_seg.shape
    nd = polys.shape[2]
    flat = supp_seg.ravel().astype(np.int64)
    live = np.any(polys.reshape(nb * nw, nd) != 0.0, axis=1) & (flat >= 0)
    ent = np.flatnonzero(live)
    order = ent[np.argsort(flat[ent], kind="stable")]
    seg = flat[order]
    cnt = np.bincount(seg, minlength=n_seg)
    E = int(cnt.max()) if cnt.size else 0
    slot = np.arange(order.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    basis = np.full((n_seg, E), -1, dtype=np.int64)
    P = np.zeros((n_seg, E, nd))
    basis[seg, slot] = order // nw
    P[seg, slot] = polys.reshape(nb * nw, nd)[order]
    return basis, P


def build_plan(seg_l, seg_r, tangents, seg_a, supp_seg, polys):
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    d_vec = seg_r - seg_l
    seg_h = np.sqrt(dot3(d_vec, d_vec))
    n_seg = seg_h.size
    nd = polys.shape[2]
    labels, line = _bek._owner_labels(seg_l, seg_r, tangents, seg_a)
    o_seg, o_u, o_W = observer_rule(seg_h, seg_a)
    o_pt = seg_l[o_seg] + o_u[:, None] * tangents[o_seg]
    po, pj, z, rho, w = _bek.select_pairs(
        o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line
    )
    # A touching pair's kernel peaks at the shared node: it takes the
    # touching rule, graded toward it, in place of the plain one.
    t_i, t_j, t_u, t_W, t_z, t_rho, t_w, (ti, tj) = _touching_pairs(
        seg_l, seg_r, tangents, seg_h, seg_a, labels, line
    )
    oi = o_seg[po]
    plain = ~np.isin(oi * n_seg + pj, ti * n_seg + tj)
    oi = np.concatenate([oi[plain], t_i])
    pj = np.concatenate([pj[plain], t_j])
    u = np.concatenate([o_u[po][plain], t_u])
    W = np.concatenate([o_W[po][plain], t_W])
    z = np.concatenate([z[plain], t_z])
    rho = np.concatenate([rho[plain], t_rho])
    w = np.concatenate([w[plain], t_w])
    p = Plan()
    p.nd = nd
    p.n_pairs = int(oi.size)
    p.c = -z
    p.h = seg_h[pj]
    p.a0 = seg_a[oi]
    # NEC-2 Theory Manual p. 30's surface point, a0 the OBSERVER's radius.
    p.a1 = np.hypot(rho, p.a0)
    p.b = seg_a[pj]
    p.Wu = (W * w)[:, None] * u[:, None] ** np.arange(nd)
    sp_key = oi * n_seg + pj
    sp, p.sp_inv = np.unique(sp_key, return_inverse=True)
    p.sp_inv = p.sp_inv.ravel()
    p.n_sp = int(sp.size)
    si, sj = sp // n_seg, sp % n_seg
    # The assembly's terms: every (observer wing, source wing) of every
    # segment pair, the vector term's (d+1)^2 coefficients and the scalar
    # term's d^2 (the derivative polynomials', zero-padded to (d+1)^2).
    basis, Pw = _seg_wings(supp_seg, polys, n_seg)
    E = basis.shape[1]
    dP = np.zeros_like(Pw)
    dP[:, :, : nd - 1] = Pw[:, :, 1:] * np.arange(1, nd)
    td = dot3(tangents[si], tangents[sj])
    ea, eb = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    ea, eb = ea.ravel(), eb.ravel()
    t_sp = np.repeat(np.arange(p.n_sp), ea.size)
    t_a = np.tile(ea, p.n_sp)
    t_b = np.tile(eb, p.n_sp)
    m = basis[si[t_sp], t_a]
    n = basis[sj[t_sp], t_b]
    keep = (m >= 0) & (n >= 0)
    t_sp, t_a, t_b, m, n = t_sp[keep], t_a[keep], t_b[keep], m[keep], n[keep]
    pa = Pw[si[t_sp], t_a]
    pb = Pw[sj[t_sp], t_b]
    dpa = dP[si[t_sp], t_a]
    dpb = dP[sj[t_sp], t_b]
    p.t_sp = t_sp
    p.t_A = (td[t_sp][:, None, None] * pa[:, :, None] * pb[:, None, :]).reshape(
        t_sp.size, nd * nd
    )
    p.t_P = (dpa[:, :, None] * dpb[:, None, :]).reshape(t_sp.size, nd * nd)
    n_basis = p.n_basis = int(supp_seg.shape[0])
    p.z_hit, p.z_inv = np.unique(m * n_basis + n, return_inverse=True)
    p.z_inv = p.z_inv.ravel()
    p.u_first, p.u_inv = _dedup((p.c, p.h, p.a1, p.a0, p.b))
    p.by_k = OrderedDict()
    return p


def _arr_key(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def plan_for(seg_l, seg_r, tangents, seg_a, supp_seg, polys):
    """`build_plan`'s plan, from the cache when these very inputs were
    planned before."""
    args = (seg_l, seg_r, tangents, seg_a, supp_seg, polys)
    if not ENABLED:
        return build_plan(*args)
    key = tuple(_arr_key(x) for x in args)
    with _LOCK:
        plan = _PLANS.get(key)
        if plan is not None:
            _PLANS.move_to_end(key)
            return plan
    plan = build_plan(*args)
    with _LOCK:
        _PLANS[key] = plan
        while len(_PLANS) > _PLAN_ENTRIES:
            _PLANS.popitem(last=False)
    return plan


def moment_difference(plan, k, ek):
    """(nd, P) N_exact - N_base on the plan's pairs, one evaluation per key,
    kept on the plan for the last few (k, ek)."""
    key = (complex(k), bool(ek))
    with _LOCK:
        held = plan.by_k.get(key) if ENABLED else None
    if held is not None:
        return held
    f = plan.u_first
    exact = _bek.pair_moments(
        plan.c[f], plan.h[f], plan.a1[f], plan.b[f], k, nq=plan.nd
    )
    base = base_point_moments(
        plan.c[f], plan.h[f], plan.a1[f], plan.a0[f], plan.b[f], k, plan.nd, ek
    )
    STATS["evaluated"] += int(f.size)
    out = (exact - base)[:, plan.u_inv]
    out.flags.writeable = False
    if ENABLED:
        with _LOCK:
            plan.by_k[key] = out
            while len(plan.by_k) > _K_ENTRIES:
                plan.by_k.popitem(last=False)
    return out


def segment_moments(plan, dN):
    """(n_sp, nd, nd) dJ over the plan's segment pairs."""
    nd = plan.nd
    dJ = np.empty((plan.n_sp, nd, nd), dtype=np.complex128)
    for p in range(nd):
        for q in range(nd):
            val = plan.Wu[:, p] * dN[q]
            dJ[:, p, q] = np.bincount(
                plan.sp_inv, weights=val.real, minlength=plan.n_sp
            ) + 1j * np.bincount(plan.sp_inv, weights=val.imag, minlength=plan.n_sp)
    return dJ


def assemble(plan, dJ, omega, eps, mu, Z, row_of=None):
    """Z += the off-edge assembly of dJ over the plan's terms."""
    if plan.t_sp.size == 0:
        return
    D = dJ.reshape(plan.n_sp, -1)[plan.t_sp]
    val = (1j * omega * mu) * np.einsum("tk,tk->t", plan.t_A, D) + (
        1.0 / (1j * omega * eps)
    ) * np.einsum("tk,tk->t", plan.t_P, D)
    acc = np.bincount(plan.z_inv, weights=val.real, minlength=plan.z_hit.size)
    acc = acc + 1j * np.bincount(
        plan.z_inv, weights=val.imag, minlength=plan.z_hit.size
    )
    n = plan.n_basis
    rows, cols = plan.z_hit // n, plan.z_hit % n
    if row_of is not None:
        r = np.asarray(row_of)[rows]
        keep = r >= 0
        rows, cols, acc = r[keep], cols[keep], acc[keep]
    elif Z.shape != (n, n):
        raise ValueError(f"bend_exact_kernel: Z is {Z.shape}, the basis is {n}")
    Z[rows, cols] += acc
