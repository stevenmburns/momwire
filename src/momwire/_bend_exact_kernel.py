"""razor2p's exact ring kernel on the near NON-coaxial pairs: the bent
neighbour (momwire#2494, the opt-in `bend_exact_kernel`).

Why. The exact-kernel correction (`RazorSolver._add_exact_kernel_correction`,
momwire#1433/#1438) replaces the fill's kernel on COAXIAL pairs only
(`_exact_kernel_seam.coaxial_groups` / `coaxial_lines`). Every other pair
keeps the fill's kernel, the extended-kernel a² series since momwire#1368,
however small its bend angle. Where the observer sits within a radius of the
source axis and a few radii of its end -- the neighbour across a joint of two
short, non-collinear segments of fat wire -- that series is evaluated at
R ~ a, far outside the range it is an expansion for, so the kernel jumps at
the first nonzero bend angle (the shape momwire#1368 removed for the
extended kernel itself). A gamma-arc loop has no coaxial neighbour at all,
so its whole near field sits on the series; a polygon has it only at its
corners. The measured signature is in momwire#2494: the error against the
converged answer grows with bend density and with 1/(h/a).

The public context (paraphrased): the NEC-4 Theory Manual (UCRL-MA-109338,
p. 26) names the case -- at a bend in thick wire one segment's match point
falls inside its neighbour -- as a breakdown of the thin-wire approximation
and reports only an empirical choice; the NEC-2 Theory Manual (p. 30)
evaluates the field on the observation segment's SURFACE, at
rho' = sqrt(rho^2 + a0^2) from the source axis, a0 the observer's radius.

The kernel. For a selected (observer point, source segment) pair, both
moment tables the fill reads,

    M0 = int_seg g dl',   M1 = int_seg tau' g dl'

(`RazorSolver._seg_moments`), take the exact ring kernel of the source tube
seen from a ring of radius rho' about its axis:

    K2(z; rho', a) = (1/2pi) int e^{-jkR} / (4 pi R) dphi,
    R^2 = z^2 + rho'^2 + a^2 - 2 rho' a cos(phi),

which is `_exact_kernel.ring_kernel2` with the observer's ring radius rho'
and the source's a, so the point moments are `point_moments2(c, h, rho', a)`
(over every pair at once in C++, `bend_exact_kernel_moments`, the point TU's
inline text; the numpy reference where unbuilt). Two limits fix it:

* rho -> 0 at a0 = a: rho' -> a and K2 -> the one-radius exact kernel, the
  coaxial correction's own. So the kernel is continuous through a bend angle
  of zero: the pair the coaxial correction takes at theta = 0 takes the same
  values at theta = 0+. Where rho' rounds to a exactly, the pair takes the
  one-radius moments (`point_moments`, the log split): the two-radius rule
  has no log split and its chunks start at |rho' - a|.
* rho -> 0 at a0 != a (a radius step at the joint): rho' -> a0, the
  two-radius kernel the coaxial cross job takes (momwire#1438, the observer's
  ring on its own surface). The observer radius is a0, never the source's.

The correction is additive and route-independent: Z += (the fill's algebra
applied to M_exact - M_base) on the selected pairs, M_base recomputed by the
solver's own `_seg_moments` with the fill's kernel spec (reduced or extended,
the observer labels and radii the fill used) at the same points -- the
recipe the coaxial correction uses, so it removes what the fill put there to
roundoff, whichever lane (fused C++, numpy, pair reuse) filled it. The fill
algebra is the coaxial correction's (`_point_assemble_numpy`) with the
source's own tangent in place of a common axis:

    dT1[m, n] += w (t_obs . t_j) sigma_e dmom_e,
    dT2[m, n] += s_row q_e dM0,
    dZ = j w mu dT1 - dT2 / (j w eps),

dmom = dM1/h on a rising wing, dM0 - dM1/h on a falling one, s_row = -1 / +1
for a row's before / after centroid (0 for a grounded row's plane end).

The region. A pair is a candidate when it is not the coaxial correction's
(same one-radius group, or same stepped line) and its observer is within
REGION_GAP_MAX (16) source radii of the source's ends axially. It is
weighted by `region_weight` of rho, the gap and a: 1 within a radius of the
axis, falling C1 to 0 by two radii, the radius shrinking as (4a/gap)^2 past
four radii of gap. The study's hard region (rho < a, gap < 4a) had an edge
where the series and the exact kernel differ by 9 to 24 % of the pair's
moment; the blend removes that step, and at the 16-radius cap the weighted
jump is under 1e-5 (tests/test_bend_exact_kernel_edge_2494.py).

The search. A weighted pair's observer is within the SOURCE's own reach of
its midpoint, h/2 + (REGION_GAP_MAX + 2 REGION_RHO) a (`search_reach`), so
candidates are found per source (`near_pairs`), and the work is the pairs
within each source's own reach. One deck-wide reach (the largest) made a
long segment widen every source's search: a fat, finely meshed loop beside
one 1 m wire took nearly every pair as a candidate (momwire#2508). Every
candidate is then filtered exactly, so the search decides nothing.

Free-space block only: an image pair keeps the fill's kernel, as it does
under the coaxial correction. The correction acts exactly where the coaxial
one does (`_exact_kernel_fill_gate`); applying one without the other would
re-open the theta = 0 jump this exists to close.

Buried wires (the #2498 follow-up). The coaxial correction runs on each medium's own
fill (momwire#1619, #2498), so this one does too, on the same sub-geometry
and with the same medium constants: the above medium's at its real k, the
below medium's at Re(k_m) with the charge term under eps_m (both halves at
the one real wavenumber, `_exact_kernel_seam.below_kernel_wavenumber`'s
bound), its base on the reduced kernel the below fill uses. A crossing
tent's half on a medium's sub-geometry has a ghost wing (sigma 0) whose T2
endpoint the fill moved to the knot in the plane; the knot observer keeps
the fill's kernel, so `chop` zeroes that endpoint's coefficient, the coaxial
plan's rule (`_razor_exact_plan.build_plan`). T1 needs nothing: the ghost
half's path tangent is sigma-weighted, so zero. A pair spanning the
interface lies in no medium's own fill, so it keeps the fill's kernel, as
every pair across the interface does under the coaxial correction.
"""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict

import numpy as np

from . import _exact_kernel
from ._accel import acc as _acc
from ._bspline_kernels import _EK, _ek_axis_groups_coaxial
from ._vec3 import dot3


class BendExactKernelDeclined(UserWarning):
    """`bend_exact_kernel` (razor2p momwire#2494, bs2 momwire#2497), on, for a
    deck that has bent fat pairs a route does not
    correct: the H-matrix family, a deck with buried wires (bs2; razor2p
    only for a pair spanning the air/soil interface), a
    dropped "auto" kernel. Those pairs keep the flag-off kernel. Where there
    is nothing to correct it is silent (`bend_exact_kernel_declined` only)."""


def coaxial_wanted(solver):
    """Whether this mesh takes the coaxial exact kernel where a route serves
    it, so that a bent pair on it is a fat one the correction would have
    taken: never when the request is False; else the kernel resolved on, or
    (a route that does not serve it, or dropped "auto") a segment under
    `EXACT_KERNEL_AUTO_H_OVER_A` radii."""
    if solver.exact_kernel_requested is False:
        return False
    if solver.exact_kernel:
        return True
    h, a, wire = solver._exact_kernel_h_and_a()
    short = h < solver.EXACT_KERNEL_AUTO_H_OVER_A * a
    if solver.exact_kernel_auto_skip:
        short &= ~np.isin(wire, solver.exact_kernel_auto_skip)
    return bool(np.any(short))


# The region, in source radii (`region_weight`).
REGION_RHO = 1.0
REGION_GAP = 4.0
REGION_TAPER = 2.0
REGION_GAP_MAX = 16.0
_NQ = 2
# Observer windows for the base moments: each window's sources are the union
# of its pairs', so the dense base table is (window, union).
_WINDOW = 64

_HAVE_ACCEL = _acc is not None and hasattr(_acc, "bend_exact_kernel_2494")
# Switch for the gates that hold the C++ pair moments to the numpy ones.
USE_ACCEL = True

# Counters a gate reads to show the correction ran: corrections applied,
# pairs corrected, unique pair moments evaluated.
STATS = {"corrections": 0, "pairs": 0, "evaluated": 0}


def clear_stats():
    for key in STATS:
        STATS[key] = 0


# The plans of the last few geometries, across solvers (`plan_for`), as
# `_razor_exact_plan` keeps the coaxial correction's: a resident server asked
# for one deck again builds its plan once. Each plan also keeps its exact
# moments for the last few wavenumbers (`exact_moments`). ENABLED is read at
# call time, for gates that compare the cached and uncached routes.
ENABLED = True
_PLAN_ENTRIES = 4
_K_ENTRIES = 4
_LOCK = threading.Lock()
_PLANS: OrderedDict = OrderedDict()


def clear():
    """Drop every cached plan."""
    with _LOCK:
        _PLANS.clear()


def _arr_key(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


@functools.lru_cache(maxsize=1)
def _rules():
    """The point moments' rules (`_exact_kernel._point_rules`' arrays)."""
    N_GL, N_SPLIT = _exact_kernel._N_GL, _exact_kernel._N_SPLIT
    xg, wg = _exact_kernel._gl01(N_GL)
    xs, ws = _exact_kernel._gl01(N_SPLIT)
    return xg, wg, xs, ws, _exact_kernel._gl01_log(N_SPLIT)


class Plan:
    """The geometry-only half: observers, the selected pairs, and each
    pair's (row, wing) terms of the fill algebra."""

    __slots__ = (
        "n_pairs",
        "w",
        "obs_pt",
        "obs_seg",
        "po",
        "pj",
        "c",
        "h",
        "a1",
        "a2",
        "t_p",
        "t_m",
        "t_n",
        "t_A",
        "t_P",
        "t_rise",
        "n_basis",
        "z_hit",
        "z_inv",
        "u_first",
        "u_inv",
        "windows",
        "exact_by_k",
    )


def _owner_labels(seg_p0, seg_r, seg_t, seg_a):
    """Per segment, the coaxial correction's one-radius group label
    (`_exact_kernel_seam.coaxial_groups`) and its line label (`coaxial_lines`'
    rule: the same grouping with every radius the largest). A pair is that
    correction's exactly when the two share either: a listed line owns its
    cross-radius pairs, and on an unlisted line (one radius group) a shared
    line is a shared group."""
    labels = np.asarray(_ek_axis_groups_coaxial(seg_p0, seg_r, seg_t, seg_a))
    if np.all(seg_a == seg_a[0]):
        return labels, labels
    line = _ek_axis_groups_coaxial(
        seg_p0, seg_r, seg_t, np.full(seg_a.shape, float(np.max(seg_a)))
    )
    return labels, np.asarray(line)


def _observers(geom, pts, tans, wts, on_cent, chop=None):
    """Observer points, their segments, and their row entries
    ``(obs, m, W, tan, s)``: W the T1 weight (0 for a T2-only entry), tan its
    path tangent, s the T2 endpoint sign (0 for a T1-only entry, a grounded
    row's plane end, and a chopped row's knot end)."""
    seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
    n_seg = seg_h.size
    wing_seg = geom["wing_seg"]
    n_basis = wing_seg.shape[0]
    grounded = np.zeros(n_basis, dtype=bool)
    grounded[np.asarray(geom["grounded_bases"], dtype=np.int64)] = True
    # A chopped row's ghost wing: the T2 endpoint the fill moved to the knot.
    ghost = np.zeros((n_basis, 2), dtype=bool)
    if chop is not None and len(chop):
        chopped = np.zeros(n_basis, dtype=bool)
        chopped[np.asarray(chop, dtype=np.int64)] = True
        ghost = chopped[:, None] & (np.asarray(geom["wing_sigma"]) == 0.0)
    cent = seg_p0 + 0.5 * seg_h[:, None] * seg_t
    obs_pt, obs_seg = [cent], [np.arange(n_seg)]
    r_o, r_m, r_W, r_tan, r_s = [], [], [], [], []
    m_all = np.arange(n_basis)
    for w, sign in ((0, -1.0), (1, 1.0)):
        s = np.full(n_basis, sign)
        if w == 0:
            s[grounded] = 0.0
        s[ghost[:, w]] = 0.0
        r_o.append(wing_seg[:, w])
        r_m.append(m_all)
        r_s.append(s)
        if on_cent:
            r_W.append(wts[:, w])
            r_tan.append(tans[:, w])
        else:
            r_W.append(np.zeros(n_basis))
            r_tan.append(np.zeros((n_basis, 3)))
    if not on_cent:
        n_path = pts.shape[1]
        half = n_path // 2
        node_seg = np.concatenate(
            [np.repeat(wing_seg[:, :1], half, 1), np.repeat(wing_seg[:, 1:], half, 1)],
            1,
        )
        obs_pt.append(pts.reshape(-1, 3))
        obs_seg.append(node_seg.reshape(-1))
        r_o.append(n_seg + np.arange(n_basis * n_path))
        r_m.append(np.repeat(m_all, n_path))
        r_W.append(wts.reshape(-1))
        r_tan.append(tans.reshape(-1, 3))
        r_s.append(np.zeros(n_basis * n_path))
    rows = (
        np.concatenate(r_o).astype(np.int64),
        np.concatenate(r_m).astype(np.int64),
        np.concatenate(r_W),
        np.concatenate(r_tan),
        np.concatenate(r_s),
    )
    return np.concatenate(obs_pt), np.concatenate(obs_seg).astype(np.int64), rows


def _csr(keys, n):
    order = np.argsort(keys, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, keys + 1, 1)
    return order, np.cumsum(ptr)


def _expand(ptr, ids):
    """For each id, the positions ptr[id] .. ptr[id+1]: (which id, position)."""
    cnt = ptr[ids + 1] - ptr[ids]
    which = np.repeat(np.arange(ids.size), cnt)
    start = np.repeat(ptr[ids] - np.cumsum(np.concatenate([[0], cnt[:-1]])), cnt)
    return which, start + np.arange(which.size)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def region_weight(rho, gap, a):
    """The share of (M_exact - M_base) a pair takes: 1 inside, 0 outside, and
    continuous (C1) in the observer's position everywhere but the far cap.

    The radial scale is r_b = REGION_RHO a out to an axial gap of REGION_GAP
    a, and r_b (REGION_GAP a / gap)^REGION_TAPER beyond it; the weight is 1
    for rho <= r_b and falls by a smoothstep to 0 at rho = 2 r_b. A pair at a
    gap of REGION_GAP_MAX a or more takes none.

    Why each part (measured, tests/test_bend_exact_kernel_edge_2494.py):
    * The blend in rho. At rho = a and a small gap the fill's series and the
      exact kernel differ by 9-24 % of the pair's moment (h/a 3 .. 0.3); a
      hard edge there moved Zin by 9e-5 where one pair crossed it. Between a
      and 2a the observer tube overlaps the source tube for equal radii, the
      faceted-abutment case and no other: a parallel wire is at least
      a0 + a off the axis, where the weight is 0 at equal radii.
    * The taper. At theta = 0 the coaxial correction takes EVERY pair of the
      line, at any distance; a region cut at a fixed gap left the pairs past
      it on the series at theta = 0+, a jump (2e-5 of Zin on the gate's
      joint, against 3.8e-5 with no correction). A bound that shrinks with
      the gap takes every such pair for a small enough angle, so the limit
      is the coaxial one, while a curved wire's pairs leave it within a few
      radii (rho ~ d^2 / 2R grows faster than r_b shrinks).
    * The cap. At 16 a the series is within ~1e-5 of the exact kernel per
      pair (it converges as (a/z)^4: 0.26 % at 4 a), so the hard edge there
      is below a printout's resolution."""
    g = np.maximum(gap, REGION_GAP * a)
    r_b = REGION_RHO * a * (REGION_GAP * a / g) ** REGION_TAPER
    w = _smoothstep((2.0 * r_b - rho) / r_b)
    return np.where(gap < REGION_GAP_MAX * a, w, 0.0)


# A search radius's relative margin over the bound it covers: a distance's
# rounding, many orders below it.
REACH_SLACK = 1e-6


def search_reach(seg_h, seg_a):
    """Per source: the distance from its midpoint within which every
    observer with a nonzero weight lies.

    A weighted pair has gap < REGION_GAP_MAX a (the cap) and rho < 2 r_b <=
    2 REGION_RHO a (`region_weight`'s smoothstep is 0 from rho = 2 r_b, and
    r_b <= REGION_RHO a at every gap), a the source's radius. The observer is
    then h/2 + gap from the midpoint along the axis and rho off it, so within
    h/2 + (REGION_GAP_MAX + 2 REGION_RHO) a. REACH_SLACK covers the distance's
    rounding; the cap at the largest bound keeps every source's search inside
    the widest one."""
    seg_h = np.asarray(seg_h, dtype=float)
    seg_a = np.asarray(seg_a, dtype=float)
    bound = 0.5 * seg_h + (REGION_GAP_MAX + 2 * REGION_RHO) * seg_a
    if bound.size == 0:
        return bound
    return np.minimum(bound * (1.0 + REACH_SLACK), float(np.max(bound)))


def _octaves(reach):
    """Indices of `reach` grouped by octave above its smallest value: each
    group's largest entry is under twice any of its others."""
    cls = np.floor(np.log2(reach / float(np.min(reach)))).astype(np.int64)
    order = np.argsort(cls, kind="stable")
    cuts = np.flatnonzero(np.diff(cls[order])) + 1
    return np.split(order, cuts)


def near_pairs(pts, centres, reach, step=4096):
    """Yield ``(i, j)`` chunks, together every (point i, centre j) with
    |pts[i] - centres[j]| <= reach[j], in no particular order.

    Each octave of reach (`_octaves`) is one tree, queried at its largest
    reach, then each hit is held to its centre's own; points go in chunks of
    `step`, so a chunk's hits are those points' neighbours, not a product."""
    from scipy.spatial import cKDTree  # noqa: PLC0415 - geometry-only, on use

    reach = np.asarray(reach, dtype=float)
    if pts.shape[0] == 0 or reach.size == 0:
        return
    trees = [(g, cKDTree(centres[g]), float(np.max(reach[g]))) for g in _octaves(reach)]
    for o0 in range(0, pts.shape[0], step):
        chunk = cKDTree(pts[o0 : o0 + step])
        for g, tree, r in trees:
            hits = chunk.sparse_distance_matrix(tree, r, output_type="ndarray")
            if hits.size == 0:
                continue
            j = g[hits["j"]]
            keep = hits["v"] <= reach[j]
            yield hits["i"][keep].astype(np.int64) + o0, j[keep].astype(np.int64)


def select_pairs(obs_pt, obs_seg, seg_p0, seg_t, seg_h, seg_a, labels, line):
    """``(po, pj, z, rho, w)``: the (observer, source segment) pairs with a
    nonzero region weight, with the observer's axial coordinate from the
    source's start, its distance from the source axis and the weight, in
    (observer, source) order. Candidates come from each source's own reach
    (`search_reach`, `near_pairs`) and are then filtered exactly, so the
    result does not depend on how wide the search was."""
    mid = seg_p0 + 0.5 * seg_h[:, None] * seg_t
    po_l, pj_l = [], []
    for po, pj in near_pairs(obs_pt, mid, search_reach(seg_h, seg_a)):
        d = obs_pt[po] - seg_p0[pj]
        z = dot3(d, seg_t[pj])
        gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
        so = obs_seg[po]
        owned = (labels[so] == labels[pj]) | (line[so] == line[pj])
        keep = (gap < REGION_GAP_MAX * seg_a[pj]) & ~owned
        po_l.append(po[keep])
        pj_l.append(pj[keep])
    if not po_l:
        e = np.zeros(0)
        return np.zeros(0, np.int64), np.zeros(0, np.int64), e, e, e
    po, pj = np.concatenate(po_l), np.concatenate(pj_l)
    d = obs_pt[po] - seg_p0[pj]
    z = dot3(d, seg_t[pj])
    perp = d - z[:, None] * seg_t[pj]
    rho = np.sqrt(dot3(perp, perp))
    gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
    w = region_weight(rho, gap, seg_a[pj])
    sel = w > 0.0
    order = np.lexsort((pj[sel], po[sel]))
    return (
        po[sel][order],
        pj[sel][order],
        z[sel][order],
        rho[sel][order],
        w[sel][order],
    )


def build_plan(geom, seg_a, pts, tans, wts, on_cent, chop=None):
    """The plan for one geometry and testing rule (no wavenumber). `chop`:
    a medium sub-geometry's chopped rows (sorted), or None."""
    seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
    seg_a = np.asarray(seg_a, dtype=float)
    seg_r = seg_p0 + seg_h[:, None] * seg_t
    labels, line = _owner_labels(seg_p0, seg_r, seg_t, seg_a)
    obs_pt, obs_seg, (r_o, r_m, r_W, r_tan, r_s) = _observers(
        geom, pts, tans, wts, on_cent, chop
    )
    po, pj, z, rho, w = select_pairs(
        obs_pt, obs_seg, seg_p0, seg_t, seg_h, seg_a, labels, line
    )
    p = Plan()
    p.w = w
    p.n_pairs = int(po.size)
    p.obs_pt, p.obs_seg = obs_pt, obs_seg
    p.po, p.pj = po, pj
    p.c = -z
    p.h = seg_h[pj]
    # NEC-2 Theory Manual p. 30's surface point: rho' = sqrt(rho^2 + a0^2), a0
    # the OBSERVER's radius; the source's ring keeps its own.
    p.a1 = np.hypot(rho, seg_a[obs_seg[po]])
    p.a2 = seg_a[pj]
    # Rows by observer, wings by segment (CSR), then every (pair, row, wing).
    row_order, row_ptr = _csr(r_o, obs_pt.shape[0])
    wing_seg, wing_sigma = geom["wing_seg"], geom["wing_sigma"]
    wing_rise = geom["wing_rise"]
    e_b, e_s, e_sig, e_rise = [], [], [], []
    for w in (0, 1):
        b = np.flatnonzero(wing_sigma[:, w] != 0)
        e_b.append(b)
        e_s.append(wing_seg[b, w])
        e_sig.append(wing_sigma[b, w])
        e_rise.append(wing_rise[b, w].astype(bool))
    e_b, e_s = np.concatenate(e_b), np.concatenate(e_s).astype(np.int64)
    e_sig, e_rise = np.concatenate(e_sig), np.concatenate(e_rise)
    wing_order, wing_ptr = _csr(e_s, seg_h.size)
    pr, rpos = _expand(row_ptr, po)
    rr = row_order[rpos]
    pw, wpos = _expand(wing_ptr, pj[pr])
    ee = wing_order[wpos]
    t_p = pr[pw]
    rr = rr[pw]
    j = pj[t_p]
    q = e_sig[ee] * np.where(e_rise[ee], 1.0, -1.0) / seg_h[j]
    p.t_p = t_p
    p.t_m = r_m[rr]
    p.t_n = e_b[ee].astype(np.int64)
    p.t_A = r_W[rr] * dot3(r_tan[rr], seg_t[j]) * e_sig[ee]
    p.t_P = r_s[rr] * q
    p.t_rise = e_rise[ee]
    keep = (p.t_A != 0.0) | (p.t_P != 0.0)
    for name in ("t_p", "t_m", "t_n", "t_A", "t_P", "t_rise"):
        setattr(p, name, np.ascontiguousarray(getattr(p, name)[keep]))
    # Each Z entry the terms reach, once: the accumulation's target.
    n_basis = p.n_basis = wing_seg.shape[0]
    p.z_hit, p.z_inv = np.unique(p.t_m * n_basis + p.t_n, return_inverse=True)
    p.u_first, p.u_inv = _dedup(p.c, p.h, p.a1, p.a2)
    # Base-moment windows: consecutive observers, each window's sources the
    # union of its pairs'.
    windows = []
    if po.size:
        bounds = np.searchsorted(
            po, np.arange(0, obs_pt.shape[0] + _WINDOW, _WINDOW), side="left"
        )
        for e0, e1 in zip(bounds[:-1], bounds[1:]):
            if e1 <= e0:
                continue
            obs_u, o_inv = np.unique(po[e0:e1], return_inverse=True)
            src_u, s_inv = np.unique(pj[e0:e1], return_inverse=True)
            windows.append((int(e0), int(e1), obs_u, o_inv, src_u, s_inv))
    p.windows = windows
    p.exact_by_k = OrderedDict()
    return p


def plan_for(geom, seg_a, pts, tans, wts, on_cent, chop=None):
    """`build_plan`'s plan, from the cache when these very inputs were
    planned before. The key is every array the plan reads."""
    if chop is not None and not len(chop):
        chop = None
    if not ENABLED:
        return build_plan(geom, seg_a, pts, tans, wts, on_cent, chop)
    key = (
        _arr_key(geom["seg_p0"]),
        _arr_key(geom["seg_t"]),
        _arr_key(geom["seg_h"]),
        _arr_key(seg_a),
        _arr_key(geom["wing_seg"]),
        _arr_key(geom["wing_sigma"]),
        _arr_key(geom["wing_rise"]),
        _arr_key(np.asarray(geom["grounded_bases"], dtype=np.int64)),
        _arr_key(pts),
        _arr_key(tans),
        _arr_key(wts),
        bool(on_cent),
        None if chop is None else _arr_key(np.asarray(chop, dtype=np.int64)),
    )
    with _LOCK:
        plan = _PLANS.get(key)
        if plan is not None:
            _PLANS.move_to_end(key)
            return plan
    plan = build_plan(geom, seg_a, pts, tans, wts, on_cent, chop)
    with _LOCK:
        _PLANS[key] = plan
        while len(_PLANS) > _PLAN_ENTRIES:
            _PLANS.popitem(last=False)
    return plan


def _dedup(c, h, a1, a2):
    """``(first, inv)``: one pair per quantised (c, h, a1, a2), the first met
    (`_exact_kernel.PointCrossRows`' key: 1e-11 of the largest length and
    radius), and each pair's representative."""
    if c.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e
    q = 1e-11 * float(np.max(h))
    qa = 1e-11 * float(max(np.max(a1), np.max(a2)))
    key = np.ascontiguousarray(
        np.stack(
            [np.round(c / q), np.round(h / q), np.round(a1 / qa), np.round(a2 / qa)],
            -1,
        ).astype(np.int64)
    )
    _u, first, inv = np.unique(
        key.view(np.dtype((np.void, 32))).ravel(),
        return_index=True,
        return_inverse=True,
    )
    return first.astype(np.int64), inv.ravel().astype(np.int64)


def _pair_moments_numpy(c, h, a1, a2, k, nq=_NQ):
    out = np.empty((nq, c.size), dtype=np.complex128)
    for i in range(c.size):
        if a1[i] == a2[i]:
            out[:, i] = _exact_kernel.point_moments(c[i], h[i], a2[i], k, nq)
        else:
            out[:, i] = _exact_kernel.point_moments2(c[i], h[i], a1[i], a2[i], k, nq)
    return out


def pair_moments(c, h, a1, a2, k, nq=_NQ):
    """(nq, P) point moments of K2(.; a1, a2) over each pair's source,
    N_q = int_0^h v^q K2(c + v) dv, q < nq (2 for razor2p's point
    moments, d + 1 for bs2's Galerkin ones): the one-radius exact kernel
    where a1 equals a2. C++ (`bend_exact_kernel_moments`) where built, the
    numpy `_exact_kernel` reference otherwise."""
    c, h, a1, a2 = (np.ascontiguousarray(x, dtype=np.float64) for x in (c, h, a1, a2))
    if np.iscomplexobj(k) and complex(k).imag != 0.0:
        # A lossy medium's k: the numpy reference only, as the coaxial
        # correction's point route (`_exact_kernel.point_accel_serves`).
        return _pair_moments_numpy(c, h, a1, a2, complex(k), nq)
    k = float(np.real(k))
    if not (_HAVE_ACCEL and USE_ACCEL):
        return _pair_moments_numpy(c, h, a1, a2, k, nq)
    out = np.empty((nq, c.size), dtype=np.complex128)
    _acc.bend_exact_kernel_moments(c, h, a1, a2, k, nq, *_rules(), out)
    return out


def exact_moments(plan, k):
    """(2, P) the plan's pairs' exact moments, one evaluation per key, kept
    on the plan for the last few wavenumbers (they depend on nothing else)."""
    key = complex(k)
    with _LOCK:
        held = plan.exact_by_k.get(key) if ENABLED else None
    if held is not None:
        return held
    f = plan.u_first
    vals = pair_moments(plan.c[f], plan.h[f], plan.a1[f], plan.a2[f], k)
    STATS["evaluated"] += int(f.size)
    out = vals[:, plan.u_inv]
    out.flags.writeable = False
    if ENABLED:
        with _LOCK:
            plan.exact_by_k[key] = out
            while len(plan.exact_by_k) > _K_ENTRIES:
                plan.exact_by_k.popitem(last=False)
    return out


def base_moments(solver, plan, geom, seg_a, k, src_lab, obs_rad):
    """(2, P) the fill's own moments on the plan's pairs, through
    `_seg_moments` with the fill's kernel spec, window by window."""
    out = np.empty((_NQ, plan.n_pairs), dtype=np.complex128)
    for e0, e1, obs_u, o_inv, src_u, s_inv in plan.windows:
        solver._checkpoint()
        sub = {
            "seg_p0": geom["seg_p0"][src_u],
            "seg_t": geom["seg_t"][src_u],
            "seg_h": geom["seg_h"][src_u],
            "seg_a": seg_a[src_u],
        }
        ek = None
        if src_lab is not None:
            o = plan.obs_seg[obs_u]
            ek = _EK(
                None,
                src_lab[o],
                src_lab[src_u],
                None if obs_rad is None else obs_rad[o],
            )
        M0, M1 = solver._seg_moments(plan.obs_pt[obs_u], sub, k, ek=ek)
        out[0, e0:e1] = M0[o_inv, s_inv]
        out[1, e0:e1] = M1[o_inv, s_inv]
    return out


def assemble(plan, dM, c_A, c_Phi, Z):
    """Z += the fill algebra on dM (2, P), over the plan's terms."""
    if plan.t_p.size == 0:
        return
    p = plan.t_p
    hj = plan.h[p]
    wp = plan.w[p]
    d0 = wp * dM[0, p]
    d1 = wp * dM[1, p] / hj
    mom = np.where(plan.t_rise, d1, d0 - d1)
    val = (c_A * plan.t_A) * mom - (plan.t_P / c_Phi) * d0
    acc = np.bincount(plan.z_inv, weights=val.real, minlength=plan.z_hit.size)
    acc = acc + 1j * np.bincount(
        plan.z_inv, weights=val.imag, minlength=plan.z_hit.size
    )
    n = plan.n_basis
    if Z.shape != (n, n):
        raise ValueError(f"bend_exact_kernel: Z is {Z.shape}, the plan's basis is {n}")
    Z[plan.z_hit // n, plan.z_hit % n] += acc
