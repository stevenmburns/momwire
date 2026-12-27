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
product rule's error.

The Galerkin moments. Over the observer segment, a fixed composite
Gauss-Legendre rule (`observer_rule`): one panel where the segment is under
two radii, else panels from a radius at each end growing by 2 toward the
middle, where the bent neighbour's joint and the kernel's width sit. With
w the region weight at each (observer node, source) pair,

    dJ[i, j][p, q] = sum_n W_n u_n^p w_nj (N_exact - N_base)_q(u_n),

and dJ is assembled as every off-edge moment table is (`apply`): the
vector term t_i.t_j P_a^T dJ P_b, the scalar term the derivative
polynomials' over the d x d corner.

Reciprocity (momwire#2503). bs2 tests with its expansion functions, so its
operator is symmetric, Z[m, n] = Z[n, m], wherever its kernel is symmetric in
the two points; the split route reads a block by that identity
(`_substructure`). The one-sided table above is not: dJ[i, j] = dJ[j, i]^T
needs K_ij(u, v) = K_ji(v, u), and the model breaks that by construction:

* the kernel: the observer point on its axis stands for its surface ring,
  at rho' = sqrt(rho^2 + a0^2) from the source axis, rho measured from the
  SOURCE's axis. Swapping the roles measures rho from the other axis, and
  at a bend the two differ: at a right-angle joint a node u from the joint
  sees K2(v; sqrt(u^2 + a^2), a), its mirror K2(u; sqrt(v^2 + a^2), a);
  equal only at u = v and in the coaxial limit;
* the weights: the region (rho and the gap from the source), `joint_weight`
  and `inside_weight` are evaluated at observer nodes, so a pair can be
  selected or zeroed one way only.

Measured at the dense matrix, max|dZ - dZ^T| / max|dZ|, on the lone 30 mm
radial of tests/test_feed_break_routes_2407.py, the Sommerfeld head deck of
tests/test_sector_exact_kernel_2407.py and the fixtures B (the loop, N 108)
and D (the 90-degree V, N 48): 0.60, 4.2e-3, 2.8e-3 and 1.0, the same to
three figures for 4, 8, 16 or 32 observer points per panel, so none of it is
quadrature. The weights carry most of it where they act (`joint_weight` and
`inside_weight` at 1: 6.7e-3 lone, 1.1e-3 Sommerfeld), the kernel the rest
(B with every weight, the region's included, at 1: still 2.8e-3). The
asymmetry is the model's, and O(1) at a joint, so it cannot be bounded away;
neither side's reading is the better one, each being the same surface-ring
approximation from one end.

So the correction is the Galerkin projection of the symmetrised kernel,
(K_ij(u, v) + K_ji(v, u)) / 2, weights included: dZ = (dZ_1 + dZ_1^T) / 2,
dZ_1 the one-sided table above. Each node pair adds half its moments to the
UNORDERED segment pair, transposed where the observer is the pair's second
segment, and the assembly adds each term at (m, n) and (n, m) in the same
order, so the correction is symmetric to the bit. Against the one-sided
table, Zin moves by at most 1.3e-7 relative on loop B and 1.6e-4 on the
90-degree V (N 16 to 432), a tenth of what the correction itself moves there
(momwire#2503).

The region, the owner labels and the pair search are razor2p's
(`_bend_exact_kernel.region_weight`, `_owner_labels`, `select_pairs`): the
blend is a property of the kernel, not of the basis, and taking it unchanged
keeps its edge bounds (tests/test_bend_exact_kernel_edge_2494.py). The
correction acts exactly where the coaxial one does, on the free-space block
only: an image pair keeps the fill's kernel, as it does under the coaxial
correction.

Where the model stops. Two weights are bs2's own, because Galerkin
integration reaches the joint of a sharp bend where razor2p's match points
do not: a joint's overlap zone keeps a share that falls from 1 to 0 between
45 and 63 degrees (`joint_weight`, `touching_taper`), and an observer node
deep inside another run's side keeps none (`inside_weight`). Both are 1 for
any bend under 45 degrees (a curved wire's, a 12-gon's), so they leave the
continuity at a zero angle and the loops' answers as they were. At a right
angle and beyond, the correction then moves Zin by less than the off
route's own error, where taken whole it diverged with the mesh.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from . import _bend_exact_kernel as _bek
from ._accel import acc as _acc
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
# A sharp joint's overlap zone keeps the share `touching_taper` gives its bend
# angle (`joint_weight`): all while tan(theta) is at most TAPER_TAN0, none
# from TAPER_TAN1 on.
TAPER_TAN0 = 1.0
TAPER_TAN1 = 2.0
# The plan's geometry passes in C++ (`_accel_bend_bs2.cpp`) where built;
# the numpy reference otherwise (tests switch this to compare the two).
USE_ACCEL = True
_HAVE_ACCEL = _acc is not None and hasattr(_acc, "bend_bs2_2508")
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
    return _grouped_rule(seg_h, seg_a, np.zeros(seg_h.size, dtype=np.int64), None)


def _grouped_rule(seg_h, seg_a, ends, owners):
    """The observer rule of each item (`_panel_breaks` where `owners` is
    None, else `_joint_breaks` toward the shared ends in bit mask `ends`),
    over the segments `owners` (all, in order, where None), computed once
    per shape: the breaks depend on h / a alone (to 1e-9 of it) and scale
    with h. ``(item, u, W)``, items in order, each item's nodes together."""
    h = np.asarray(seg_h if owners is None else seg_h[owners], dtype=float)
    a = np.asarray(seg_a if owners is None else seg_a[owners], dtype=float)
    shape = np.stack([np.round(h / a, 9), ends.astype(float)], -1)
    _k, first, inv = np.unique(shape, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    norm = []
    for f in first:
        hh, aa = float(h[f]), float(a[f])
        if owners is None:
            br = _panel_breaks(hh, aa)
        else:
            br = _joint_breaks(hh, aa, tuple(e for e in (0, 1) if ends[f] & (1 << e)))
        u_g, w_g = _rule(br, NQ_OBS)
        norm.append((u_g / hh, w_g / hh))
    cnt = np.array([norm[g][0].size for g in range(len(norm))], dtype=np.int64)[inv]
    item = np.repeat(np.arange(h.size), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    pos = np.arange(item.size) - start
    width = int(cnt.max()) if cnt.size else 0
    U = np.zeros((len(norm), width))
    Wt = np.zeros((len(norm), width))
    for g, (u_g, w_g) in enumerate(norm):
        U[g, : u_g.size] = u_g
        Wt[g, : w_g.size] = w_g
    gi = inv[item]
    return item, U[gi, pos] * h[item], Wt[gi, pos] * h[item]


def _close_point_pairs(pts, tol):
    """(P, 2) the pairs (p < q) of points within tol of each other, by a
    sort along one fixed oblique direction (no wire is laid along it) and a
    window over the sorted order: the coincident nodes of a wire geometry,
    without scipy (whose import would be most of a small plan's cost)."""
    n = pts.shape[0]
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.array([0.5772156649015329, 0.6180339887498949, 0.5333333333333333])
    d = d / np.sqrt(np.dot(d, d))
    proj = pts @ d
    order = np.argsort(proj, kind="stable")
    ps, xs = proj[order], pts[order]
    out = []
    k = 1
    while k < n:
        live = np.flatnonzero(ps[k:] - ps[:-k] <= tol)
        if live.size == 0:
            break
        diff = xs[live + k] - xs[live]
        hit = live[dot3(diff, diff) <= tol * tol]
        if hit.size:
            out.append(np.stack([order[hit], order[hit + k]], -1))
        k += 1
    if not out:
        return np.zeros((0, 2), dtype=np.int64)
    pr = np.concatenate(out)
    return np.sort(pr, axis=1)


def touching(seg_l, seg_r, seg_h):
    """``(i, j, ends)``: each ordered pair of distinct segments sharing a
    node, and the observer i's shared ends as a bit mask (1 its start, 2 its
    end). Nodes coincide within 1e-9 of the shortest segment."""
    n = seg_h.size
    pts = np.concatenate([seg_l, seg_r])
    tol = 1e-9 * float(np.min(seg_h))
    pr = _close_point_pairs(pts, tol)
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


def _runs(seg_l, seg_t, seg_h, line):
    """Each straight run (the segments of one `line`): its first segment,
    and its extent [lo, hi] along that segment's axis from its start."""
    first = np.full(int(line.max()) + 1, -1, dtype=np.int64)
    first[line[::-1]] = np.arange(line.size)[::-1]
    lo = np.full(first.size, np.inf)
    hi = np.full(first.size, -np.inf)
    f = first[line]
    for end in (seg_l, seg_l + seg_h[:, None] * seg_t):
        zz = dot3(end - seg_l[f], seg_t[f])
        np.minimum.at(lo, line, zz)
        np.maximum.at(hi, line, zz)
    return first, lo, hi


def run_joints(seg_l, seg_t, seg_h, line):
    """The joints between straight runs: ``(A, B, P, cos)`` for every ordered
    pair of runs with an end at a common point P, cos the cosine of the bend
    angle there (1 for a straight continuation, whatever the runs' senses)."""
    first, lo, hi = _runs(seg_l, seg_t, seg_h, line)
    used = np.flatnonzero(first >= 0)
    o, t = seg_l[first[used]], seg_t[first[used]]
    ends = np.concatenate([o + lo[used, None] * t, o + hi[used, None] * t])
    inward = np.concatenate([t, -t])
    run = np.concatenate([used, used])
    tol = 1e-9 * float(np.min(seg_h))
    pr = _close_point_pairs(ends, tol)
    if pr.size:
        pr = pr[run[pr[:, 0]] != run[pr[:, 1]]]
    if pr.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e, np.zeros((0, 3)), np.zeros(0)
    p, q = np.concatenate([pr[:, 0], pr[:, 1]]), np.concatenate([pr[:, 1], pr[:, 0]])
    cos = -dot3(inward[p], inward[q])
    # A joint under 45 degrees takes its whole weight (`touching_taper`):
    # left out, so a curved wire's many shallow joints cost nothing here.
    k = cos < 1.0 / np.sqrt(1.0 + TAPER_TAN0 * TAPER_TAN0)
    return run[p][k], run[q][k], ends[p][k], cos[k]


def joint_weight(pts, oi, pj, joints, seg_a, line):
    """Per (observer node, source) pair: the share of the correction it keeps
    near a joint of the two segments' runs. Within the overlap zone of a joint
    bent by theta (node within l = (a0 + b) tan(theta / 2) of it, a smoothstep
    over the next a0) the weight is `touching_taper(tan theta)`; beyond it, 1.

    The zone is where the observer's ring can reach into the other run's
    tube: the two tubes' surfaces meet a tan(theta / 2) from the joint at
    equal radii, and a node's ring reaches a0 further. Past about 55 degrees
    the model there stops being an answer (`touching_taper`), and at a sharp
    joint of fine segments the zone spans many pairs, not only the touching
    one (momwire#2497: at a 120-degree bend fed at the joint, taking the
    touching pair alone out left the on route 25 omega eps0 a above the off
    route and still moving with the mesh)."""
    ja, jb, jp, jc = joints
    out = np.ones(oi.size)
    if ja.size == 0 or oi.size == 0:
        return out
    n_line = int(line.max()) + 1
    jkey = ja * n_line + jb
    order = np.argsort(jkey, kind="stable")
    jkey = jkey[order]
    key = line[oi] * n_line + line[pj]
    left = np.searchsorted(jkey, key, "left")
    right = np.searchsorted(jkey, key, "right")
    a0, b = seg_a[oi], seg_a[pj]
    for k in range(int(np.max(right - left, initial=0))):
        has = left + k < right
        if not np.any(has):
            break
        idx = np.flatnonzero(has)
        jj = order[left[idx] + k]
        c = jc[jj]
        tan = np.where(
            c > 0.0,
            np.sqrt(np.maximum(0.0, 1.0 - c * c)) / np.where(c > 0.0, c, 1.0),
            np.inf,
        )
        half = np.sqrt(np.maximum(0.0, 1.0 - c) / np.maximum(1e-300, 1.0 + c))
        zone = 0.5 * (a0[idx] + b[idx]) * half
        d = pts[idx] - jp[jj]
        dn = np.sqrt(dot3(d, d))
        near = _bek._smoothstep((zone + a0[idx] - dn) / a0[idx])
        m = 1.0 - (1.0 - touching_taper(tan)) * near
        out[idx] = np.minimum(out[idx], m)
    return out


def touching_taper(tan):
    """The share of the correction a joint's overlap zone keeps, in the
    joint's bend angle: 1 to tan(theta) = 1 (45 degrees), a cos^2 ramp to 0
    at tan(theta) = 2 (63.4 degrees).

    Why (momwire#2497, measured on one bend fed at its joint, a = 1 cm,
    h/a 1.0, 0.35, 0.12). Near the joint the observer's surface ring overlaps
    the other run's tube over u < a tan(theta): a sliver near a straight
    continuation, a radius at 45 degrees, unbounded at a right angle. There
    the ring-kernel model (rho' from the source axis) counts a surface inside
    the other conductor, and past some angle it stops being an answer. The
    junction and one-polyline spellings of the same geometry must converge
    together; with the zone taken whole they part at h/a 0.12 by 1.2 omega
    eps0 a at 30 degrees, 3.0 at 45, 6.7 at 60 and 42 at 90, the touching
    pair's share growing as 1/cos(theta), and at 120 degrees both diverge
    with the mesh where the off route settles. With the zone left out they
    part by about 4.6 at any angle (the off route's own jump at a joint), so
    the crossover is near 55 degrees and the ramp straddles it."""
    x = np.clip(
        (np.asarray(tan, dtype=float) - TAPER_TAN0) / (TAPER_TAN1 - TAPER_TAN0),
        0.0,
        1.0,
    )
    return np.cos(0.5 * np.pi * x) ** 2


def inside_reach(seg_h, seg_a):
    """The distance from a segment's midpoint within which `inside_weight`
    takes that segment: 0.5 max(h) + 3 max(a), deck-wide. A node inside a
    run's side is within h/2 + a0 + b of the midpoint of the run's segment
    beside it, under this; on a stepped run the weight is the least over
    every segment of the run this finds, b each one's own."""
    return 0.5 * float(np.max(seg_h)) + 3.0 * float(np.max(seg_a))


def _run_spans(seg_l, seg_t, seg_h, seg_a, own, line, first):
    """``(centre, reach, run, b_run)``: spans covering each run's extent [lo, hi] on
    its own axis (`_runs`' frame), and per span the distance from its centre
    within which every node with a weight under 1 from that run lies.

    The spans are each segment's interval and each opening between two
    intervals consecutive in lo, which together cover [lo, hi] whatever the
    run's segments overlap or leave open (two collinear wires apart). A node
    with weight under 1 is inside [lo, hi] axially, so over some span of
    half-length l, and under a0 + b_max (the run's largest radius) off the
    axis, so within l + max(a0) + b_max of that span's centre. b_run: each
    run's largest radius."""
    f = first[line]
    z0 = dot3(seg_l - seg_l[f], seg_t[f])
    z1 = dot3(seg_l + seg_h[:, None] * seg_t - seg_l[f], seg_t[f])
    s0, s1 = np.minimum(z0, z1), np.maximum(z0, z1)
    order = np.lexsort((s0, line))
    run, s0, s1 = line[order], s0[order], s1[order]
    gap = (run[1:] == run[:-1]) & (s0[1:] > s1[:-1])
    run = np.concatenate([run, run[1:][gap]])
    lo = np.concatenate([s0, s1[:-1][gap]])
    hi = np.concatenate([s1, s0[1:][gap]])
    b_run = np.zeros(first.size)
    np.maximum.at(b_run, line, seg_a)
    a0 = float(np.max(seg_a[own]))
    r = first[run]
    centre = seg_l[r] + (0.5 * (lo + hi))[:, None] * seg_t[r]
    reach = (0.5 * (hi - lo) + a0 + b_run[run]) * (1.0 + _bek.REACH_SLACK)
    return centre, reach, run.astype(np.int64), b_run


def inside_weight(pts, own, seg_l, seg_t, seg_h, seg_a, labels, line):
    """Per observer node: 1 less its depth inside ANOTHER conductor's side.

    A node is inside a straight run's side (the segments of one `line`,
    `_bend_exact_kernel._owner_labels`) when it is at least a0 (its own
    radius) inside the run's length and its ring overlaps the run's
    cross-section whole (rho <= a0 from the axis); the weight is 0 there,
    1 beyond the run's ends or clear of it (rho >= a0 + b), smoothstep in
    each between, and the smallest over every run near the node that its
    own segment does not share a label or a line with.

    Why. Past a right angle (a fold, a V's apex under 90 degrees) the
    observer near the apex sits inside the other leg, alongside segments
    of it, the overlap `touching_taper` measures at the joint, now over the
    bend's farther pairs. The ring-kernel model counts a surface inside
    the other conductor there, and the measurement says it stops being an
    answer (momwire#2497): at a 120-degree bend, fed at the joint, the on
    route moved 15 to 30 omega eps0 a further with each threefold mesh
    where the off route settled within 5; leaving out the nodes within a
    radius of the apex brought it back beside the off route. A node beyond
    every other segment's ends (any bend to a right angle, and the straight
    continuation) is untouched, so the coaxial limit is kept."""
    out = np.ones(pts.shape[0])
    if pts.shape[0] == 0:
        return out
    first, lo, hi = _runs(seg_l, seg_t, seg_h, line)
    sp_c, sp_r, sp_run, b_run = _run_spans(seg_l, seg_t, seg_h, seg_a, own, line, first)
    by_line = np.argsort(line, kind="stable")
    line_ptr = np.zeros(first.size + 1, dtype=np.int64)
    np.add.at(line_ptr, line + 1, 1)
    line_ptr = np.cumsum(line_ptr)
    mid = seg_l + 0.5 * seg_h[:, None] * seg_t
    reach = inside_reach(seg_h, seg_a)
    if _HAVE_ACCEL and USE_ACCEL:
        return _acc.bend_bs2_inside(
            pts,
            own,
            seg_l,
            seg_t,
            seg_h,
            seg_a,
            labels,
            line,
            first,
            lo,
            hi,
            sp_c,
            sp_r,
            sp_run,
            b_run,
            line_ptr,
            by_line,
            reach,
        )
    for q, s in _bek.near_pairs(pts, sp_c, sp_r):
        # One (node, run) per run near it, kept where the node is inside the
        # run's extent and within a0 + its largest b of the axis.
        L = sp_run[s]
        key = np.unique(q * first.size + L)
        q, L = key // first.size, key % first.size
        o = own[q]
        r = first[L]
        d = pts[q] - seg_l[r]
        z = dot3(d, seg_t[r])
        perp = d - z[:, None] * seg_t[r]
        rho = np.sqrt(dot3(perp, perp))
        a0 = seg_a[o]
        depth = np.minimum(z - lo[L], hi[L] - z)
        live = (line[o] != L) & (depth > 0.0) & (a0 + b_run[L] - rho > 0.0)
        q, L, o, rho, a0, depth = (x[live] for x in (q, L, o, rho, a0, depth))
        # The weight is the least over the run's segments within
        # `inside_reach`, b each segment's own (a stepped run's differ).
        which, pos = _bek._expand(line_ptr, L)
        j = by_line[pos]
        dm = pts[q[which]] - mid[j]
        keep = (
            (labels[o[which]] != labels[j])
            & (line[o[which]] != line[j])
            & (dot3(dm, dm) <= reach * reach)
        )
        which, j = which[keep], j[keep]
        a0w, b = a0[which], seg_a[j]
        m = 1.0 - _bek._smoothstep(depth[which] / a0w) * _bek._smoothstep(
            (a0w + b - rho[which]) / b
        )
        np.minimum.at(out, q[which], m)
    return out


def select_pairs(pts, own, seg_l, seg_t, seg_h, seg_a, labels, line):
    """`_bend_exact_kernel.select_pairs`, the same pairs in the same order:
    C++ (`bend_bs2_select`) where built, razor2p's numpy otherwise."""
    if _HAVE_ACCEL and USE_ACCEL:
        return _acc.bend_bs2_select(
            pts,
            own,
            seg_l,
            seg_t,
            seg_h,
            seg_a,
            labels,
            line,
            _bek.search_reach(seg_h, seg_a),
            _bek.REGION_RHO,
            _bek.REGION_GAP,
            _bek.REGION_TAPER,
            _bek.REGION_GAP_MAX,
        )
    return _bek.select_pairs(pts, own, seg_l, seg_t, seg_h, seg_a, labels, line)


def _touching_pairs(seg_l, seg_r, seg_t, seg_h, seg_a, labels, line, joints):
    """The touching pairs' (observer node, source) pairs on the touching
    rule, as `_bend_exact_kernel.select_pairs` returns them, with each
    node's segment, coordinate and weight."""
    ti, tj, mask = touching(seg_l, seg_r, seg_h)
    owned = (labels[ti] == labels[tj]) | (line[ti] == line[tj])
    ti, tj, mask = ti[~owned], tj[~owned], mask[~owned]
    if ti.size == 0:
        e = np.zeros(0)
        ei = np.zeros(0, dtype=np.int64)
        return ei, ei, e, e, e, e, e, (ti, tj)
    item, u, W = _grouped_rule(seg_h, seg_a, mask, ti)
    oi, pj = ti[item], tj[item]
    d = seg_l[oi] + u[:, None] * seg_t[oi] - seg_l[pj]
    z = dot3(d, seg_t[pj])
    perp = d - z[:, None] * seg_t[pj]
    rho = np.sqrt(dot3(perp, perp))
    gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
    w = _bek.region_weight(rho, gap, seg_a[pj])
    node = seg_l[oi] + u[:, None] * seg_t[oi]
    w = w * inside_weight(node, oi, seg_l, seg_t, seg_h, seg_a, labels, line)
    w = w * joint_weight(node, oi, pj, joints, seg_a, line)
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
        "flip",
        "n_sp",
        "si",
        "sj",
        "td",
        "basis",
        "Pw",
        "dP",
        "n_basis",
        "terms",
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
    # One int64 per row (a multiplicative mix of the five), sorted; rows
    # whose mixes collide but differ are told apart by the full key, so the
    # result is the five-column unique's whatever the mix does.
    mix = np.zeros(key.shape[0], dtype=np.uint64)
    for col in range(5):
        mix = (mix ^ key[:, col].astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
    _u, first, inv = np.unique(mix, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(key[first[inv]], key):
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


def has_pairs(seg_l, seg_r, tangents, seg_a):
    """Whether `build_plan` would select any pair on this geometry (no basis,
    no moments), as `_selected` decides it without the weights it does not
    need: a plain pair is selected whatever its weight unless its segments
    touch, a touching pair where its weight is nonzero. So the plain search
    decides, unless every pair it finds touches."""
    seg_l, seg_r, tangents, seg_a, seg_h, labels, line = _segments(
        seg_l, seg_r, tangents, seg_a
    )
    o_seg, o_u, _o_W = observer_rule(seg_h, seg_a)
    o_pt = seg_l[o_seg] + o_u[:, None] * tangents[o_seg]
    po, pj = select_pairs(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)[:2]
    if po.size:
        ti, tj, _mask = touching(seg_l, seg_r, seg_h)
        owned = (labels[ti] == labels[tj]) | (line[ti] == line[tj])
        n_seg = seg_h.size
        key = ti[~owned] * n_seg + tj[~owned]
        if not np.all(np.isin(o_seg[po] * n_seg + pj, key)):
            return True
    joints = run_joints(seg_l, tangents, seg_h, line)
    t_i = _touching_pairs(seg_l, seg_r, tangents, seg_h, seg_a, labels, line, joints)[0]
    return t_i.size > 0


def _segments(seg_l, seg_r, tangents, seg_a):
    """The geometry as float arrays, the lengths, and the owner labels."""
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    d_vec = seg_r - seg_l
    seg_h = np.sqrt(dot3(d_vec, d_vec))
    labels, line = _bek._owner_labels(seg_l, seg_r, tangents, seg_a)
    return seg_l, seg_r, tangents, seg_a, seg_h, labels, line


def _selected(seg_l, seg_r, tangents, seg_a):
    """The plan's (observer node, source) pairs: ``(oi, pj, u, W, z, rho, w,
    seg_h, tangents, seg_a)``."""
    seg_l, seg_r, tangents, seg_a, seg_h, labels, line = _segments(
        seg_l, seg_r, tangents, seg_a
    )
    n_seg = seg_h.size
    joints = run_joints(seg_l, tangents, seg_h, line)
    o_seg, o_u, o_W = observer_rule(seg_h, seg_a)
    o_pt = seg_l[o_seg] + o_u[:, None] * tangents[o_seg]
    po, pj, z, rho, w = select_pairs(
        o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line
    )
    # A node's weight is its own (`inside_weight`): taken at the paired nodes.
    node, at = np.unique(po, return_inverse=True)
    inside = inside_weight(
        o_pt[node], o_seg[node], seg_l, tangents, seg_h, seg_a, labels, line
    )
    w = w * inside[at.ravel()]
    w = w * joint_weight(o_pt[po], o_seg[po], pj, joints, seg_a, line)
    # A touching pair's kernel peaks at the shared node: it takes the
    # touching rule, graded toward it, in place of the plain one.
    t_i, t_j, t_u, t_W, t_z, t_rho, t_w, (ti, tj) = _touching_pairs(
        seg_l, seg_r, tangents, seg_h, seg_a, labels, line, joints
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
    return oi, pj, u, W, z, rho, w, seg_h, tangents, seg_a


def build_plan(seg_l, seg_r, tangents, seg_a, supp_seg, polys):
    oi, pj, u, W, z, rho, w, seg_h, tangents, seg_a = _selected(
        seg_l, seg_r, tangents, seg_a
    )
    n_seg = seg_h.size
    nd = polys.shape[2]
    p = Plan()
    p.nd = nd
    p.n_pairs = int(oi.size)
    p.c = -z
    p.h = seg_h[pj]
    p.a0 = seg_a[oi]
    # NEC-2 Theory Manual p. 30's surface point, a0 the OBSERVER's radius.
    p.a1 = np.hypot(rho, p.a0)
    p.b = seg_a[pj]
    # Reciprocity (momwire#2503, the module docstring): each node pair adds
    # half its moments to the UNORDERED segment pair, transposed where the
    # observer is the pair's second segment, and the assembly writes both
    # orientations.
    p.Wu = 0.5 * (W * w)[:, None] * u[:, None] ** np.arange(nd)
    p.flip = (oi > pj).astype(np.int8)
    sp_key = np.minimum(oi, pj) * n_seg + np.maximum(oi, pj)
    sp, p.sp_inv = np.unique(sp_key, return_inverse=True)
    p.sp_inv = p.sp_inv.ravel()
    p.n_sp = int(sp.size)
    p.si, p.sj = sp // n_seg, sp % n_seg
    p.td = dot3(tangents[p.si], tangents[p.sj])
    # Per segment its (basis, polynomial) wings and their derivatives, the
    # assembly's other input (`apply`).
    p.basis, p.Pw = _seg_wings(supp_seg, polys, n_seg)
    p.dP = np.zeros_like(p.Pw)
    p.dP[:, :, : nd - 1] = p.Pw[:, :, 1:] * np.arange(1, nd)
    p.n_basis = int(supp_seg.shape[0])
    p.terms = None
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
    """(n_sp, nd, nd) dJ over the plan's unordered segment pairs (si, sj),
    the first index si's polynomial power: a node on sj adds its table
    transposed (the numpy reference's first half; `apply` does it in C++
    where built)."""
    nd = plan.nd
    dJ = np.empty((plan.n_sp, nd, nd), dtype=np.complex128)
    flip = plan.flip.astype(bool)
    for p in range(nd):
        for q in range(nd):
            val = np.where(flip, plan.Wu[:, q] * dN[p], plan.Wu[:, p] * dN[q])
            dJ[:, p, q] = np.bincount(
                plan.sp_inv, weights=val.real, minlength=plan.n_sp
            ) + 1j * np.bincount(plan.sp_inv, weights=val.imag, minlength=plan.n_sp)
    return dJ


def _terms(plan):
    """The numpy reference's assembly terms, built on first use: every
    (observer wing, source wing) of every segment pair, the vector term's
    (d+1)^2 coefficients and the scalar term's (the derivative polynomials',
    zero-padded), and each term's Z entry."""
    if plan.terms is not None:
        return plan.terms
    nd = plan.nd
    E = plan.basis.shape[1]
    ea, eb = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    ea, eb = ea.ravel(), eb.ravel()
    t_sp = np.repeat(np.arange(plan.n_sp), ea.size)
    t_a = np.tile(ea, plan.n_sp)
    t_b = np.tile(eb, plan.n_sp)
    si, sj = plan.si[t_sp], plan.sj[t_sp]
    m = plan.basis[si, t_a]
    n = plan.basis[sj, t_b]
    keep = (m >= 0) & (n >= 0)
    t_sp, t_a, t_b, si, sj, m, n = (x[keep] for x in (t_sp, t_a, t_b, si, sj, m, n))
    pa, pb = plan.Pw[si, t_a], plan.Pw[sj, t_b]
    dpa, dpb = plan.dP[si, t_a], plan.dP[sj, t_b]
    t_A = (plan.td[t_sp][:, None, None] * pa[:, :, None] * pb[:, None, :]).reshape(
        t_sp.size, nd * nd
    )
    t_P = (dpa[:, :, None] * dpb[:, None, :]).reshape(t_sp.size, nd * nd)
    z_hit, z_inv = np.unique(m * plan.n_basis + n, return_inverse=True)
    plan.terms = (t_sp, t_A, t_P, z_hit, z_inv.ravel())
    return plan.terms


def entries(plan, dN, omega, eps, mu):
    """``(rows, cols, values)``: `apply`'s addends as sparse entries of the
    full n x n matrix, one per (row, col), by the numpy reference: each
    segment pair's terms at (m, n) and at (n, m), so the entries are
    symmetric (momwire#2503)."""
    n = plan.n_basis
    cA, cP = 1j * omega * mu, 1.0 / (1j * omega * eps)
    dJ = segment_moments(plan, dN)
    t_sp, t_A, t_P, z_hit, z_inv = _terms(plan)
    D = dJ.reshape(plan.n_sp, -1)[t_sp]
    val = cA * np.einsum("tk,tk->t", t_A, D) + cP * np.einsum("tk,tk->t", t_P, D)
    acc = np.bincount(z_inv, weights=val.real, minlength=z_hit.size)
    acc = acc + 1j * np.bincount(z_inv, weights=val.imag, minlength=z_hit.size)
    rows, cols = z_hit // n, z_hit % n
    key, inv = np.unique(
        np.concatenate([rows * n + cols, cols * n + rows]), return_inverse=True
    )
    inv = inv.ravel()
    both = np.concatenate([acc, acc])
    out = np.bincount(inv, weights=both.real, minlength=key.size)
    out = out + 1j * np.bincount(inv, weights=both.imag, minlength=key.size)
    return key // n, key % n, out


def apply(plan, dN, omega, eps, mu, Z, row_of=None):
    """Z += the off-edge assembly of the plan's pairs: dJ over each unordered
    segment pair, then for each (wing a of si, wing b of sj) the vector term
    jwmu t_i.t_j P_a^T dJ P_b plus the scalar term 1/(jw eps) dP_a^T dJ dP_b,
    added at (m, n) and at (n, m) (momwire#2503).
    `row_of`: an observer restriction's row map (-1 for a row not held).
    C++ (`bend_bs2_assemble`) where built, the numpy reference otherwise."""
    if plan.n_sp == 0:
        return
    n = plan.n_basis
    if row_of is None and Z.shape != (n, n):
        raise ValueError(f"bend_exact_kernel: Z is {Z.shape}, the basis is {n}")
    cA, cP = 1j * omega * mu, 1.0 / (1j * omega * eps)
    if _HAVE_ACCEL and USE_ACCEL and Z.dtype == np.complex128:
        rmap = np.zeros(0, dtype=np.int64) if row_of is None else np.asarray(row_of)
        _acc.bend_bs2_assemble(
            plan.sp_inv,
            plan.flip,
            plan.Wu,
            np.ascontiguousarray(dN),
            plan.si,
            plan.sj,
            plan.td,
            plan.basis,
            plan.Pw,
            plan.dP,
            complex(cA),
            complex(cP),
            rmap,
            Z,
        )
        return
    rows, cols, acc = entries(plan, dN, omega, eps, mu)
    if row_of is not None:
        r = np.asarray(row_of)[rows]
        keep = r >= 0
        rows, cols, acc = r[keep], cols[keep], acc[keep]
    Z[rows, cols] += acc
