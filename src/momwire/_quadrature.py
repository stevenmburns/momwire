"""Gauss-Legendre rules, frozen to the bit, and cached.

`numpy.polynomial.legendre.leggauss(n)` finds its nodes by an eigensolve of
the Jacobi companion matrix (LAPACK), then polishes them with one Newton
step. Its last bits therefore depend on the host's LAPACK build: CI's macOS
arm64 lane returns a different order-12 rule from Linux x86_64. A reference
that a second implementation (the C++ standalone path, momwire#1479) must
match bit for bit cannot depend on that, so every order 1..`_leggauss_table.
N_MAX` is read from a frozen table instead of computed.

The table was generated from numpy on Linux x86_64 (Skylake; Haswell and
Rocketlake agree), so on that platform nothing moves: every tabled rule is
numpy's own, bit for bit (`tests/test_leggauss_table.py` asserts it). On
macOS the tabled rules are now Linux's, which DOES move bits there, by the
eigensolver's last-ulp disagreement.

Orders beyond the table fall back to numpy, deliberately: no deterministic
algorithm reproduces numpy's eigensolve-then-one-Newton-step bits on Linux
(a Newton iteration on the Legendre recurrence converges to the same nodes
only to within an ulp or two), so generating them would move Linux results
for those orders, while the fallback keeps Linux exact and only leaves them
platform-dependent. No order momwire requests by default, or through any of
its ladders and tiers, reaches the fallback; a caller that wants a larger
order deterministically can regenerate the table with a larger `--max`.

Memoized on `n`, because the kernels ask for the same handful of orders
hundreds of times per swept solve. The cached arrays are read-only so a
shared entry can never be mutated by a caller; every kernel here only reads
them (e.g. ``0.5 * (xi + 1)``), which allocates fresh arrays.
"""

import os
from functools import lru_cache

import numpy as np

from ._vec3 import norm3


def _from_half(n, xs, ws):
    """The full ``n``-point rule from its non-negative half (space-separated
    hex floats). numpy symmetrises exactly (``x = (x - x[::-1]) / 2``, ``w = (w + w[::-1])
    / 2``), so the lower half is the upper's mirror image to the bit."""
    xh = np.array([float.fromhex(v) for v in xs.split()], dtype=np.float64)
    wh = np.array([float.fromhex(v) for v in ws.split()], dtype=np.float64)
    m = n // 2
    x = np.concatenate([-xh[::-1][:m], xh])
    w = np.concatenate([wh[::-1][:m], wh])
    return x, w


@lru_cache(maxsize=None)
def _leggauss_cached(n: int):
    from ._leggauss_table import HALVES

    if n in HALVES:
        xi, w = _from_half(n, *HALVES[n])
    else:
        xi, w = np.polynomial.legendre.leggauss(n)
    xi.setflags(write=False)
    w.setflags(write=False)
    return xi, w


def leggauss(n):
    """The ``n``-point Gauss-Legendre rule on [-1, 1]: numpy's Linux x86_64
    `leggauss` frozen to the bit for the tabled orders (see the module
    docstring). Returns read-only `(nodes, weights)` arrays — do not mutate;
    derive new arrays instead."""
    return _leggauss_cached(int(n))


def remainder_qp(obs_pts, src_l, src_r, ground_z, base, cap, c):
    """The Sommerfeld remainder's source order, keyed to grazing height.

    momwire#510 for razor, momwire#631 for bspline — one rule, because it is
    a statement about GEOMETRY and not about either formulation. Both trunks
    lay a single Gauss rule of one order over every source segment, and both
    constructors default it low on the premise that the remainder field is
    "smooth on the scale of a segment". That premise is true wherever either
    unit was gated and false at grazing: when an observer sits almost
    directly over a source segment's IMAGE, the projected remainder carries a
    spike of width ~R_min in a segment of length `len`, and a handful of
    points cannot see a feature of relative width R_min/len.

    So the order is keyed to the geometry the same way momwire#443 keyed the
    interpolation grid to its boundary layer: `ceil(c · len / R_min)`, with
    `R_min` the nearest any observer comes to the segment's mirror, clipped
    below by `base` and above by `cap`.

    `cap` and `c` are REQUIRED rather than defaulted from module constants:
    each trunk owns its own, a default argument would bind whichever module
    this lives in at import time, and the gate that pins pre-#510 behaviour
    patches its trunk's constant and must still be able to move it.

    Two properties matter as much as the rule.

    **A deck with nothing grazing is bit-identical.** Every ratio comes out
    below 1 and the clip returns `base` exactly, so the order is the number
    it always was and no shipped gate moves. That is why this is a
    max-with-base rather than a replacement.

    **The cap is a real limit, not a formality.** The order is one scalar for
    the whole fill, so a single grazing pair raises it for every source
    segment; the cap is what stops one wire in a large model multiplying the
    remainder's cost without bound. A deck grazing enough to need more than
    `cap` is served MORE accurately than before but not to the binary.
    `remainder_qp_pairs` below is the same rule evaluated per observer/source
    segment pair (momwire#1189), which removes that coupling for any trunk
    that can fill pairs at different orders; this scalar is its maximum.
    """
    src_l = np.asarray(src_l, dtype=float)
    src_r = np.asarray(src_r, dtype=float)
    obs = np.asarray(obs_pts, dtype=float)
    if src_l.size == 0 or obs.size == 0:
        return int(base)

    # The mirror of each source segment, which is what an observer's distance
    # to the remainder's singular ridge is measured against.
    mir_l, mir_r = src_l.copy(), src_r.copy()
    mir_l[:, 2] = 2.0 * ground_z - src_l[:, 2]
    mir_r[:, 2] = 2.0 * ground_z - src_r[:, 2]

    d = mir_r - mir_l
    dd = np.einsum("ij,ij->i", d, d)
    lengths = norm3(src_r - src_l)

    # O(N) short-circuit before the O(N) numpy passes below, so a deck with
    # nothing near the plane pays nothing for a rule that cannot fire on it.
    # An observer sits at z_o and a mirror point at 2·ground_z - z_s, so their
    # separation is at least (z_o - ground_z) + (z_s - ground_z) >= 2·h_min,
    # giving worst <= max(len) / (2·h_min). When even that bound asks for no
    # more than `base` the clip would return `base` exactly, so this returns
    # the same integer the loop would — it is a speed path, not a policy.
    h_min = min(
        float(np.min(src_l[:, 2] - ground_z)), float(np.min(src_r[:, 2] - ground_z))
    )
    h_min = min(h_min, float(np.min(obs[:, 2] - ground_z)))
    if h_min > 0.0:
        bound = float(np.max(lengths)) / (2.0 * h_min)
        if int(np.ceil(c * bound)) <= int(base):
            return int(base)

    worst = 0.0
    # Per source segment rather than one (n_obs, n_src, 3) array: the observer
    # axis is a quadrature-point set, so the dense form is n_obs·n_src·3 and
    # would be hundreds of MB on a large deck for a number that is only used
    # to pick an integer.
    for j in range(src_l.shape[0]):
        if lengths[j] <= 0.0:
            continue
        ap = obs - mir_l[j]
        if dd[j] > 0.0:
            t_raw = ap @ d[j] / dd[j]
            t = np.clip(t_raw, 0.0, 1.0)
            closest = mir_l[j] + t[:, None] * d[j]
            # BROADSIDE approaches only. The spike this rule exists for is an
            # observer sitting ACROSS a source segment's image at a small
            # perpendicular offset — a feature of width R_min in a segment of
            # length `len`. When the perpendicular foot falls off the end of
            # the mirror the observer is approaching END-ON instead, along the
            # segment's own axis, and that is ordinary integrable 1/R
            # behaviour with no narrow feature to resolve.
            #
            # The distinction is not academic: a vertical wire ENDING in the
            # plane has a collinear mirror, so its lowest quadrature node sits
            # a hair from the mirror's endpoint and the raw ratio reads ~30.
            # Raising the order there is worse than useless — it walks the
            # nodes toward the plane, where the remainder is singular and the
            # interpolation grid is at the edge of its band — and it moved
            # four shipped contact gates when this guard was missing. It is
            # also why momwire#510's own account of contact ("the image is
            # collinear and there is no spike to miss") is exactly right.
            interior = (t_raw > 0.0) & (t_raw < 1.0)
            if not interior.any():
                continue
            r_min = float(np.min(norm3(obs[interior] - closest[interior])))
        else:
            continue  # a degenerate mirror has no broadside to approach
        if r_min <= 0.0:
            return int(cap)
        worst = max(worst, float(lengths[j]) / r_min)

    need = int(np.ceil(c * worst)) if worst > 0.0 else 0
    return int(min(max(int(base), need), int(cap)))


def remainder_fill_order(obs_pts, src_l, src_r, ground_z, k, base, *, lower, ratio):
    """The order the Sommerfeld remainder's dense fill runs at: `lower` when
    every segment is short against the remainder's shortest length scale,
    else `base` (momwire#2187).

    The mirror of `remainder_qp`'s short-circuit. That bound reads the same
    two numbers, the longest segment `L` and the lowest point `h_min` above
    the plane (endpoints and observer nodes alike), and an observer is at
    least `2·h_min` from any source's mirror, so `R'_min >= 2·h_min`. The
    raise asks whether some pair might need MORE than `base`; this asks
    whether every pair is certain to need less. The order drops only when

        ratio · L <= min(lambda, 2·h_min),    lambda = 2·pi / |k|

    which by itself puts the raise's bound, `4 · L / (2·h_min)`, under 1, so
    a deck that is lowered never lists a raised pair.

    Why those two lengths. The remainder F varies on the image distance R'
    (its near-image structure) and on the wavelength (its phase). The
    q-point Gauss error over a segment is
    `L^(2q+1) (q!)^4 / ((2q+1) ((2q)!)^3)` times the 2q-th derivative of the
    integrand `f·F`, f the basis piece; at q = 2 that is
    `L^5 / 4320 · (f F)''''`. bs2's pieces have second derivatives
    `(1, -2, 1) / L^2` across a basis's three segments, so the leading
    `6 f'' F''` terms cancel to a second difference of F'' and the basis
    error goes as `(L / l)^4` in the wire interior (as `(L / l)^2` at a free
    end, where the cancellation is one-sided), l the shorter of R' and the
    wavelength. So drift falls steeply with `L / l`, and that one ratio is
    what the threshold is stated in.

    `ratio` is measured, not derived, because Z_in sums the error over every
    pair at a weight the ground sets. q = 2 against q = 3, same build,
    |dZ_in| / |Z_in| (momwire#2187; soil eps_r / sigma, 13 / 0.005 unless
    named):

        deck (14 MHz unless named)           L/(2h_min)  L/lambda  drift
        dipole lambda/8 up, 801 segs, 5/1e-4  1/400       1/1600    9.0e-11
        same, 1601 segments                   1/800       1/3200    2.5e-11
        dipole lambda/4 up, 801 segs, 3/1e-3  1/800       1/1600    2.1e-11
        dipole 5 lambda up, 21 segments       1/4200      1/20      2.0e-10
        dipole 5 lambda up, 41 segs, 5/1e-4   1/8400      1/40      1.6e-11
        the fan (catalog, 24.5-29.4 MHz)      1/1700      1/1500    2.8e-12
        vertical32 (radials 0.3 m up)         1/2.3       1/160     1.3e-7

    At 1/400 the worst lands within 1.1x of the 1e-10 bar; 800 holds every
    deck measured to 2.5e-11 or less. A pair-by-pair version (lower the far
    pairs, keep the near ones at `base` through the raise's correction) was
    measured and does not pay: on vertical32, keeping every pair within 32
    segment lengths of an image at q = 3 still drifts 2e-8, and each kept
    pair costs the correction ~11x what lowering one saves.

    `lower` is returned only from the order the table was measured at,
    `base == lower + 1`. Any other base is a caller's explicit order and is
    served as asked.
    """
    base = int(base)
    k = abs(complex(k))
    if base != int(lower) + 1 or not (k > 0.0) or not (ratio > 0.0):
        return base
    src_l = np.asarray(src_l, dtype=float)
    src_r = np.asarray(src_r, dtype=float)
    obs = np.asarray(obs_pts, dtype=float)
    if src_l.size == 0 or obs.size == 0:
        return base
    # `remainder_qp`'s h_min and max(lengths), computed the same way
    h_min = min(
        float(np.min(src_l[:, 2] - ground_z)), float(np.min(src_r[:, 2] - ground_z))
    )
    h_min = min(h_min, float(np.min(obs[:, 2] - ground_z)))
    if not (h_min > 0.0):
        return base
    l_max = float(np.max(norm3(src_r - src_l)))
    if float(ratio) * l_max <= min(2.0 * np.pi / k, 2.0 * h_min):
        return int(lower)
    return base


# Which route `remainder_qp_per_source` took: "cpp" calls, and the sources the
# scan left to the loop as "unsure". Read by the tests; never reset here.
_QP_PER_SOURCE_ROUTES = {"cpp": 0, "unsure": 0}


def remainder_qp_per_source(obs_pts, src_l, src_r, ground_z, base, cap, c):
    """`remainder_qp` per SOURCE segment: an int array, one order each.

    momwire#1688. The scalar rule is one order for the whole fill, so on a
    buried screen whose radials leave a hub at the surface four hub segments
    asked for 103 and all 602 segments paid it (62 006 remainder nodes where
    2 622 were needed). This is the same geometry, the same broadside-only
    guard and the same `ceil(c · len / R_min)` clipped to `[base, cap]`, with
    `R_min` taken over every observer against ONE source segment's mirror,
    so by construction `remainder_qp` is this array's maximum (`ceil` and
    the clip are monotone). A deck with nothing grazing answers `base` for
    every source, which the fill takes as the uniform rule it always was."""
    src_l = np.asarray(src_l, dtype=float)
    src_r = np.asarray(src_r, dtype=float)
    obs = np.asarray(obs_pts, dtype=float)
    n = src_l.shape[0]
    out = np.full(n, int(base), dtype=np.int64)
    if n == 0 or obs.size == 0:
        return out
    mir_l, mir_r = src_l.copy(), src_r.copy()
    mir_l[:, 2] = 2.0 * ground_z - src_l[:, 2]
    mir_r[:, 2] = 2.0 * ground_z - src_r[:, 2]
    d = mir_r - mir_l
    dd = np.einsum("ij,ij->i", d, d)
    lengths = norm3(src_r - src_l)
    # The scalar rule's O(N) short-circuit, per the same bound.
    h_min = min(
        float(np.min(src_l[:, 2] - ground_z)), float(np.min(src_r[:, 2] - ground_z))
    )
    h_min = min(h_min, float(np.min(obs[:, 2] - ground_z)))
    if h_min > 0.0:
        bound = float(np.max(lengths)) / (2.0 * h_min)
        if int(np.ceil(c * bound)) <= int(base):
            return out
    sources = range(n)
    scan = _qp_pairs_scan()
    if scan is not None:
        # momwire#2347: the per-source scan `remainder_qp_pairs` runs, with
        # ALL observers as ONE observer segment, so a source's R_min is the
        # one below and its single hit row is the order returned. It answers
        # a source only when every float its decisions read is clear of
        # numpy's (the BLAS projection below can differ in the last bits) and
        # names the rest; those take the loop, so the array is this
        # function's on every build. A source not listed keeps `base`.
        _rows, j_c, q_c, unsure = scan(
            obs,
            int(obs.shape[0]),
            mir_l,
            d,
            dd,
            lengths,
            int(base),
            int(cap),
            float(c),
            0.0,
        )
        out[j_c] = q_c
        _QP_PER_SOURCE_ROUTES["cpp"] += 1
        _QP_PER_SOURCE_ROUTES["unsure"] += int(unsure.size)
        sources = unsure.tolist()
    for j in sources:
        if lengths[j] <= 0.0 or dd[j] <= 0.0:
            continue
        ap = obs - mir_l[j]
        t_raw = ap @ d[j] / dd[j]
        interior = (t_raw > 0.0) & (t_raw < 1.0)
        if not interior.any():
            continue
        t = np.clip(t_raw, 0.0, 1.0)
        closest = mir_l[j] + t[:, None] * d[j]
        r_min = float(np.min(norm3(obs[interior] - closest[interior])))
        if r_min <= 0.0:
            out[j] = int(cap)
            continue
        need = int(np.ceil(c * (float(lengths[j]) / r_min)))
        out[j] = min(max(int(base), need), int(cap))
    return out


# Which route `remainder_qp_pairs` took, per call ("cpp") and per source the
# scan left to the numpy body ("unsure"). Read by the tests; never reset here.
_QP_SCAN_ROUTES = {"cpp": 0, "unsure": 0}

# `MOMWIRE_QP_PAIRS_FORCE_NUMPY` sends every source through the numpy body (a
# timing comparison, a bisect); `monkeypatch.setattr(_quadrature,
# "_QP_FORCE_NUMPY", True)` does the same for one test. Read at call time.
_QP_FORCE_NUMPY = bool(os.environ.get("MOMWIRE_QP_PAIRS_FORCE_NUMPY"))


def _qp_pairs_scan():
    """The C++ per-source scan (`_accel_qp_pairs.cpp`), or None."""
    if _QP_FORCE_NUMPY:
        return None
    from ._accel import acc  # noqa: PLC0415 — the accelerator loads on use

    return getattr(acc, "remainder_qp_pairs_scan", None) if acc is not None else None


def remainder_qp_pairs(
    obs_nodes, src_l, src_r, ground_z, base, cap, c, *, edge_tol=0.0
):
    """`remainder_qp` evaluated per (observer segment, source segment) pair.

    momwire#1189. `remainder_qp` returns ONE order for the whole fill, keyed
    to the worst pair in it, so one wire near the plane raised every pair to
    that order: on 4nec2's GndScreen (16 radials at 1.8 mm) every one of the
    ~200k segment pairs ran at q = 192 for the sake of the ~400 radial self
    pairs, and the remainder took 529 of a 547 s solve.

    This is the same geometry, the same broadside-only guard and the same
    `ceil(c · len / R_min)` clipped to `[base, cap]` — only the reduction
    changes: `R_min` is taken over the observer nodes of ONE observer segment
    against the mirror of ONE source segment, instead of over every observer
    node in the deck. So by construction the scalar rule is the maximum of
    this one over all pairs (and `base` when nothing is returned).

    `obs_nodes` is `(n_obs_seg, n_node, 3)`: the observer points grouped by
    the segment they belong to. Returns `(I, J, Q)`, int64 arrays listing
    ONLY the pairs whose order is above `base` (sorted by `I` then `J`);
    every pair not listed takes `base`. A deck with nothing grazing returns
    three empty arrays, through the same O(N) short-circuit as the scalar
    rule, and that is what keeps its fill bit-identical.

    `edge_tol` widens the broadside guard to feet within `edge_tol` (in the
    segment parameter) of either end (momwire#1201). Where two radials
    CROSS at a hub, an observer's foot on the other radial's line lands on
    its end exactly, and `0 < t < 1` then decides by the last bit of a
    cos(pi/2): one rotated copy of a pair counts as broadside and its twin
    does not. The graded route lists at c = 4, where that pair's ratio
    straddles the base order, so a symmetric deck would be listed
    asymmetrically; a tolerance decides every copy alike. 0 is the #631/#1189
    rule exactly.
    """
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64))
    src_l = np.asarray(src_l, dtype=float)
    src_r = np.asarray(src_r, dtype=float)
    obs3 = np.asarray(obs_nodes, dtype=float)
    if src_l.size == 0 or obs3.size == 0:
        return empty
    n_obs_seg, n_node = obs3.shape[0], obs3.shape[1]
    obs = obs3.reshape(-1, 3)
    base, cap = int(base), int(cap)

    mir_l, mir_r = src_l.copy(), src_r.copy()
    mir_l[:, 2] = 2.0 * ground_z - src_l[:, 2]
    mir_r[:, 2] = 2.0 * ground_z - src_r[:, 2]
    d = mir_r - mir_l
    dd = np.einsum("ij,ij->i", d, d)
    lengths = norm3(src_r - src_l)

    # The scalar rule's short-circuit, unchanged: if even the deck-wide bound
    # asks for no more than `base`, no pair can.
    h_min = min(
        float(np.min(src_l[:, 2] - ground_z)), float(np.min(src_r[:, 2] - ground_z))
    )
    h_min = min(h_min, float(np.min(obs[:, 2] - ground_z)))
    if h_min > 0.0:
        bound = float(np.max(lengths)) / (2.0 * h_min)
        if int(np.ceil(c * bound)) <= base:
            return empty

    I_out, J_out, Q_out = [], [], []
    scan = _qp_pairs_scan()
    if scan is not None:
        # The C++ scan answers every source whose order it is CERTAIN of and
        # names the rest, which take the numpy body below: the list is the
        # numpy route's on every build (see _accel_qp_pairs.cpp for why).
        I_c, J_c, Q_c, unsure = scan(
            obs,
            int(n_node),
            mir_l,
            d,
            dd,
            lengths,
            base,
            cap,
            float(c),
            float(edge_tol),
        )
        _QP_SCAN_ROUTES["cpp"] += 1
        _QP_SCAN_ROUTES["unsure"] += int(unsure.size)
        if I_c.size:
            I_out.append(I_c)
            J_out.append(J_c)
            Q_out.append(Q_c)
        sources = unsure.tolist()
    else:
        sources = range(src_l.shape[0])
    for j in sources:
        if lengths[j] <= 0.0 or not dd[j] > 0.0:
            continue  # the scalar rule skips both the same way
        ap = obs - mir_l[j]
        t_raw = ap @ d[j] / dd[j]
        # The same broadside-only guard as `remainder_qp` (see there for why
        # an end-on approach is not the spike this rule resolves).
        if edge_tol:
            interior = (t_raw > -edge_tol) & (t_raw < 1.0 + edge_tol)
        else:
            interior = (t_raw > 0.0) & (t_raw < 1.0)
        if not interior.any():
            continue
        t = np.clip(t_raw, 0.0, 1.0)
        closest = mir_l[j] + t[:, None] * d[j]
        dist = np.where(interior, norm3(obs - closest), np.inf)
        r_min = dist.reshape(n_obs_seg, n_node).min(axis=1)
        hit = np.isfinite(r_min)
        with np.errstate(divide="ignore"):
            ratio = np.where(hit & (r_min > 0.0), lengths[j] / r_min, 0.0)
        need = np.where(ratio > 0.0, np.ceil(c * ratio), 0.0)
        q = np.minimum(np.maximum(need, base), cap).astype(np.int64)
        # R_min == 0 is the scalar rule's "return cap" case.
        q[hit & (r_min <= 0.0)] = cap
        rows = np.flatnonzero(q > base)
        if rows.size:
            I_out.append(rows.astype(np.int64))
            J_out.append(np.full(rows.size, j, dtype=np.int64))
            Q_out.append(q[rows])
    if not I_out:
        return empty
    I = np.concatenate(I_out)
    J = np.concatenate(J_out)
    Q = np.concatenate(Q_out)
    order = np.lexsort((J, I))
    return I[order], J[order], Q[order]
