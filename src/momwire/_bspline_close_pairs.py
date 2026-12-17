"""bs2's close off-edge pairs: a graded rule where the product rule fails
(momwire#2296).

The off-edge fill integrates every pair of segments that do not share an
edge on one Gauss-Legendre product grid, `n_qp_pair` points a side (8 in free
space). That grid resolves the reduced kernel 1/R, R^2 = |dr|^2 + a^2, only
while the pair's closest approach is comparable to the segment lengths. Two
segments that run within d of each other with d much smaller than their
length (two parallel wires a few millimetres apart, a hairpin, a radial
leaving a node at a small angle) put a ridge of width ~sqrt(d^2 + a^2) inside
the square the grid samples, and the product rule misses it: measured on unit
segments at a/L = 0.02, the relative error of the 8-point rule is 4e-11 at
d_min = L, 2e-9 at 0.75 L, 2e-7 at 0.5 L, 1e-2 at 0.1 L and 1e-1 at 0.04 L
(`scratch/2296-close-parallel/rule.py`). On the issue's deck that error was
large enough to make the 2-port non-passive (|Z12| > |Z11|).

This module re-integrates exactly those pairs and adds the difference to Z:

    Z += assemble(J_graded - J_product)

over the CLOSE pairs: on different edges, with closest approach under
`CLOSE_FACTOR` times the longer segment. Near-coaxial pairs (`COAXIAL_SIN`:
two collinear wires, a feed split or a mast in sections) are among them,
radius steps included (the floored EK factor's kink at R = b is a panel
breakpoint), except where the exact ring kernel runs, which replaces
their moments whole and reads the fill's own as its base: a dipole split at its feed sits 8.4e-4
off its q -> 128 limit at q = 8, 1.3e-13 corrected
(`scratch/2296-close-parallel/probe11.py`). That includes TOUCHING pairs, the two segments at a kink, a
junction or a hub: their kernel peaks at the shared node, which the product
rule samples no better than a close pair's ridge (a V dipole at q = 8 sits
6.2e-4 off its q -> 128 limit; corrected, 8.9e-10:
`scratch/2296-close-parallel/probe6.py`). Every other pair keeps its bits,
and a deck with no close pair is untouched. Under `extended_kernel` both
rules carry the fill's EK factor, so the difference is the same kernel's
quadrature error and nothing else.

The same correction covers the IMAGE pairs (`close_pair_census_image`: a
segment near the mirror image of another, or of itself, through a ground
plane), weighted as the ground weights its image term and subtracted, and
the buried fill's pairs in each medium (`BSplineSolver.
_add_close_pair_buried_correction`). Image pairs leave out the pairs the
#631 near-image analytic edge blocks compute in closed form (an edge flat
ABOVE the plane, so never one touching it); they keep the coaxial ones (a
vertical and its image), which no exact kernel serves. A pair spanning the
buried interface is the field-form blocks', and is left to them.

That includes TOUCHING image pairs (momwire#2367): a wire ending on the
plane meets its own image at the node, as does every other wire there. No
fill owns them in closed form -- a ground-contact end keeps its value-1
basis and its image is integrated by the image fill like any other pair --
so until #2367 they were the product rule's, and they were what bs2's
buried base 128 and its 32 rung served. A shallow buried radial against its
own image (wedge 2.29 deg, fx_slant_base_source) is 2.2e-4 off per moment
at q = 128 and 5.1e-2 at 32; a vertical against its image is 5.1e-3 off at
q = 8. The graded rule takes both, and every touching shape measured, to
<= 3.4e-12 against nested adaptive quadrature, real k and the soil's
complex k_m, wedges from 0.5 deg to 180 and a/L from 1e-4 to 0.05
(`scratch/2367-touching-image/rule_touch.py`). Over the ground the same
pairs set a ground-standing wire's answer at the free-space order 8: a
5.3 m vertical on PEC read 4.5e-3 ohm off its q -> 256 limit, a 10 deg
sloper on Sommerfeld ground 0.26 ohm; graded, both read their limits to
1e-10 at q = 8 (`probe_above.py`).

The graded rule. Outer variable u on the observer segment, panels of
`N_QP` Gauss points whose widths grow by 2 away from the closest approach and
from the projections of the source segment's two ends (where the inner
integral's endpoint features sit), the smallest panel rho = sqrt(d_min^2 +
a^2). For each outer node, the inner integral over the source segment on
panels growing by 2 away from the node's foot point on the source segment,
the smallest the node's own distance to it (with a^2). Measured against nested
adaptive quadrature (scipy `quad`, rtol 1e-13): 1e-11 to 4e-11 relative at
d_min = 0.04 L; against itself at 16 points and growth 1.5: <= 2.4e-10 over
seven shapes and d_min from 2 L to 0.04 L.

`close_pair_census` / `close_pair_moments` / `add_close_pair_correction` are
served by the C++ accelerator when it carries them (the standalone bs2 route
runs the same code); the numpy functions below are the reference.
"""

from __future__ import annotations

import math

import numpy as np

from ._accel import acc as _acc
from ._bspline_kernels import _ek_factor
from ._quadrature import leggauss

# A pair is CLOSE when its closest approach is under this many lengths of its
# longer segment. 0.75: the 8-point product rule's worst error at the cut is
# 2e-9 relative (skew pair), the #906 ladder's per-pair contract order;
# at 1.0 every regular polygon's next-but-one pairs (closest approach one
# length, up to rounding) would sit on the cut.
CLOSE_FACTOR = 0.75
# Two segments are NEAR-COAXIAL, and left to the fill, when their directions
# agree to COAXIAL_SIN (|sin|) and the source's centre lies within
# COAXIAL_REL longer-segment lengths (plus COAXIAL_A radii) of the
# observer's line. Deliberately looser than every coaxial grouping a later
# correction reads (`_exact_kernel`'s groups: |cos| >= 1 - 1e-6, centres
# within 1e-6 radii of the line), so no pair is corrected twice: a pair
# those groups hold is near-coaxial here by any route through a close
# pair's geometry (centre distance under 1.75 lengths, 1.4e-3 rad apart).
COAXIAL_SIN = 2e-3
COAXIAL_REL = 3e-3
COAXIAL_A = 1e-5
# False reproduces the fill before momwire#2296 (studies and tests only).
ENABLED = True
# Gauss points per panel, and the panel growth factor.
N_QP = 8
GROWTH = 2.0
# momwire#2338: an observer-restricted fill (a sector route's `row_of`) forms
# only the census pairs that write a row it keeps (`kept_pairs`). False forms
# every pair and drops the unkept rows at the scatter, as before; it exists
# so the gates can hold the two to the bit, not as a user knob.
KEPT_ROWS = True
# What `kept_pairs` did since the last reset: the restricted calls, and the
# census pairs they were handed and kept (a test's proof that it ran).
KEPT_STATS = {"calls": 0, "pairs": 0, "kept": 0}

_HAVE_ACCEL = _acc is not None and hasattr(_acc, "bspline_close_pair_census")
_HAVE_ACCEL_IMAGE = _acc is not None and hasattr(_acc, "bspline_close_pair_terms")


def _gl01(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _closest(p0, p1, q0, q1):
    """Closest points of segments p0p1 and q0q1, vectorised over a leading
    axis: (s, t, dist) with the points p0 + s (p1 - p0), q0 + t (q1 - q0).
    Ericson, Real-Time Collision Detection, 5.1.9 (no degenerate segments)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = np.einsum("...i,...i", d1, d1)
    e = np.einsum("...i,...i", d2, d2)
    f = np.einsum("...i,...i", d2, r)
    c = np.einsum("...i,...i", d1, r)
    b = np.einsum("...i,...i", d1, d2)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-14 * a * e, np.clip((b * f - c * e) / den, 0, 1), 0.0)
        t = (b * s + f) / e
        lo, hi = t < 0.0, t > 1.0
        s = np.where(
            lo, np.clip(-c / a, 0, 1), np.where(hi, np.clip((b - c) / a, 0, 1), s)
        )
        t = np.clip(t, 0.0, 1.0)
    gap = p0 + s[..., None] * d1 - q0 - t[..., None] * d2
    return s, t, np.sqrt(np.einsum("...i,...i", gap, gap))


def _coaxial(li, ri, lj, rj, lmax, amax):
    """Near-coaxial pairs (see COAXIAL_SIN), vectorised."""
    ti = (ri - li) / np.linalg.norm(ri - li, axis=-1)[..., None]
    tj = (rj - lj) / np.linalg.norm(rj - lj, axis=-1)[..., None]
    sin = np.linalg.norm(np.cross(ti, tj), axis=-1)
    w = 0.5 * (lj + rj) - li
    perp = np.linalg.norm(w - np.einsum("...i,...i", w, ti)[..., None] * ti, axis=-1)
    return (sin <= COAXIAL_SIN) & (perp <= COAXIAL_REL * lmax + COAXIAL_A * amax)


def close_pair_census_numpy(seg_l, seg_r, edge_of, a_row, rows=2048, coax_owned=None):
    """The close pairs (i, j), i < j, as two int64 arrays in row-major
    order (the C++ census's order). A near-coaxial pair is left out where
    both its segments are `coax_owned` (the exact kernel's, when it runs)."""
    seg_l, seg_r = np.asarray(seg_l, float), np.asarray(seg_r, float)
    a_row = np.asarray(a_row, float)
    n = seg_l.shape[0]
    L = np.linalg.norm(seg_r - seg_l, axis=1)
    c = 0.5 * (seg_l + seg_r)
    out_i, out_j = [], []
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        i = np.arange(r0, r1)[:, None]
        j = np.arange(n)[None, :]
        lmax = np.maximum(L[r0:r1, None], L[None, :])
        cd = np.linalg.norm(c[r0:r1, None] - c[None], axis=-1)
        # centre distance <= d_min + (Li + Lj)/2 <= d_min + lmax
        cand = (j > i) & (edge_of[r0:r1, None] != edge_of[None, :])
        cand &= cd < (CLOSE_FACTOR + 1.0) * lmax
        ii, jj = np.nonzero(cand)
        if ii.size == 0:
            continue
        ii = ii + r0
        lm = np.maximum(L[ii], L[jj])
        _s, _t, dm = _closest(seg_l[ii], seg_r[ii], seg_l[jj], seg_r[jj])
        keep = dm < CLOSE_FACTOR * lm
        am = np.maximum(a_row[ii], a_row[jj])
        coax = _coaxial(seg_l[ii], seg_r[ii], seg_l[jj], seg_r[jj], lm, am)
        if coax_owned is not None:
            owned = np.asarray(coax_owned, dtype=bool)
            keep &= ~(coax & owned[ii] & owned[jj])
        out_i.append(ii[keep])
        out_j.append(jj[keep])
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_i).astype(np.int64), np.concatenate(out_j).astype(
        np.int64
    )


def _roots_in(A, B, C, lo, hi):
    """The real roots of A x^2 + B x + C strictly inside (lo, hi), spelled
    as the C++ twin's `roots_in` (A > 0, or none)."""
    if not A > 0.0:
        return []
    disc = B * B - 4.0 * A * C
    if not disc > 0.0:
        return []
    sq = math.sqrt(disc)
    return [x for x in ((-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)) if lo < x < hi]


def _kink_outer(li, ti, Li, lj, rj, tj, c2):
    """Observer positions u on (0, Li) where the inner integrand's EK kink
    (R = b, i.e. |gap|^2 = b^2 - a^2 = c2) crosses an end of the source,
    |r(u) - e|^2 = c2, or appears, the distance from r(u) to the source's
    line equal to sqrt(c2)."""
    out = []
    for e in (lj, rj):
        w = li - e
        out += _roots_in(1.0, 2.0 * float(w @ ti), float(w @ w) - c2, 0.0, Li)
    w = li - lj
    cij, wj = float(ti @ tj), float(w @ tj)
    A = 1.0 - cij * cij
    if A > 1e-12:
        B = 2.0 * (float(w @ ti) - wj * cij)
        out += _roots_in(A, B, float(w @ w) - wj * wj - c2, 0.0, Li)
    return out


def _graded_breaks(lo, hi, toward, h0, plain=()):
    """Panel breakpoints on [lo, hi]: between consecutive points of
    {lo, hi} U toward, panels grow by GROWTH away from each end that is in
    `toward`, the smallest h0; two graded ends meet at the midpoint. A
    `plain` point then only splits the panel it falls in (the EK factor's
    kink at R = b), leaving the grading as it was."""
    pts = sorted({lo, hi, *[x for x in toward if lo <= x <= hi]})
    tw = set(toward)
    out = [pts[0]]
    for x0, x1 in zip(pts[:-1], pts[1:]):
        span = x1 - x0
        g0, g1 = x0 in tw, x1 in tw
        if g0 and g1:
            lim = 0.5 * span
        elif g0 or g1:
            lim = span
        else:
            out.append(x1)
            continue
        steps = []
        acc, h = h0, h0
        while acc < lim:
            steps.append(acc)
            h *= GROWTH
            acc += h
        if g0 and g1:
            out.extend(x0 + s for s in steps)
            out.append(x0 + 0.5 * span)
            out.extend(x1 - s for s in steps[::-1])
        elif g0:
            out.extend(x0 + s for s in steps)
        else:
            out.extend(x1 - s for s in steps[::-1])
        out.append(x1)
    if plain:
        out = sorted({*out, *[x for x in plain if lo < x < hi]})
    return np.asarray(out)


def _panels(br, t, w):
    lo, hi = br[:-1], br[1:]
    return (
        (lo[:, None] + (hi - lo)[:, None] * t[None]).ravel(),
        ((hi - lo)[:, None] * w[None]).ravel(),
    )


def _kernel(R, a, b, k, ek):
    """exp(-jkR) / (4 pi R), times the fill's extended-kernel factor under
    EK: `_ek_factor_floored(R, a, k, b)` with the source tube's radius b
    (equal to `_ek_factor(R, a, k)` at b = a, to the bit)."""
    G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
    if ek:
        G = G * _ek_factor(np.maximum(R, b), a, k, b)
    return G


def _graded_pair(li, ri, lj, rj, a, b, k, ek, d, t, w):
    """J_pq = int int u^p v^q exp(-jkR) / (4 pi R), the graded rule."""
    Li, Lj = np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    ti, tj = (ri - li) / Li, (rj - lj) / Lj
    s, _t, dmin = _closest(li, ri, lj, rj)
    toward = {float(s) * Li}
    for q in (lj, rj):
        toward.add(min(max(float((q - li) @ ti), 0.0), Li))
    # under EK with the larger tube the source's, the floored factor kinks
    # at R = b, |gap|^2 = c2: those points split panels so the rule sees it
    c2 = b * b - a * a if ek else 0.0
    kink = c2 > 0.0
    plain_u = _kink_outer(li, ti, Li, lj, rj, tj, c2) if kink else ()
    u, wu = _panels(
        _graded_breaks(0.0, Li, toward, float(np.hypot(dmin, a)), plain_u), t, w
    )
    J = np.zeros((d + 1, d + 1), complex)
    for uk, wk in zip(u, wu):
        r = li + uk * ti
        rl = r - lj
        p = float(rl @ tj)
        v0 = min(max(p, 0.0), Lj)
        h0 = float(np.hypot(np.linalg.norm(r - lj - v0 * tj), a))
        plain_v = _roots_in(1.0, -2.0 * p, float(rl @ rl) - c2, 0.0, Lj) if kink else ()
        v, wv = _panels(_graded_breaks(0.0, Lj, {v0}, h0, plain_v), t, w)
        gap = r - lj - v[:, None] * tj
        R = np.sqrt(np.einsum("ni,ni->n", gap, gap) + a * a)
        G = _kernel(R, a, b, k, ek)
        gv = np.stack([wv * v**q for q in range(d + 1)]) @ G
        J += wk * np.outer(uk ** np.arange(d + 1), gv)
    return J


def _product_pair(li, ri, lj, rj, a, b, k, ek, d, t, w):
    """The fill's own rule on one pair: the n_qp x n_qp product grid."""
    Li, Lj = np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    pi_ = li + t[:, None] * (ri - li)
    pj_ = lj + t[:, None] * (rj - lj)
    gap = pi_[:, None] - pj_[None]
    R = np.sqrt(np.einsum("abi,abi->ab", gap, gap) + a * a)
    G = _kernel(R, a, b, k, ek)
    u, v = t * Li, t * Lj
    U = np.stack([w * Li * u**p for p in range(d + 1)])
    V = np.stack([w * Lj * v**q for q in range(d + 1)])
    return U @ G @ V.T


def _pair_order(li, ri, lj, rj, n_qp_pair, ladder):
    """The fill's order for one pair: the ladder's tier by centre distance
    over the longer segment (`_bspline_kernels._pair_ratio`), else the base."""
    ratio = np.linalg.norm(0.5 * (li + ri) - 0.5 * (lj + rj)) / max(
        np.linalg.norm(ri - li), np.linalg.norm(rj - lj)
    )
    order = n_qp_pair
    for r, n in ladder:
        if ratio >= r:
            order = n
    return int(order)


def close_pair_moments_numpy(
    seg_l, seg_r, a_row, I, J, k, d, n_qp_pair, ek, src_l=None, src_r=None, ladder=()
):
    """(P, d+1, d+1) complex: graded minus product moments of each ordered
    pair (I[p] observing, J[p] the source), observer radius a_row[I], the
    source tube a_row[J] under EK. `src_l` / `src_r` are the sources' own
    endpoints (the mirrored ones for an image term); default the segments'.
    `k` may be complex (a lossy lower medium; the reduced kernel only)."""
    src_l = seg_l if src_l is None else src_l
    src_r = seg_r if src_r is None else src_r
    tg, wg = _gl01(N_QP)
    out = np.empty((len(I), d + 1, d + 1), complex)
    for n, (i, j) in enumerate(zip(I, J)):
        tp, wp = _gl01(
            _pair_order(seg_l[i], seg_r[i], src_l[j], src_r[j], n_qp_pair, ladder)
        )
        g = (
            seg_l[i],
            seg_r[i],
            src_l[j],
            src_r[j],
            float(a_row[i]),
            float(a_row[j]),
            k,
            ek,
            d,
        )
        out[n] = _graded_pair(*g, tg, wg) - _product_pair(*g, tp, wp)
    return out


def _ordered(I, J, a_row):
    """Both orders of every census pair. Returns (oi, oj, same): the ordered
    pairs to integrate -- every census pair as given, then the reverse of
    each pair whose two radii differ -- and the mask of census pairs whose
    reverse reads their moments transposed (equal radii: the reduced kernel
    is symmetric)."""
    same = a_row[I] == a_row[J]
    oi = np.concatenate([I, J[~same]])
    oj = np.concatenate([J, I[~same]])
    return oi, oj, same


def _seg_entries(supp_seg, polys, n_seg):
    """Per segment, its live (basis, wing) entries in basis order: the CSR
    (starts, entries), entry = basis * (d + 1) + wing. A padded wing (all
    coefficients zero) is not live."""
    nb, nw = supp_seg.shape
    flat = supp_seg.ravel().astype(np.int64)
    live = np.any(polys.reshape(nb * nw, -1) != 0.0, axis=1) & (flat >= 0)
    ent = np.flatnonzero(live)
    order = ent[np.argsort(flat[ent], kind="stable")]
    starts = np.searchsorted(flat[order], np.arange(n_seg + 1))
    return starts, order


def close_pair_triplets_numpy(
    seg_l,
    seg_r,
    tangents,
    a_row,
    I,
    J,
    supp_seg,
    polys,
    k,
    n_qp_pair,
    ek,
    omega,
    eps,
    mu,
):
    """(rows, cols, vals): the Z addends of the graded-minus-product moments
    over every census pair in both orders, in the order the C++ twin
    produces them: the ordered pairs of `_ordered` then the transposed
    reverses, and within a pair the observer's entries by basis, then the
    source's."""
    d = polys.shape[1] - 1
    nw = d + 1
    oi, oj, same = _ordered(I, J, a_row)
    dJ = close_pair_moments_numpy(seg_l, seg_r, a_row, oi, oj, k, d, n_qp_pair, ek)
    pi = np.concatenate([oi, J[same]])
    pj = np.concatenate([oj, I[same]])
    pdJ = np.concatenate([dJ, np.transpose(dJ[: len(I)][same], (0, 2, 1))])
    starts, order = _seg_entries(supp_seg, polys, seg_l.shape[0])
    p_vec = np.arange(1, d + 1, dtype=float)
    cA = 1j * omega * mu
    cP = 1.0 / (1j * omega * eps)
    rows, cols, vals = [], [], []
    for n in range(len(pi)):
        i, j = pi[n], pj[n]
        td = float(tangents[i] @ tangents[j])
        D = pdJ[n]
        for e in order[starts[i] : starts[i + 1]]:
            m, a = divmod(int(e), nw)
            pa = polys[m, a]
            for f in order[starts[j] : starts[j + 1]]:
                q, b = divmod(int(f), nw)
                pb = polys[q, b]
                val = cA * (td * (pa @ D @ pb))
                if d >= 1:
                    val += cP * ((pa[1:] * p_vec) @ D[:d, :d] @ (pb[1:] * p_vec))
                rows.append(m)
                cols.append(q)
                vals.append(val)
    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(vals, dtype=np.complex128),
    )


def close_pair_census(seg_l, seg_r, edge_of, a_row, coax_owned=None):
    """The close pairs (i, j), i < j: C++ where served, else numpy."""
    if _HAVE_ACCEL:
        I, J = _acc.bspline_close_pair_census(
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(edge_of, dtype=np.int64),
            np.ascontiguousarray(a_row, dtype=np.float64),
            None
            if coax_owned is None
            else np.ascontiguousarray(coax_owned, dtype=np.uint8),
        )
        return np.asarray(I, dtype=np.int64), np.asarray(J, dtype=np.int64)
    return close_pair_census_numpy(seg_l, seg_r, edge_of, a_row, coax_owned=coax_owned)


def close_pair_triplets(
    seg_l,
    seg_r,
    tangents,
    a_row,
    I,
    J,
    supp_seg,
    polys,
    k,
    n_qp_pair,
    ek,
    omega,
    eps,
    mu,
):
    """`close_pair_triplets_numpy`, by the C++ twin where served (real k and
    eps: the free-space and above-ground direct term)."""
    if _HAVE_ACCEL and not np.iscomplexobj(eps) and not np.iscomplexobj(k):
        r, c, v = _acc.bspline_close_pair_triplets(
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(tangents, dtype=np.float64),
            np.ascontiguousarray(a_row, dtype=np.float64),
            np.ascontiguousarray(I, dtype=np.int64),
            np.ascontiguousarray(J, dtype=np.int64),
            np.ascontiguousarray(supp_seg, dtype=np.int64),
            np.ascontiguousarray(polys, dtype=np.float64),
            float(k),
            int(n_qp_pair),
            bool(ek),
            float(omega),
            float(eps),
            float(mu),
        )
        return np.asarray(r), np.asarray(c), np.asarray(v)
    return close_pair_triplets_numpy(
        seg_l,
        seg_r,
        tangents,
        a_row,
        I,
        J,
        supp_seg,
        polys,
        k,
        n_qp_pair,
        ek,
        omega,
        eps,
        mu,
    )


class TripletSink(list):
    """A `scatter` target that keeps the (rows, cols, vals) triplets instead
    of adding them to a dense Z: the H-matrix operator folds them into its
    own blocks (`HMatrixSolver._fold_close_pairs`)."""


def scatter(Z, rows, cols, vals, row_of=None):
    """Z[rows, cols] += vals in triplet order (`np.add.at`: repeated entries
    accumulate one by one, as the C++ scatter does). `row_of` maps a basis
    row to Z's row, -1 for a row Z does not hold (an observer-restricted
    fill, `_schedule.ObserverRows.loading_map`). A `TripletSink` Z keeps
    the triplets."""
    if row_of is not None:
        r = np.asarray(row_of)[rows]
        keep = r >= 0
        rows, cols, vals = r[keep], cols[keep], vals[keep]
    if isinstance(Z, TripletSink):
        Z.append((np.asarray(rows), np.asarray(cols), np.asarray(vals)))
        return
    np.add.at(Z, (rows, cols), vals)


def kept_pairs(I, J, supp_seg, polys, row_of):
    """The census pairs (I, J), i <= j, that write a row `row_of` keeps
    (momwire#2338), in census order: those with a kept basis row live on
    segment i or on segment j.

    `close_pair_terms` forms each pair alone, and lays out its triplets as
    every census pair forward, then the computed reverses, then the
    transposed ones. An ordered pair (i, j) writes the rows of the bases
    live on i, so every triplet on a kept row comes from a census pair with
    a kept basis on one of its two segments. Keeping those pairs in their
    order keeps each kept entry's addends, and their order through
    `scatter`'s `np.add.at`: the kept rows are the whole census's to the
    bit, and the pairs that write only unkept rows are never formed. A
    sector route keeps one sector's wires (and the axis), so this is what
    lets its close pairs shrink with the sectors."""
    I = np.asarray(I, dtype=np.int64)
    J = np.asarray(J, dtype=np.int64)
    if not KEPT_ROWS or row_of is None or I.size == 0:
        return I, J
    supp_seg = np.asarray(supp_seg)
    nb, nw = supp_seg.shape
    live = np.any(np.asarray(polys).reshape(nb * nw, -1) != 0.0, axis=1)
    on_kept = np.repeat(np.asarray(row_of)[:nb] >= 0, nw) & live
    flat = supp_seg.ravel().astype(np.int64)
    n_seg = int(max(int(I.max()), int(J.max()), int(flat.max(initial=0)))) + 1
    seg_kept = np.zeros(n_seg, dtype=bool)
    seg_kept[flat[on_kept & (flat >= 0)]] = True
    keep = seg_kept[I] | seg_kept[J]
    KEPT_STATS["calls"] += 1
    KEPT_STATS["pairs"] += int(I.size)
    KEPT_STATS["kept"] += int(np.count_nonzero(keep))
    return I[keep], J[keep]


# ---------------------------------------------------------------------------
# The general term: a lower medium's direct pairs and every image pair
# ---------------------------------------------------------------------------


def mirror(points, gz):
    """`_ground_mirror.mirror_positions`: reflect points through z = gz."""
    out = np.array(points, dtype=np.float64, copy=True)
    out[..., 2] = 2 * gz - out[..., 2]
    return out


def close_pair_census_image_numpy(
    seg_l, seg_r, a_row, gz, skip_edge, rows=2048, coaxial=False
):
    """The close IMAGE pairs (i, j), i <= j: segment i close to the mirror
    of segment j through z = gz (the same relation as j to the mirror of i,
    so one order suffices; i == j is a segment and its own image), touching
    ones included (a wire ending on the plane meets its image there,
    momwire#2367). Left out: the near-coaxial ones unless `coaxial` (a
    vertical wire and its image: the solver keeps them, no exact kernel
    serving an image), and the pairs inside one `skip_edge` id >= 0, an edge whose own image block the fill
    already computes in closed form (`_near_image_edge_blocks`, momwire#631).
    Row-major order, the C++ census's."""
    seg_l, seg_r = np.asarray(seg_l, float), np.asarray(seg_r, float)
    a_row = np.asarray(a_row, float)
    skip_edge = np.asarray(skip_edge, np.int64)
    src_l, src_r = mirror(seg_l, gz), mirror(seg_r, gz)
    n = seg_l.shape[0]
    L = np.linalg.norm(seg_r - seg_l, axis=1)
    c = 0.5 * (seg_l + seg_r)
    cm = 0.5 * (src_l + src_r)
    out_i, out_j = [], []
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        i = np.arange(r0, r1)[:, None]
        j = np.arange(n)[None, :]
        lmax = np.maximum(L[r0:r1, None], L[None, :])
        cd = np.linalg.norm(c[r0:r1, None] - cm[None], axis=-1)
        cand = (j >= i) & (cd < (CLOSE_FACTOR + 1.0) * lmax)
        sk = skip_edge[r0:r1, None]
        cand &= ~((sk >= 0) & (sk == skip_edge[None, :]))
        ii, jj = np.nonzero(cand)
        if ii.size == 0:
            continue
        ii = ii + r0
        lm = np.maximum(L[ii], L[jj])
        _s, _t, dm = _closest(seg_l[ii], seg_r[ii], src_l[jj], src_r[jj])
        keep = dm < CLOSE_FACTOR * lm
        am = np.maximum(a_row[ii], a_row[jj])
        if not coaxial:
            keep &= ~_coaxial(seg_l[ii], seg_r[ii], src_l[jj], src_r[jj], lm, am)
        out_i.append(ii[keep])
        out_j.append(jj[keep])
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_i).astype(np.int64), np.concatenate(out_j).astype(
        np.int64
    )


def close_pair_terms_numpy(
    seg_l,
    seg_r,
    src_l,
    src_r,
    a_row,
    I,
    J,
    supp_seg,
    polys,
    k,
    n_qp_pair,
    ek,
    ladder=(),
):
    """The UNWEIGHTED Z addends of the graded-minus-product moments over the
    census pairs (I, J), I <= J, in both orders, sources at src_l / src_r
    (the mirrored endpoints for an image term).

    Returns (pi, pj, rows, cols, pidx, sA, sP): the ordered pairs; per
    triplet its basis row and column, the index of its ordered pair, the A
    sum pa . D . pb and the charge sum (p pa') . D . (q pb'). The caller
    weights them (`combine`). Order: every census pair, then the computed
    reverses (radii differ), then the transposed reverses (equal radii:
    G(|r_i(u) - M r_j(v)|) is symmetric in the swap for a mirror M too); a
    pair i == j has no reverse."""
    d = polys.shape[1] - 1
    nw = d + 1
    diag = I == J
    same = a_row[I] == a_row[J]
    rev = ~same & ~diag
    tr = same & ~diag
    oi = np.concatenate([I, J[rev]])
    oj = np.concatenate([J, I[rev]])
    dJ = close_pair_moments_numpy(
        seg_l, seg_r, a_row, oi, oj, k, d, n_qp_pair, ek, src_l, src_r, ladder
    )
    pi = np.concatenate([oi, J[tr]])
    pj = np.concatenate([oj, I[tr]])
    pdJ = np.concatenate([dJ, np.transpose(dJ[: len(I)][tr], (0, 2, 1))])
    starts, order = _seg_entries(supp_seg, polys, seg_l.shape[0])
    p_vec = np.arange(1, d + 1, dtype=float)
    rows, cols, pidx, sA, sP = [], [], [], [], []
    for n in range(len(pi)):
        i, j = pi[n], pj[n]
        D = pdJ[n]
        for e in order[starts[i] : starts[i + 1]]:
            m, a = divmod(int(e), nw)
            pa = polys[m, a]
            for f in order[starts[j] : starts[j + 1]]:
                q, b = divmod(int(f), nw)
                pb = polys[q, b]
                rows.append(m)
                cols.append(q)
                pidx.append(n)
                sA.append(pa @ D @ pb)
                sP.append(
                    (pa[1:] * p_vec) @ D[:d, :d] @ (pb[1:] * p_vec) if d >= 1 else 0.0
                )
    return (
        np.asarray(pi, dtype=np.int64),
        np.asarray(pj, dtype=np.int64),
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(pidx, dtype=np.int64),
        np.asarray(sA, dtype=np.complex128),
        np.asarray(sP, dtype=np.complex128),
    )


def close_pair_census_image(seg_l, seg_r, a_row, gz, skip_edge, coaxial=False):
    """`close_pair_census_image_numpy`: C++ where served."""
    if _HAVE_ACCEL_IMAGE:
        I, J = _acc.bspline_close_pair_census_image(
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(a_row, dtype=np.float64),
            float(gz),
            np.ascontiguousarray(skip_edge, dtype=np.int64),
            bool(coaxial),
        )
        return np.asarray(I, dtype=np.int64), np.asarray(J, dtype=np.int64)
    return close_pair_census_image_numpy(
        seg_l, seg_r, a_row, gz, skip_edge, coaxial=coaxial
    )


def close_pair_terms(
    seg_l,
    seg_r,
    src_l,
    src_r,
    a_row,
    I,
    J,
    supp_seg,
    polys,
    k,
    n_qp_pair,
    ek,
    ladder=(),
):
    """`close_pair_terms_numpy`: C++ where served (real or complex k).
    `ladder` is the fill's (`_fill_ladder`): a pair's product rule runs at
    its tier's order, as the fill ran it."""
    ladder = tuple(ladder)
    if _HAVE_ACCEL_IMAGE:
        out = _acc.bspline_close_pair_terms(
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(src_l, dtype=np.float64),
            np.ascontiguousarray(src_r, dtype=np.float64),
            np.ascontiguousarray(a_row, dtype=np.float64),
            np.ascontiguousarray(I, dtype=np.int64),
            np.ascontiguousarray(J, dtype=np.int64),
            np.ascontiguousarray(supp_seg, dtype=np.int64),
            np.ascontiguousarray(polys, dtype=np.float64),
            complex(k),
            int(n_qp_pair),
            np.asarray([r for r, _n in ladder], dtype=np.float64),
            np.asarray([n for _r, n in ladder], dtype=np.int64),
            bool(ek),
        )
        return tuple(np.asarray(x) for x in out)
    return close_pair_terms_numpy(
        seg_l,
        seg_r,
        src_l,
        src_r,
        a_row,
        I,
        J,
        supp_seg,
        polys,
        k,
        n_qp_pair,
        ek,
        ladder,
    )


def weights(tangents, pi, pj, mirror_source, coef):
    """(w_A, w_Phi) per ordered pair: coef (t_i . t_j), the source tangent
    mirrored for an image, and coef. C++ where served (the exe's own
    arithmetic, so the two routes add the same bits)."""
    if _HAVE_ACCEL_IMAGE:
        w_A, w_P = _acc.bspline_close_pair_weights(
            np.ascontiguousarray(tangents, dtype=np.float64),
            np.ascontiguousarray(pi, dtype=np.int64),
            np.ascontiguousarray(pj, dtype=np.int64),
            bool(mirror_source),
            complex(coef),
        )
        return np.asarray(w_A), np.asarray(w_P)
    tj = np.array(tangents[pj], dtype=np.float64, copy=True)
    if mirror_source:
        tj[:, 2] = -tj[:, 2]
    td = (tangents[pi, 0] * tj[:, 0] + tangents[pi, 1] * tj[:, 1]) + tangents[
        pi, 2
    ] * tj[:, 2]
    return complex(coef) * td, np.full(len(pi), complex(coef))


def combine(pidx, sA, sP, w_A, w_Phi, omega, eps, mu, scale=1.0):
    """The weighted addends: scale (jwmu w_A sA + w_Phi sP / (jw eps)), with
    w_A / w_Phi per ORDERED pair (the direct term's tangent dot and 1; an
    image's mirrored dot and its ground's coefficient). `eps` may be
    complex (the lower medium's eps0 eps~). C++ where served."""
    if _HAVE_ACCEL_IMAGE:
        return np.asarray(
            _acc.bspline_close_pair_combine(
                np.ascontiguousarray(pidx, dtype=np.int64),
                np.ascontiguousarray(sA, dtype=np.complex128),
                np.ascontiguousarray(sP, dtype=np.complex128),
                np.ascontiguousarray(w_A, dtype=np.complex128),
                np.ascontiguousarray(w_Phi, dtype=np.complex128),
                float(omega),
                complex(eps),
                float(mu),
                float(scale),
            )
        )
    cA = 1j * omega * mu
    cP = 1.0 / (1j * omega * eps)
    return scale * (cA * (w_A[pidx] * sA) + cP * (w_Phi[pidx] * sP))
