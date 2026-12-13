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

over the CLOSE pairs: on different edges, not touching (closest approach
above `TOUCH_REL` of the longer segment: a shared node is left to the fill,
whose a^2-regularised product rule is what every junction and kink has always
had), not near-coaxial (`COAXIAL_SIN`: the exact-kernel correction owns the
coaxial pairs, and reads the fill's own moments as its base), with closest
approach under `CLOSE_FACTOR` times the longer segment. Every other pair
keeps its bits, and a deck with no close pair is untouched. Under
`extended_kernel` both rules carry the fill's EK factor, so the difference
is the same kernel's quadrature error and nothing else.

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
# Closest approach at or under this fraction of the longer segment is a
# touching pair (a shared node, up to rounding): left to the fill.
TOUCH_REL = 1e-9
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

_HAVE_ACCEL = _acc is not None and hasattr(_acc, "bspline_close_pair_census")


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


def close_pair_census_numpy(seg_l, seg_r, edge_of, a_row, rows=2048):
    """The close pairs (i, j), i < j, as two int64 arrays in row-major
    order (the C++ census's order)."""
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
        keep = (dm > TOUCH_REL * lm) & (dm < CLOSE_FACTOR * lm)
        am = np.maximum(a_row[ii], a_row[jj])
        keep &= ~_coaxial(seg_l[ii], seg_r[ii], seg_l[jj], seg_r[jj], lm, am)
        out_i.append(ii[keep])
        out_j.append(jj[keep])
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_i).astype(np.int64), np.concatenate(out_j).astype(
        np.int64
    )


def _graded_breaks(lo, hi, toward, h0):
    """Panel breakpoints on [lo, hi]: between consecutive points of
    {lo, hi} U toward, panels grow by GROWTH away from each end that is in
    `toward`, the smallest h0; two graded ends meet at the midpoint."""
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
    u, wu = _panels(_graded_breaks(0.0, Li, toward, float(np.hypot(dmin, a))), t, w)
    J = np.zeros((d + 1, d + 1), complex)
    for uk, wk in zip(u, wu):
        r = li + uk * ti
        v0 = min(max(float((r - lj) @ tj), 0.0), Lj)
        h0 = float(np.hypot(np.linalg.norm(r - lj - v0 * tj), a))
        v, wv = _panels(_graded_breaks(0.0, Lj, {v0}, h0), t, w)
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


def close_pair_moments_numpy(seg_l, seg_r, a_row, I, J, k, d, n_qp_pair, ek):
    """(P, d+1, d+1) complex: graded minus product moments of each ordered
    pair (I[p] observing, J[p] the source), observer radius a_row[I], the
    source tube a_row[J] under EK."""
    tg, wg = _gl01(N_QP)
    tp, wp = _gl01(n_qp_pair)
    out = np.empty((len(I), d + 1, d + 1), complex)
    for n, (i, j) in enumerate(zip(I, J)):
        g = (
            seg_l[i],
            seg_r[i],
            seg_l[j],
            seg_r[j],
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


def close_pair_census(seg_l, seg_r, edge_of, a_row):
    """The close pairs (i, j), i < j: C++ where served, else numpy."""
    if _HAVE_ACCEL:
        I, J = _acc.bspline_close_pair_census(
            np.ascontiguousarray(seg_l, dtype=np.float64),
            np.ascontiguousarray(seg_r, dtype=np.float64),
            np.ascontiguousarray(edge_of, dtype=np.int64),
            np.ascontiguousarray(a_row, dtype=np.float64),
        )
        return np.asarray(I, dtype=np.int64), np.asarray(J, dtype=np.int64)
    return close_pair_census_numpy(seg_l, seg_r, edge_of, a_row)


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


def scatter(Z, rows, cols, vals, row_of=None):
    """Z[rows, cols] += vals in triplet order (`np.add.at`: repeated entries
    accumulate one by one, as the C++ scatter does). `row_of` maps a basis
    row to Z's row, -1 for a row Z does not hold (an observer-restricted
    fill, `_schedule.ObserverRows.loading_map`)."""
    if row_of is not None:
        r = np.asarray(row_of)[rows]
        keep = r >= 0
        rows, cols, vals = r[keep], cols[keep], vals[keep]
    np.add.at(Z, (rows, cols), vals)
